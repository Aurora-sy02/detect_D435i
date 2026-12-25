#include "detect_2d/app.hpp"

#include "detect_2d/aruco_pose.hpp"

#include <librealsense2/rs.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace detect_2d {
namespace {

struct IrProfileChoice {
    int width = 0;
    int height = 0;
    int fps = 0;
};

IrProfileChoice selectInfraredProfile(
    const rs2::device& device,
    const AppOptions& options)
{
    std::vector<IrProfileChoice> available;
    for (const rs2::sensor& sensor : device.query_sensors()) {
        for (const rs2::stream_profile& stream :
             sensor.get_stream_profiles()) {
            if (stream.stream_type() != RS2_STREAM_INFRARED ||
                stream.stream_index() != 1 ||
                stream.format() != RS2_FORMAT_Y8) {
                continue;
            }
            const rs2::video_stream_profile video =
                stream.as<rs2::video_stream_profile>();
            available.push_back(
                {video.width(), video.height(), video.fps()});
        }
    }

    const auto match = std::find_if(
        available.begin(),
        available.end(),
        [&](const IrProfileChoice& choice) {
            return choice.width == options.ir_width &&
                   choice.height == options.ir_height &&
                   choice.fps == options.ir_fps;
        });
    if (match != available.end()) {
        return *match;
    }

    std::string requested =
        std::to_string(options.ir_width) + "x" +
        std::to_string(options.ir_height) + "@" +
        std::to_string(options.ir_fps);
    throw std::runtime_error(
        "Requested IR1 profile is unavailable: " + requested);
}

cv::Matx33d cameraMatrixFromIntrinsics(const rs2_intrinsics& intrinsics)
{
    return cv::Matx33d(
        intrinsics.fx,
        0.0,
        intrinsics.ppx,
        0.0,
        intrinsics.fy,
        intrinsics.ppy,
        0.0,
        0.0,
        1.0);
}

cv::Mat distortionFromIntrinsics(const rs2_intrinsics& intrinsics)
{
    if (intrinsics.model == RS2_DISTORTION_NONE) {
        return cv::Mat::zeros(1, 5, CV_64F);
    }
    if (intrinsics.model != RS2_DISTORTION_BROWN_CONRADY &&
        intrinsics.model != RS2_DISTORTION_MODIFIED_BROWN_CONRADY) {
        throw std::runtime_error(
            "Unsupported IR distortion model: " +
            std::to_string(static_cast<int>(intrinsics.model)));
    }
    cv::Mat distortion(1, 5, CV_64F);
    for (int index = 0; index < 5; ++index) {
        distortion.at<double>(index) = intrinsics.coeffs[index];
    }
    return distortion;
}

void configureEmitter(const rs2::pipeline_profile& profile, bool enabled)
{
    for (const rs2::sensor& sensor :
         profile.get_device().query_sensors()) {
        if (!sensor.supports(RS2_OPTION_EMITTER_ENABLED)) {
            continue;
        }
        const bool current =
            sensor.get_option(RS2_OPTION_EMITTER_ENABLED) >= 0.5F;
        if (current != enabled) {
            sensor.set_option(
                RS2_OPTION_EMITTER_ENABLED,
                enabled ? 1.0F : 0.0F);
        }
        return;
    }
    std::cerr
        << "Warning: this device does not expose an IR emitter option.\n";
}

void configureCameraOptions(
    const rs2::pipeline_profile& profile,
    const AppOptions& options)
{
    rs2::depth_sensor sensor =
        profile.get_device().first<rs2::depth_sensor>();

    if (options.exposure > 0 || options.gain > 0) {
        sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 0.0F);
    }
    if (options.exposure > 0) {
        if (!sensor.supports(RS2_OPTION_EXPOSURE)) {
            throw std::runtime_error(
                "This device does not support manual IR exposure");
        }
        sensor.set_option(
            RS2_OPTION_EXPOSURE,
            static_cast<float>(options.exposure));
    }
    if (options.gain > 0) {
        if (!sensor.supports(RS2_OPTION_GAIN)) {
            throw std::runtime_error(
                "This device does not support manual IR gain");
        }
        sensor.set_option(
            RS2_OPTION_GAIN,
            static_cast<float>(options.gain));
    }
    if (options.auto_exposure >= 0) {
        sensor.set_option(
            RS2_OPTION_ENABLE_AUTO_EXPOSURE,
            options.auto_exposure > 0 ? 1.0F : 0.0F);
    }

    std::cout
        << "IR camera: exposure="
        << sensor.get_option(RS2_OPTION_EXPOSURE)
        << " gain=" << sensor.get_option(RS2_OPTION_GAIN)
        << " auto_exposure="
        << (sensor.get_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE) >= 0.5F
                ? "on"
                : "off")
        << '\n';
}

std::string faceMaskString(std::uint8_t mask)
{
    std::string result;
    if ((mask & 1U) != 0U) {
        result += 'A';
    }
    if ((mask & 2U) != 0U) {
        result += 'B';
    }
    if ((mask & 4U) != 0U) {
        result += 'C';
    }
    return result.empty() ? "-" : result;
}

void drawAxes(
    cv::Mat& display,
    const PoseEstimate& pose,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion)
{
    if (!pose.valid) {
        return;
    }
    const double axis_length = 0.04;
    const std::vector<cv::Point3d> axes{
        {0.0, 0.0, 0.0},
        {axis_length, 0.0, 0.0},
        {0.0, axis_length, 0.0},
        {0.0, 0.0, axis_length}};
    cv::Mat camera_matrix_mat;
    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
    cv::Mat rvec(3, 1, CV_64F);
    cv::Mat tvec(3, 1, CV_64F);
    for (int index = 0; index < 3; ++index) {
        rvec.at<double>(index) = pose.rvec[index];
        tvec.at<double>(index) = pose.tvec[index];
    }
    std::vector<cv::Point2d> projected;
    cv::projectPoints(
        axes,
        rvec,
        tvec,
        camera_matrix_mat,
        distortion,
        projected);
    if (projected.size() != 4) {
        return;
    }
    const cv::Point origin(
        cvRound(projected[0].x),
        cvRound(projected[0].y));
    cv::line(
        display,
        origin,
        cv::Point(
            cvRound(projected[1].x),
            cvRound(projected[1].y)),
        cv::Scalar(0, 0, 255),
        2,
        cv::LINE_AA);
    cv::line(
        display,
        origin,
        cv::Point(
            cvRound(projected[2].x),
            cvRound(projected[2].y)),
        cv::Scalar(0, 255, 0),
        2,
        cv::LINE_AA);
    cv::line(
        display,
        origin,
        cv::Point(
            cvRound(projected[3].x),
            cvRound(projected[3].y)),
        cv::Scalar(255, 0, 0),
        2,
        cv::LINE_AA);
}

void drawResult(
    cv::Mat& display,
    const ArucoObservation& observation,
    const PoseEstimate& pose,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    bool emitter_enabled)
{
    for (const ArucoTagObservation& tag : observation.tags) {
        const bool inlier = std::any_of(
            pose.matches.begin(),
            pose.matches.end(),
            [&](const ArucoCornerMatch& match) {
                return match.tag_id == tag.id && match.inlier;
            });
        const cv::Scalar color =
            inlier ? cv::Scalar(0, 255, 0)
                   : cv::Scalar(0, 200, 255);
        std::vector<cv::Point> corners;
        corners.reserve(4);
        cv::Point2f center{0.0F, 0.0F};
        for (const cv::Point2f& corner : tag.corners) {
            corners.emplace_back(cvRound(corner.x), cvRound(corner.y));
            center += corner;
        }
        center *= 0.25F;
        cv::polylines(
            display,
            corners,
            true,
            color,
            1,
            cv::LINE_AA);
        cv::putText(
            display,
            "ID " + std::to_string(tag.id) +
                " (" + faceName(tag.face) + ")",
            cv::Point(cvRound(center.x) + 5, cvRound(center.y) - 5),
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv::LINE_AA);
    }

    for (const ArucoCornerMatch& match : pose.matches) {
        const cv::Scalar color =
            match.inlier ? cv::Scalar(0, 255, 0)
                         : cv::Scalar(0, 0, 255);
        cv::circle(
            display,
            cv::Point(cvRound(match.image.x), cvRound(match.image.y)),
            4,
            color,
            1,
            cv::LINE_AA);
    }

    drawAxes(display, pose, camera_matrix, distortion);

    std::string state;
    if (pose.valid) {
        state = cv::format(
            "VALID tags=%d faces=%s matched=%d inliers=%d rmse=%.2fpx",
            pose.tag_count,
            faceMaskString(pose.face_mask).c_str(),
            pose.matched_count,
            pose.inlier_count,
            pose.reproj_rmse_px);
    } else if (!observation.detected_this_frame) {
        state = "NO ARUCO TAGS";
    } else if (!pose.locked && pose.tag_count < 2) {
        state = "INITIALIZING: show ID0(A) and ID2(C)";
    } else if (pose.locked) {
        state = "TRACKING LOST";
    } else {
        state = "CONFIRMING ARUCO POSE";
    }
    cv::putText(
        display,
        state,
        cv::Point(12, 28),
        cv::FONT_HERSHEY_SIMPLEX,
        0.62,
        pose.valid ? cv::Scalar(0, 255, 0)
                   : cv::Scalar(0, 165, 255),
        1,
        cv::LINE_AA);

    if (pose.valid) {
        cv::putText(
            display,
            cv::format(
                "XYZ %.4f %.4f %.4f m  Q %.4f %.4f %.4f %.4f",
                pose.tvec[0],
                pose.tvec[1],
                pose.tvec[2],
                pose.quaternion[0],
                pose.quaternion[1],
                pose.quaternion[2],
                pose.quaternion[3]),
            cv::Point(12, 54),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(0, 255, 0),
            1,
            cv::LINE_AA);
    }

    cv::putText(
        display,
        std::string("ArUco DICT_4X4_50 7.5 mm | IR emitter: ") +
            (emitter_enabled ? "on" : "off"),
        cv::Point(12, display.rows - 12),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(220, 220, 220),
        1,
        cv::LINE_AA);
}

void printPose(
    double timestamp_ms,
    const ArucoObservation& observation,
    const PoseEstimate& pose,
    double detect_ms,
    double pose_ms,
    double total_ms,
    double fps)
{
    std::cout
        << std::fixed << std::setprecision(6)
        << "timestamp_ms=" << timestamp_ms
        << " detect_ms=" << detect_ms
        << " pose_ms=" << pose_ms
        << " total_ms=" << total_ms
        << " fps=" << fps
        << " pose_valid=" << (pose.valid ? "true" : "false")
        << " locked=" << (pose.locked ? "true" : "false")
        << " tags=" << pose.tag_count
        << " ids=";
    if (observation.visible_ids.empty()) {
        std::cout << '-';
    } else {
        for (std::size_t index = 0;
             index < observation.visible_ids.size();
             ++index) {
            if (index > 0) {
                std::cout << ',';
            }
            std::cout << observation.visible_ids[index];
        }
    }
    std::cout
        << " inverted=" << (observation.inverted ? "true" : "false")
        << " faces=" << faceMaskString(pose.face_mask)
        << " matched=" << pose.matched_count
        << " inliers=" << pose.inlier_count
        << " reproj_rmse_px=" << pose.reproj_rmse_px
        << " max_reproj_px=" << pose.max_reproj_px
        << " x_m=" << pose.tvec[0]
        << " y_m=" << pose.tvec[1]
        << " z_m=" << pose.tvec[2]
        << " qx=" << pose.quaternion[0]
        << " qy=" << pose.quaternion[1]
        << " qz=" << pose.quaternion[2]
        << " qw=" << pose.quaternion[3]
        << std::endl;
}

cv::Mat makeSyntheticArucoDetectionImage(bool invert_image)
{
    cv::Mat image(720, 1280, CV_8UC1, cv::Scalar(235));
    cv::Mat noise(image.size(), CV_8UC1);
    cv::RNG random(0xA7C0);
    random.fill(noise, cv::RNG::UNIFORM, 0, 8);
    cv::subtract(image, noise, image);

    cv::Ptr<cv::aruco::Dictionary> dictionary =
        cv::aruco::getPredefinedDictionary(
            cv::aruco::DICT_4X4_50);
    constexpr int kMarkerPixels = 200;
    cv::Mat tag_a;
    cv::Mat tag_c;
    cv::aruco::drawMarker(dictionary, kArucoIdA, kMarkerPixels, tag_a);
    cv::aruco::drawMarker(dictionary, kArucoIdC, kMarkerPixels, tag_c);
    tag_a.copyTo(image(cv::Rect(100, 100, kMarkerPixels, kMarkerPixels)));
    tag_c.copyTo(image(cv::Rect(400, 100, kMarkerPixels, kMarkerPixels)));

    if (invert_image) {
        cv::bitwise_not(image, image);
    }
    return image;
}

ArucoObservation makeProjectedObservation(
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    const cv::Vec3d& rvec_value,
    const cv::Vec3d& tvec_value,
    const std::vector<TargetFace>& faces)
{
    ArucoObservation observation;
    observation.detected_this_frame = true;
    cv::Mat camera_matrix_mat;
    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
    cv::Mat rvec(3, 1, CV_64F);
    cv::Mat tvec(3, 1, CV_64F);
    for (int index = 0; index < 3; ++index) {
        rvec.at<double>(index) = rvec_value[index];
        tvec.at<double>(index) = tvec_value[index];
    }
    for (const TargetFace face : faces) {
        const std::array<cv::Point3d, 4> object =
            arucoMarkerObjectCorners(face);
        std::vector<cv::Point3d> object_vector(
            object.begin(),
            object.end());
        std::vector<cv::Point2d> projected;
        cv::projectPoints(
            object_vector,
            rvec,
            tvec,
            camera_matrix_mat,
            distortion,
            projected);
        ArucoTagObservation tag;
        tag.id = face == TargetFace::A ? kArucoIdA : kArucoIdC;
        tag.face = face;
        for (int index = 0; index < 4; ++index) {
            tag.corners[static_cast<std::size_t>(index)] =
                cv::Point2f(
                    static_cast<float>(
                        projected[static_cast<std::size_t>(index)].x),
                    static_cast<float>(
                        projected[static_cast<std::size_t>(index)].y));
        }
        observation.tags.push_back(tag);
    }
    return observation;
}

} // namespace

int runSelfTest()
{
    const cv::Matx33d camera_matrix(
        636.994384765625, 0.0, 636.23046875,
        0.0, 636.994384765625, 359.692932128906,
        0.0, 0.0, 1.0);
    const cv::Mat distortion = cv::Mat::zeros(1, 5, CV_64F);
    const cv::Vec3d expected_rvec(0.08, -0.10, 0.04);
    const cv::Vec3d expected_tvec(0.01, -0.005, 0.30);

    const cv::Mat image = makeSyntheticArucoDetectionImage(false);
    const ArucoObservation observation =
        detectArucoMarkers(image);
    if (!observation.detected_this_frame ||
        observation.tags.size() != 2 ||
        observation.inverted) {
        std::cerr
            << "Self-test failed: synthetic ArUco tags were not decoded"
            << " tags=" << observation.tags.size()
            << " inverted=" << observation.inverted << '\n';
        return 1;
    }

    const ArucoObservation pose_observation =
        makeProjectedObservation(
            camera_matrix,
            distortion,
            expected_rvec,
            expected_tvec,
            {TargetFace::A, TargetFace::C});
    ArucoPoseEstimator estimator;
    PoseEstimate pose;
    for (int frame = 0; frame < 2; ++frame) {
        pose = estimator.update(
            pose_observation,
            camera_matrix,
            distortion,
            static_cast<double>(frame) * 16.667);
    }
    if (!pose.valid || !pose.locked ||
        pose.matched_count != 8 || pose.inlier_count < 6) {
        std::cerr
            << "Self-test failed: two-tag 6D pose was not recovered"
            << " valid=" << pose.valid
            << " locked=" << pose.locked
            << " matched=" << pose.matched_count
            << " inliers=" << pose.inlier_count
            << " rmse=" << pose.reproj_rmse_px << '\n';
        return 1;
    }
    if (cv::norm(pose.tvec - expected_tvec) > 0.010) {
        std::cerr
            << "Self-test failed: ArUco translation error is too large"
            << " expected=" << expected_tvec
            << " actual=" << pose.tvec
            << " error=" << cv::norm(pose.tvec - expected_tvec)
            << '\n';
        return 1;
    }

    cv::Mat expected_rotation_mat;
    cv::Mat expected_rvec_mat(3, 1, CV_64F);
    for (int index = 0; index < 3; ++index) {
        expected_rvec_mat.at<double>(index) = expected_rvec[index];
    }
    cv::Rodrigues(expected_rvec_mat, expected_rotation_mat);
    const cv::Matx33d expected_rotation(
        expected_rotation_mat.at<double>(0, 0),
        expected_rotation_mat.at<double>(0, 1),
        expected_rotation_mat.at<double>(0, 2),
        expected_rotation_mat.at<double>(1, 0),
        expected_rotation_mat.at<double>(1, 1),
        expected_rotation_mat.at<double>(1, 2),
        expected_rotation_mat.at<double>(2, 0),
        expected_rotation_mat.at<double>(2, 1),
        expected_rotation_mat.at<double>(2, 2));
    const cv::Matx33d relative =
        pose.rotation * expected_rotation.t();
    const double angle = std::acos(std::clamp(
        (relative(0, 0) + relative(1, 1) +
         relative(2, 2) - 1.0) / 2.0,
        -1.0,
        1.0)) * 180.0 / CV_PI;
    if (angle > 2.0) {
        std::cerr << "Self-test failed: ArUco rotation error is too large\n";
        return 1;
    }

    const ArucoObservation single_observation =
        makeProjectedObservation(
            camera_matrix,
            distortion,
            expected_rvec,
            expected_tvec,
            {TargetFace::A});
    const PoseEstimate single_pose = estimator.update(
        single_observation,
        camera_matrix,
        distortion,
        33.334);
    if (!single_pose.valid ||
        single_pose.face_mask != 1U ||
        single_pose.inlier_count < 3) {
        std::cerr
            << "Self-test failed: single-tag tracking failed\n";
        return 1;
    }

    ArucoPoseEstimator single_init_estimator;
    PoseEstimate single_init_pose;
    for (int frame = 0; frame < 2; ++frame) {
        single_init_pose = single_init_estimator.update(
            single_observation,
            camera_matrix,
            distortion,
            50.0 + static_cast<double>(frame) * 16.667);
    }
    if (!single_init_pose.valid ||
        single_init_pose.face_mask != 1U) {
        std::cerr
            << "Self-test failed: single-tag initialization failed\n";
        return 1;
    }

    const cv::Mat inverted_image =
        makeSyntheticArucoDetectionImage(true);
    const ArucoObservation inverted =
        detectArucoMarkers(inverted_image);
    if (!inverted.detected_this_frame ||
        !inverted.inverted ||
        inverted.tags.size() != 2) {
        std::cerr
            << "Self-test failed: inverted ArUco polarity failed\n";
        return 1;
    }

    if (std::abs(cv::norm(pose.quaternion) - 1.0) > 1e-6 ||
        pose.quaternion[3] < 0.0) {
        std::cerr
            << "Self-test failed: quaternion is not canonical\n";
        return 1;
    }

    std::cout
        << "Self-test passed: ArUco decoding, two-tag PnP, "
           "single-tag initialization/tracking and polarity checks\n";
    return 0;
}

int runCamera(const AppOptions& options)
{
    rs2::context context;
    const rs2::device_list devices = context.query_devices();
    if (devices.size() == 0) {
        throw std::runtime_error(
            "No RealSense device detected. Connect the D435i and try again.");
    }

    const rs2::device device = devices.front();
    const IrProfileChoice profile_choice =
        selectInfraredProfile(device, options);

    rs2::config config;
    config.enable_stream(
        RS2_STREAM_INFRARED,
        1,
        profile_choice.width,
        profile_choice.height,
        RS2_FORMAT_Y8,
        profile_choice.fps);

    rs2::pipeline pipeline;
    const rs2::pipeline_profile active_profile = pipeline.start(config);
    configureEmitter(active_profile, options.emitter_enabled);
    configureCameraOptions(active_profile, options);

    const rs2_intrinsics ir_intrinsics =
        active_profile
            .get_stream(RS2_STREAM_INFRARED, 1)
            .as<rs2::video_stream_profile>()
            .get_intrinsics();
    const cv::Matx33d camera_matrix =
        cameraMatrixFromIntrinsics(ir_intrinsics);
    const cv::Mat distortion =
        distortionFromIntrinsics(ir_intrinsics);

    std::cout
        << "D435i IR1 stream: "
        << profile_choice.width << "x" << profile_choice.height
        << " @ " << profile_choice.fps << " FPS"
        << ", fx=" << ir_intrinsics.fx
        << ", fy=" << ir_intrinsics.fy
        << ", emitter=" << (options.emitter_enabled ? "on" : "off")
        << ", target=ArUco DICT_4X4_50 7.5mm IDs0/2\n";

    if (!options.dump_ir_path.empty()) {
        const rs2::frameset frames = pipeline.wait_for_frames();
        const rs2::video_frame infrared = frames.get_infrared_frame(1);
        if (!infrared) {
            throw std::runtime_error(
                "D435i did not return an Infrared 1 frame");
        }
        const cv::Mat wrapped(
            infrared.get_height(),
            infrared.get_width(),
            CV_8UC1,
            const_cast<void*>(infrared.get_data()),
            infrared.get_stride_in_bytes());
        if (!cv::imwrite(options.dump_ir_path, wrapped)) {
            throw std::runtime_error(
                "Failed to save the IR frame to '" +
                options.dump_ir_path + "'");
        }
        std::cout
            << "Saved IR frame: "
            << options.dump_ir_path << '\n';
        pipeline.stop();
        return 0;
    }

    constexpr const char* window_name =
        "D435i IR1 ArUco Hex Prism 6D Pose";
    if (!options.no_gui) {
        cv::namedWindow(window_name, cv::WINDOW_NORMAL);
        cv::resizeWindow(window_name, 960, 540);
    }

    ArucoPoseEstimator pose_estimator;
    double last_print_timestamp_ms =
        -std::numeric_limits<double>::infinity();
    auto fps_window_start = std::chrono::steady_clock::now();
    int frames_since_print = 0;
    auto last_display = fps_window_start - std::chrono::seconds(1);

    while (true) {
        const auto frame_start = std::chrono::steady_clock::now();
        rs2::frameset frames;
        if (!pipeline.poll_for_frames(&frames)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        rs2::frameset newer;
        while (pipeline.poll_for_frames(&newer)) {
            frames = newer;
        }
        const rs2::video_frame infrared = frames.get_infrared_frame(1);
        if (!infrared) {
            continue;
        }

        const cv::Mat wrapped(
            infrared.get_height(),
            infrared.get_width(),
            CV_8UC1,
            const_cast<void*>(infrared.get_data()),
            infrared.get_stride_in_bytes());
        const auto detect_start = std::chrono::steady_clock::now();
        const ArucoObservation observation =
            detectArucoMarkers(wrapped);
        const auto pose_start = std::chrono::steady_clock::now();
        const double timestamp_ms = infrared.get_timestamp();
        const PoseEstimate pose = pose_estimator.update(
            observation,
            camera_matrix,
            distortion,
            timestamp_ms);
        const auto pose_end = std::chrono::steady_clock::now();
        ++frames_since_print;

        const auto before_display = std::chrono::steady_clock::now();
        const double display_interval_ms =
            1000.0 / static_cast<double>(options.display_fps);
        const double since_display_ms =
            std::chrono::duration<double, std::milli>(
                before_display - last_display)
                .count();
        if (!options.no_gui &&
            since_display_ms >= display_interval_ms) {
            cv::Mat display_base;
            if (observation.inverted) {
                cv::bitwise_not(wrapped, display_base);
            } else {
                display_base = wrapped;
            }
            cv::Mat display;
            cv::cvtColor(
                display_base,
                display,
                cv::COLOR_GRAY2BGR);
            drawResult(
                display,
                observation,
                pose,
                camera_matrix,
                distortion,
                options.emitter_enabled);
            cv::imshow(window_name, display);
            last_display = before_display;

            const int key = cv::waitKey(1);
            if (key == 'q' || key == 'Q' || key == 27) {
                break;
            }
        }

        if (options.print_interval_ms == 0 ||
            timestamp_ms - last_print_timestamp_ms >=
                options.print_interval_ms) {
            const auto frame_end = std::chrono::steady_clock::now();
            const auto to_ms = [](const auto& start, const auto& end) {
                return std::chrono::duration<double, std::milli>(
                           end - start)
                    .count();
            };
            const double fps =
                static_cast<double>(frames_since_print) /
                std::max(
                    1e-6,
                    std::chrono::duration<double>(
                        frame_end - fps_window_start)
                        .count());
            printPose(
                timestamp_ms,
                observation,
                pose,
                to_ms(detect_start, pose_start),
                to_ms(pose_start, pose_end),
                to_ms(frame_start, frame_end),
                fps);
            last_print_timestamp_ms = timestamp_ms;
            fps_window_start = frame_end;
            frames_since_print = 0;
        }
    }

    pipeline.stop();
    return 0;
}

} // namespace detect_2d
