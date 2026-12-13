#include "detect_2d/app.hpp"

#include "detect_2d/detector.hpp"
#include "detect_2d/pose.hpp"

#include <librealsense2/rs.hpp>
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
    const std::array<IrProfileChoice, 5> preferred{{
        {848, 480, 60},
        {1280, 720, 30},
        {848, 480, 30},
        {640, 360, 60},
        {640, 360, 90}}};

    std::vector<IrProfileChoice> available;
    for (const rs2::sensor& sensor : device.query_sensors()) {
        for (const rs2::stream_profile& stream : sensor.get_stream_profiles()) {
            if (stream.stream_type() != RS2_STREAM_INFRARED ||
                stream.stream_index() != 1 ||
                stream.format() != RS2_FORMAT_Y8) {
                continue;
            }
            const rs2::video_stream_profile video =
                stream.as<rs2::video_stream_profile>();
            available.push_back(
                IrProfileChoice{
                    video.width(),
                    video.height(),
                    video.fps()});
        }
    }

    if (options.ir_width > 0) {
        const auto match = std::find_if(
            available.begin(),
            available.end(),
            [&](const IrProfileChoice& choice) {
                return choice.width == options.ir_width &&
                       choice.height == options.ir_height &&
                       choice.fps == options.ir_fps;
            });
        if (match == available.end()) {
            std::string requested =
                std::to_string(options.ir_width) + "x" +
                std::to_string(options.ir_height) + "@" +
                std::to_string(options.ir_fps);
            throw std::runtime_error(
                "Requested IR1 profile is unavailable: " + requested);
        }
        return *match;
    }

    for (const IrProfileChoice& requested : preferred) {
        const auto match = std::find_if(
            available.begin(),
            available.end(),
            [&](const IrProfileChoice& choice) {
                return choice.width == requested.width &&
                       choice.height == requested.height &&
                       choice.fps == requested.fps;
            });
        if (match != available.end()) {
            return *match;
        }
    }

    if (!available.empty()) {
        return available.front();
    }
    throw std::runtime_error(
        "No Infrared 1 Y8 stream profile is available on the connected device");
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
    const rs2::device device = profile.get_device();
    for (const rs2::sensor& sensor : device.query_sensors()) {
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

void drawResult(
    cv::Mat& display,
    const std::vector<MarkerCluster>& clusters,
    const PoseEstimate& pose,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    bool emitter_enabled,
    MarkerPolarity polarity)
{
    for (const MarkerCluster& cluster : clusters) {
        for (const ImageBlob& blob : cluster.blobs) {
            cv::circle(
                display,
                cv::Point(
                    cvRound(blob.center.x),
                    cvRound(blob.center.y)),
                4,
                cv::Scalar(0, 220, 255),
                1,
                cv::LINE_AA);
        }
    }

    for (const MarkerMatch& match : pose.matches) {
        const cv::Scalar color =
            match.inlier ? cv::Scalar(0, 255, 0)
                         : cv::Scalar(0, 0, 255);
        const cv::Point point(
            cvRound(match.image.x),
            cvRound(match.image.y));
        cv::circle(display, point, 5, color, 1, cv::LINE_AA);
        cv::putText(
            display,
            std::string(faceName(match.face)) +
                std::to_string(match.point_id),
            point + cv::Point(6, -5),
            cv::FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv::LINE_AA);
    }

    if (pose.valid) {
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
        if (projected.size() == 4) {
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
    }

    const std::string state = pose.valid
        ? cv::format(
              "VALID faces=%s matched=%d inliers=%d rmse=%.2fpx",
              faceMaskString(pose.face_mask).c_str(),
              pose.matched_count,
              pose.inlier_count,
              pose.reproj_rmse_px)
        : (clusters.empty()
               ? "NO TARGET"
               : (pose.locked
                      ? "POSE LOST"
                      : "INITIALIZING: need two faces"));
    cv::putText(
        display,
        state,
        cv::Point(12, 28),
        cv::FONT_HERSHEY_SIMPLEX,
        0.62,
        pose.valid ? cv::Scalar(0, 255, 0)
                   : cv::Scalar(0, 165, 255),
        2,
        cv::LINE_AA);

    if (pose.valid) {
        const std::string xyz = cv::format(
            "XYZ %.4f %.4f %.4f m",
            pose.tvec[0],
            pose.tvec[1],
            pose.tvec[2]);
        const std::string quat = cv::format(
            "Q %.4f %.4f %.4f %.4f",
            pose.quaternion[0],
            pose.quaternion[1],
            pose.quaternion[2],
            pose.quaternion[3]);
        cv::putText(
            display,
            xyz,
            cv::Point(12, 54),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(0, 255, 0),
            1,
            cv::LINE_AA);
        cv::putText(
            display,
            quat,
            cv::Point(12, 78),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(0, 255, 0),
            1,
            cv::LINE_AA);
    }

    cv::putText(
        display,
        std::string("IR emitter: ") +
            (emitter_enabled ? "on" : "off") +
            " | markers: " +
            (polarity == MarkerPolarity::Dark ? "dark" : "bright"),
        cv::Point(12, display.rows - 12),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(220, 220, 220),
        1,
        cv::LINE_AA);
}

void printPose(
    double timestamp_ms,
    const PoseEstimate& pose,
    std::size_t cluster_count,
    double detect_ms,
    double pose_ms,
    double total_ms,
    double fps)
{
    std::cout
        << std::fixed << std::setprecision(6)
        << "timestamp_ms=" << timestamp_ms
        << " clusters=" << cluster_count
        << " detect_ms=" << detect_ms
        << " pose_ms=" << pose_ms
        << " total_ms=" << total_ms
        << " fps=" << fps
        << " pose_valid=" << (pose.valid ? "true" : "false")
        << " locked=" << (pose.locked ? "true" : "false")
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

cv::Mat renderSyntheticMarkers(
    const std::vector<TargetFace>& faces,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    const cv::Vec3d& rvec_value,
    const cv::Vec3d& tvec_value)
{
    cv::Mat image(720, 1280, CV_8UC1, cv::Scalar(0));
    cv::Mat noise(image.size(), CV_8UC1);
    cv::RNG random(0x51A7);
    random.fill(noise, cv::RNG::UNIFORM, 0, 14);
    cv::add(image, noise, image);

    std::vector<cv::Point3d> object_points;
    for (const TargetModelPoint& point : targetModel()) {
        if (std::find(faces.begin(), faces.end(), point.face) != faces.end()) {
            object_points.push_back(point.object_m);
        }
    }

    cv::Mat camera_matrix_mat;
    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
    cv::Mat rvec(3, 1, CV_64F);
    cv::Mat tvec(3, 1, CV_64F);
    for (int index = 0; index < 3; ++index) {
        rvec.at<double>(index) = rvec_value[index];
        tvec.at<double>(index) = tvec_value[index];
    }

    std::vector<cv::Point2d> projected;
    cv::projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix_mat,
        distortion,
        projected);
    for (const cv::Point2d& point : projected) {
        cv::circle(
            image,
            cv::Point(cvRound(point.x), cvRound(point.y)),
            3,
            cv::Scalar(255),
            cv::FILLED,
            cv::LINE_AA);
    }

    const std::array<cv::Point, 5> distractors{{
        {80, 80},
        {1190, 90},
        {100, 630},
        {1180, 620},
        {640, 650}}};
    for (const cv::Point& point : distractors) {
        cv::circle(
            image,
            point,
            3,
            cv::Scalar(255),
            cv::FILLED,
            cv::LINE_AA);
    }
    return image;
}

cv::Mat makeSyntheticFrame(
    const std::vector<TargetFace>& faces,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    cv::Vec3d& expected_rvec,
    cv::Vec3d& expected_tvec)
{
    expected_rvec = cv::Vec3d(0.08, -0.10, 0.04);
    expected_tvec = cv::Vec3d(0.01, -0.005, 0.42);
    return renderSyntheticMarkers(
        faces,
        camera_matrix,
        distortion,
        expected_rvec,
        expected_tvec);
}

} // namespace

int runSelfTest()
{
    const cv::Matx33d camera_matrix(
        636.994384765625, 0.0, 636.23046875,
        0.0, 636.994384765625, 359.692932128906,
        0.0, 0.0, 1.0);
    const cv::Mat distortion = cv::Mat::zeros(1, 5, CV_64F);

    DetectionConfig detection;
    detection.polarity = MarkerPolarity::Bright;
    detection.min_blobs = 4;
    detection.max_blobs = 24;
    detection.cluster_radius = 50.0;
    detection.pattern_tolerance = 0.10;

    PoseConfig pose_config;
    pose_config.signature_tolerance = detection.pattern_tolerance;
    pose_config.confirm_frames = 2;
    pose_config.lost_frames = 2;

    cv::Vec3d expected_rvec;
    cv::Vec3d expected_tvec;
    cv::Mat image = makeSyntheticFrame(
        {TargetFace::A, TargetFace::C},
        camera_matrix,
        distortion,
        expected_rvec,
        expected_tvec);

    const std::vector<MarkerCluster> clusters =
        detectMarkerClusters(image, detection);
    if (clusters.empty()) {
        std::cerr << "Self-test failed: synthetic marker cluster not detected\n";
        return 1;
    }

    PoseEstimator estimator(pose_config);
    PoseEstimate pose;
    for (int frame = 0; frame < pose_config.confirm_frames; ++frame) {
        pose = estimator.update(
            clusters,
            camera_matrix,
            distortion,
            static_cast<double>(frame));
    }
    if (!pose.valid || !pose.locked || pose.inlier_count < 8) {
        std::cerr
            << "Self-test failed: initial 6D pose was not recovered"
            << " clusters=" << clusters.size()
            << " blobs=" << clusters.front().blobs.size()
            << " valid=" << pose.valid
            << " locked=" << pose.locked
            << " faces=" << faceMaskString(pose.face_mask)
            << " matched=" << pose.matched_count
            << " inliers=" << pose.inlier_count
            << " rmse=" << pose.reproj_rmse_px
            << '\n';
        return 1;
    }
    if (cv::norm(pose.tvec - expected_tvec) > 0.010) {
        std::cerr << "Self-test failed: translation error is too large\n";
        return 1;
    }
    const cv::Matx33d expected_rotation =
        [&]() {
            cv::Mat expected_rotation_mat;
            cv::Mat expected_rvec_mat(3, 1, CV_64F);
            for (int index = 0; index < 3; ++index) {
                expected_rvec_mat.at<double>(index) = expected_rvec[index];
            }
            cv::Rodrigues(expected_rvec_mat, expected_rotation_mat);
            return cv::Matx33d(
                expected_rotation_mat.at<double>(0, 0),
                expected_rotation_mat.at<double>(0, 1),
                expected_rotation_mat.at<double>(0, 2),
                expected_rotation_mat.at<double>(1, 0),
                expected_rotation_mat.at<double>(1, 1),
                expected_rotation_mat.at<double>(1, 2),
                expected_rotation_mat.at<double>(2, 0),
                expected_rotation_mat.at<double>(2, 1),
                expected_rotation_mat.at<double>(2, 2));
        }();
    const cv::Matx33d relative = pose.rotation * expected_rotation.t();
    const double angle = std::acos(std::clamp(
        (relative(0, 0) + relative(1, 1) + relative(2, 2) - 1.0) / 2.0,
        -1.0,
        1.0)) * 180.0 / CV_PI;
    if (angle > 2.0) {
        std::cerr << "Self-test failed: rotation error is too large\n";
        return 1;
    }

    PoseEstimator moving_estimator(pose_config);
    int moving_valid_frames = 0;
    for (int frame = 0; frame < 10; ++frame) {
        const cv::Vec3d moving_rvec(
            0.08 + 0.006 * frame,
            -0.10 - 0.004 * frame,
            0.04 + 0.008 * frame);
        const cv::Vec3d moving_tvec(
            0.01 + 0.006 * frame,
            -0.005 - 0.003 * frame,
            0.42 + 0.002 * frame);
        const cv::Mat moving_image = renderSyntheticMarkers(
            {TargetFace::A, TargetFace::C},
            camera_matrix,
            distortion,
            moving_rvec,
            moving_tvec);
        const std::vector<MarkerCluster> moving_clusters =
            detectMarkerClusters(moving_image, detection);
        const PoseEstimate moving_pose = moving_estimator.update(
            moving_clusters,
            camera_matrix,
            distortion,
            static_cast<double>(frame) * 16.667);
        if (moving_pose.valid) {
            ++moving_valid_frames;
        }
    }
    if (moving_valid_frames < 8) {
        std::cerr
            << "Self-test failed: motion prediction lost tracking"
            << " valid_frames=" << moving_valid_frames << '\n';
        return 1;
    }

    cv::Vec3d single_expected_rvec;
    cv::Vec3d single_expected_tvec;
    cv::Mat single_face_image = makeSyntheticFrame(
        {TargetFace::A},
        camera_matrix,
        distortion,
        single_expected_rvec,
        single_expected_tvec);
    const std::vector<MarkerCluster> single_clusters =
        detectMarkerClusters(single_face_image, detection);
    if (single_clusters.empty()) {
        std::cerr
            << "Self-test failed: single-face cluster was not detected\n";
        return 1;
    }
    const PoseEstimate single_pose = estimator.update(
        single_clusters,
        camera_matrix,
        distortion,
        3.0);
    if (!single_pose.valid || single_pose.face_mask != 1U) {
        std::cerr
            << "Self-test failed: locked single-face tracking failed\n";
        return 1;
    }

    PoseEstimator empty_estimator(pose_config);
    const PoseEstimate empty_pose = empty_estimator.update(
        {},
        camera_matrix,
        distortion,
        4.0);
    if (empty_pose.valid) {
        std::cerr << "Self-test failed: empty frame produced a valid pose\n";
        return 1;
    }

    const double quaternion_norm = cv::norm(pose.quaternion);
    if (std::abs(quaternion_norm - 1.0) > 1e-6 ||
        pose.quaternion[3] < 0.0) {
        std::cerr << "Self-test failed: quaternion is not canonical\n";
        return 1;
    }

    std::cout
        << "Self-test passed: multi-face initialization, 6D PnP, "
           "motion prediction, single-face tracking and quaternion checks\n";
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
        << ", markers="
        << (options.detection.polarity == MarkerPolarity::Dark
                ? "dark"
                : "bright")
        << '\n';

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
        const cv::Mat ir_image = wrapped;
        if (!cv::imwrite(options.dump_ir_path, ir_image)) {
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
        "D435i IR1 Hex Prism 6D Pose";
    if (!options.no_gui) {
        cv::namedWindow(window_name, cv::WINDOW_NORMAL);
        cv::resizeWindow(window_name, 960, 540);
    }

    PoseEstimator pose_estimator(options.pose);
    double last_print_timestamp_ms =
        -std::numeric_limits<double>::infinity();
    auto fps_window_start = std::chrono::steady_clock::now();
    int frames_since_print = 0;
    auto last_display = fps_window_start -
        std::chrono::seconds(1);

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
        const cv::Mat ir_image = wrapped;
        const auto detect_start = std::chrono::steady_clock::now();
        const std::vector<MarkerCluster> clusters =
            detectMarkerClusters(ir_image, options.detection);
        const auto pose_start = std::chrono::steady_clock::now();
        const double timestamp_ms = infrared.get_timestamp();
        const PoseEstimate pose = pose_estimator.update(
            clusters,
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
            cv::Mat display;
            cv::cvtColor(ir_image, display, cv::COLOR_GRAY2BGR);
            drawResult(
                display,
                clusters,
                pose,
                camera_matrix,
                distortion,
                options.emitter_enabled,
                options.detection.polarity);
            cv::imshow(window_name, display);
            last_display = before_display;

            const int key = cv::waitKey(1);
            if (key == 'q' || key == 'Q' || key == 27) {
                break;
            }
        }

        if (options.detection.print_interval_ms == 0 ||
            timestamp_ms - last_print_timestamp_ms >=
                options.detection.print_interval_ms) {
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
                pose,
                clusters.size(),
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
