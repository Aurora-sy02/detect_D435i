#include "detect_2d/app.hpp"

#include "detect_2d/detector.hpp"
#include "detect_2d/tracker.hpp"

#include <librealsense2/rs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace detect_2d {
namespace {

struct IrProfileChoice {
    int width = 0;
    int height = 0;
    int fps = 0;
};

double squaredDistance(const cv::Point2f& lhs, const cv::Point2f& rhs)
{
    const cv::Point2f delta = lhs - rhs;
    return static_cast<double>(delta.x) * delta.x +
           static_cast<double>(delta.y) * delta.y;
}

IrProfileChoice selectInfraredProfile(const rs2::device& device)
{
    const std::vector<cv::Size> preferred_resolutions{
        cv::Size(848, 480),
        cv::Size(640, 360)};
    const std::vector<int> preferred_fps{60, 30, 15};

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
                IrProfileChoice{video.width(), video.height(), video.fps()});
        }
    }

    for (const cv::Size& resolution : preferred_resolutions) {
        for (const int fps : preferred_fps) {
            const auto match = std::find_if(
                available.begin(),
                available.end(),
                [&](const IrProfileChoice& choice) {
                    return choice.width == resolution.width &&
                           choice.height == resolution.height &&
                           choice.fps == fps;
                });

            if (match != available.end()) {
                return *match;
            }
        }
    }

    if (!available.empty()) {
        return available.front();
    }

    throw std::runtime_error(
        "No Infrared 1 Y8 stream profile is available on the connected device");
}

IrProfileChoice selectDepthProfile(
    const rs2::device& device,
    int width,
    int height,
    int preferred_fps)
{
    std::vector<IrProfileChoice> available;
    for (const rs2::sensor& sensor : device.query_sensors()) {
        for (const rs2::stream_profile& stream : sensor.get_stream_profiles()) {
            if (stream.stream_type() != RS2_STREAM_DEPTH ||
                stream.format() != RS2_FORMAT_Z16) {
                continue;
            }

            const rs2::video_stream_profile video =
                stream.as<rs2::video_stream_profile>();
            if (video.width() == width && video.height() == height) {
                available.push_back(
                    IrProfileChoice{video.width(), video.height(), video.fps()});
            }
        }
    }

    for (const int fps : {preferred_fps, 30, 60, 15, 90}) {
        const auto match = std::find_if(
            available.begin(),
            available.end(),
            [&](const IrProfileChoice& choice) {
                return choice.fps == fps;
            });
        if (match != available.end()) {
            return *match;
        }
    }

    throw std::runtime_error(
        "No matching depth stream profile is available for the IR1 resolution");
}

double medianDepthMeters(
    const rs2::depth_frame& depth,
    const DetectionResult& tracked)
{
    std::vector<float> samples;
    samples.reserve(128);

    const auto sampleAround = [&](float pixel_x, float pixel_y, int radius) {
        const int center_x = static_cast<int>(std::lround(pixel_x));
        const int center_y = static_cast<int>(std::lround(pixel_y));

        for (int y = center_y - radius; y <= center_y + radius; ++y) {
            if (y < 0 || y >= depth.get_height()) {
                continue;
            }
            for (int x = center_x - radius; x <= center_x + radius; ++x) {
                if (x < 0 || x >= depth.get_width()) {
                    continue;
                }

                const float distance = depth.get_distance(x, y);
                if (distance > 0.05F && distance < 10.0F) {
                    samples.push_back(distance);
                }
            }
        }
    };

    sampleAround(tracked.center.x, tracked.center.y, 3);
    for (const cv::Point2f& point : tracked.blobs) {
        sampleAround(point.x, point.y, 1);
    }

    if (tracked.bbox.width > 0 && tracked.bbox.height > 0) {
        for (int y = tracked.bbox.y + 2;
             y < tracked.bbox.y + tracked.bbox.height;
             y += 3) {
            if (y < 0 || y >= depth.get_height()) {
                continue;
            }
            for (int x = tracked.bbox.x + 2;
                 x < tracked.bbox.x + tracked.bbox.width;
                 x += 3) {
                if (x < 0 || x >= depth.get_width()) {
                    continue;
                }
                const float distance = depth.get_distance(x, y);
                if (distance > 0.05F && distance < 10.0F) {
                    samples.push_back(distance);
                }
            }
        }
    }

    if (samples.size() < 5) {
        return 0.0;
    }

    const auto middle = samples.begin() +
        static_cast<std::ptrdiff_t>(samples.size() / 2);
    std::nth_element(samples.begin(), middle, samples.end());
    return *middle;
}

void updateCameraXyz(
    DetectionResult& tracked,
    const rs2::depth_frame& depth,
    const rs2_intrinsics& intrinsics)
{
    tracked.xyz_valid = false;
    tracked.x_m = 0.0;
    tracked.y_m = 0.0;
    tracked.z_m = 0.0;

    if (!tracked.found || !depth) {
        return;
    }

    const double z = medianDepthMeters(depth, tracked);
    if (z <= 0.0) {
        return;
    }

    const float pixel[2] = {tracked.center.x, tracked.center.y};
    float point[3]{};
    rs2_deproject_pixel_to_point(point, &intrinsics, pixel, static_cast<float>(z));

    tracked.xyz_valid = true;
    tracked.x_m = point[0];
    tracked.y_m = point[1];
    tracked.z_m = point[2];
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

        const bool applied =
            sensor.get_option(RS2_OPTION_EMITTER_ENABLED) >= 0.5F;
        if (applied != enabled) {
            std::cerr
                << "Warning: failed to set the IR emitter state to "
                << (enabled ? "on" : "off") << ".\n";
        }
        return;
    }

    std::cerr
        << "Warning: this device does not expose an IR emitter option; "
        << "emitter state was not changed.\n";
}

void configureCameraOptions(
    const rs2::pipeline_profile& profile,
    const AppOptions& options)
{
    rs2::depth_sensor sensor =
        profile.get_device().first<rs2::depth_sensor>();

    const bool manual_camera_option_requested =
        options.exposure > 0 || options.gain > 0;
    if (manual_camera_option_requested) {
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

void drawResult(
    cv::Mat& display,
    const DetectionResult& observation,
    const DetectionResult& tracked,
    bool emitter_enabled,
    MarkerPolarity polarity)
{
    for (const cv::Point2f& point : observation.blobs) {
        cv::circle(
            display,
            cv::Point(cvRound(point.x), cvRound(point.y)),
            4,
            cv::Scalar(0, 220, 255),
            1,
            cv::LINE_AA);
    }

    if (tracked.found) {
        const cv::Scalar color(0, 255, 0);
        cv::rectangle(display, tracked.bbox, color, 2, cv::LINE_AA);

        const cv::Point center(
            cvRound(tracked.center.x),
            cvRound(tracked.center.y));
        cv::drawMarker(
            display,
            center,
            color,
            cv::MARKER_CROSS,
            16,
            2,
            cv::LINE_AA);

        const std::string label = "marker cluster";
        cv::putText(
            display,
            label,
            cv::Point(tracked.bbox.x, std::max(20, tracked.bbox.y - 8)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv::LINE_AA);

        const std::string xyz_label = tracked.xyz_valid
            ? cv::format(
                  "XYZ: (%.3f, %.3f, %.3f) m",
                  tracked.x_m,
                  tracked.y_m,
                  tracked.z_m)
            : "XYZ: depth unavailable";
        cv::putText(
            display,
            xyz_label,
            cv::Point(
                tracked.bbox.x,
                std::max(42, tracked.bbox.y + 18)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            tracked.xyz_valid ? color : cv::Scalar(0, 165, 255),
            1,
            cv::LINE_AA);
    } else if (observation.detected_this_frame) {
        cv::putText(
            display,
            "candidate cluster - confirming",
            cv::Point(12, 26),
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            cv::Scalar(0, 220, 255),
            1,
            cv::LINE_AA);
    } else {
        cv::putText(
            display,
            "no reflective cluster",
            cv::Point(12, 26),
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            cv::Scalar(0, 0, 255),
            1,
            cv::LINE_AA);
    }

    cv::putText(
        display,
        std::string("IR emitter: ") + (emitter_enabled ? "on" : "off") +
            " | markers: " +
            (polarity == MarkerPolarity::Dark ? "dark" : "bright"),
        cv::Point(12, display.rows - 12),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(220, 220, 220),
        1,
        cv::LINE_AA);
}

bool sameDetection(const DetectionResult& lhs, const DetectionResult& rhs)
{
    if (lhs.found != rhs.found ||
        lhs.detected_this_frame != rhs.detected_this_frame ||
        lhs.bbox != rhs.bbox ||
        lhs.blob_count != rhs.blob_count) {
        return false;
    }

    return squaredDistance(lhs.center, rhs.center) < 1e-4;
}

} // namespace

int runSelfTest()
{
    DetectionConfig config;
    config.polarity = MarkerPolarity::Bright;
    config.confirm_frames = 3;
    config.lost_frames = 2;

    cv::RNG random(0x12345);
    cv::Mat base(480, 640, CV_8UC1, cv::Scalar(0));
    cv::Mat noise(base.size(), CV_8UC1);
    random.fill(noise, cv::RNG::UNIFORM, 0, 18);
    cv::add(base, noise, base);

    cv::Mat four_markers = base.clone();
    const std::vector<cv::Point> marker_points{
        cv::Point(300, 200),
        cv::Point(325, 200),
        cv::Point(312, 214),
        cv::Point(300, 220)};
    for (std::size_t index = 0; index < marker_points.size(); ++index) {
        cv::circle(
            four_markers,
            marker_points[index],
            index == 0 ? 4 : 2,
            cv::Scalar(255),
            cv::FILLED);
    }

    const DetectionResult observation =
        detectReflectiveCluster(four_markers, config);
    if (!observation.detected_this_frame ||
        observation.blob_count < config.min_blobs) {
        std::cerr << "Self-test failed: four-marker cluster was not detected\n";
        return 1;
    }

    const cv::Point2f expected_center(309.25F, 208.5F);
    if (squaredDistance(observation.center, expected_center) > 5.0 * 5.0) {
        std::cerr << "Self-test failed: cluster center is inaccurate\n";
        return 1;
    }

    TargetTracker tracker(config);
    DetectionResult tracked;
    for (int frame = 0; frame < config.confirm_frames; ++frame) {
        tracked = tracker.update(observation);
    }
    if (!tracked.found) {
        std::cerr << "Self-test failed: temporal confirmation did not activate\n";
        return 1;
    }

    const DetectionResult empty_observation;
    for (int frame = 0; frame < config.lost_frames; ++frame) {
        tracked = tracker.update(empty_observation);
    }
    if (tracked.found) {
        std::cerr << "Self-test failed: target did not become lost\n";
        return 1;
    }

    DetectionConfig dark_config;
    dark_config.polarity = MarkerPolarity::Dark;
    dark_config.cluster_radius = 50.0;
    dark_config.pattern_tolerance = 0.15;
    dark_config.min_confidence = 0.75;

    cv::Mat bright_surface(480, 640, CV_8UC1, cv::Scalar(255));
    for (std::size_t index = 0; index < marker_points.size(); ++index) {
        cv::circle(
            bright_surface,
            marker_points[index],
            index == 0 ? 3 : 2,
            cv::Scalar(190),
            cv::FILLED);
    }
    const DetectionResult dark_observation =
        detectReflectiveCluster(bright_surface, dark_config);
    if (!dark_observation.detected_this_frame ||
        dark_observation.blob_count != 4) {
        std::cerr << "Self-test failed: dark four-point pattern was not detected\n";
        return 1;
    }

    cv::Mat wrong_pattern = base.clone();
    const std::vector<cv::Point> square_points{
        cv::Point(180, 300),
        cv::Point(210, 300),
        cv::Point(210, 330),
        cv::Point(180, 330)};
    for (const cv::Point& point : square_points) {
        cv::circle(wrong_pattern, point, 2, cv::Scalar(255), cv::FILLED);
    }
    const DetectionResult wrong_pattern_result =
        detectReflectiveCluster(wrong_pattern, config);
    if (wrong_pattern_result.detected_this_frame) {
        std::cerr << "Self-test failed: incorrect four-point layout was accepted\n";
        return 1;
    }

    cv::Mat two_markers = base.clone();
    cv::circle(two_markers, cv::Point(120, 140), 2, cv::Scalar(255), cv::FILLED);
    cv::circle(two_markers, cv::Point(140, 150), 2, cv::Scalar(255), cv::FILLED);
    const DetectionResult two_marker_result =
        detectReflectiveCluster(two_markers, config);
    if (two_marker_result.detected_this_frame) {
        std::cerr << "Self-test failed: two-point cluster passed the filter\n";
        return 1;
    }

    const rs2_intrinsics test_intrinsics{
        640,
        480,
        320.0F,
        240.0F,
        500.0F,
        500.0F,
        RS2_DISTORTION_NONE,
        {0.0F, 0.0F, 0.0F, 0.0F, 0.0F}};
    const float test_pixel[2]{320.0F, 240.0F};
    float test_point[3]{};
    rs2_deproject_pixel_to_point(
        test_point,
        &test_intrinsics,
        test_pixel,
        0.8F);
    if (std::abs(test_point[0]) > 1e-5F ||
        std::abs(test_point[1]) > 1e-5F ||
        std::abs(test_point[2] - 0.8F) > 1e-5F) {
        std::cerr << "Self-test failed: XYZ deprojection is inaccurate\n";
        return 1;
    }

    std::cout
        << "Self-test passed: detection, confirmation, loss, filtering and XYZ\n";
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
    const IrProfileChoice profile_choice = selectInfraredProfile(device);
    const IrProfileChoice depth_profile_choice = selectDepthProfile(
        device,
        profile_choice.width,
        profile_choice.height,
        profile_choice.fps);

    rs2::config config;
    config.enable_stream(
        RS2_STREAM_INFRARED,
        1,
        profile_choice.width,
        profile_choice.height,
        RS2_FORMAT_Y8,
        profile_choice.fps);
    config.enable_stream(
        RS2_STREAM_DEPTH,
        depth_profile_choice.width,
        depth_profile_choice.height,
        RS2_FORMAT_Z16,
        depth_profile_choice.fps);

    rs2::pipeline pipeline;
    const rs2::pipeline_profile active_profile = pipeline.start(config);
    configureEmitter(active_profile, options.emitter_enabled);
    configureCameraOptions(active_profile, options);
    const rs2_intrinsics ir_intrinsics =
        active_profile
            .get_stream(RS2_STREAM_INFRARED, 1)
            .as<rs2::video_stream_profile>()
            .get_intrinsics();

    std::cout
        << "D435i IR1 stream: "
        << profile_choice.width << "x" << profile_choice.height
        << " @ " << profile_choice.fps << " FPS, depth="
        << depth_profile_choice.width << "x" << depth_profile_choice.height
        << " @ " << depth_profile_choice.fps << " FPS, emitter="
        << (options.emitter_enabled ? "on" : "off")
        << ", markers="
        << (options.detection.polarity == MarkerPolarity::Dark
                ? "dark"
                : "bright")
        << '\n';

    if (!options.dump_ir_path.empty()) {
        const rs2::frameset frames = pipeline.wait_for_frames();
        const rs2::video_frame infrared = frames.get_infrared_frame(1);
        if (!infrared) {
            throw std::runtime_error("D435i did not return an Infrared 1 frame");
        }

        const cv::Mat wrapped(
            infrared.get_height(),
            infrared.get_width(),
            CV_8UC1,
            const_cast<void*>(infrared.get_data()),
            infrared.get_stride_in_bytes());
        const cv::Mat ir_image = wrapped.clone();
        if (!cv::imwrite(options.dump_ir_path, ir_image)) {
            throw std::runtime_error(
                "Failed to save the IR frame to '" + options.dump_ir_path + "'");
        }

        std::cout << "Saved IR frame: " << options.dump_ir_path << '\n';
        pipeline.stop();
        return 0;
    }

    constexpr const char* window_name = "D435i IR1 Reflective Marker";
    cv::namedWindow(window_name, cv::WINDOW_AUTOSIZE);

    TargetTracker tracker(options.detection);
    DetectionResult previous_output;
    bool have_previous_output = false;
    bool have_tracking_hint = false;
    int frames_without_near_candidate = 0;
    cv::Point2f tracking_hint{0.0F, 0.0F};
    double last_print_timestamp_ms = -std::numeric_limits<double>::infinity();

    while (true) {
        const rs2::frameset frames = pipeline.wait_for_frames();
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
        const cv::Mat ir_image = wrapped.clone();

        std::vector<DetectionResult> observations =
            detectReflectiveClusters(ir_image, options.detection);

        DetectionResult observation;
        if (!observations.empty()) {
            if (!have_tracking_hint) {
                observation = observations.front();
            } else {
                const auto nearest = std::min_element(
                    observations.begin(),
                    observations.end(),
                    [&](const DetectionResult& lhs, const DetectionResult& rhs) {
                        return squaredDistance(lhs.center, tracking_hint) <
                               squaredDistance(rhs.center, tracking_hint);
                    });

                const double jump_limit = options.detection.tracking_jump_limit;
                if (squaredDistance(nearest->center, tracking_hint) <=
                    jump_limit * jump_limit) {
                    observation = *nearest;
                }
            }
        }

        if (observation.detected_this_frame) {
            tracking_hint = observation.center;
            have_tracking_hint = true;
            frames_without_near_candidate = 0;
        } else if (have_tracking_hint) {
            ++frames_without_near_candidate;
            if (frames_without_near_candidate >=
                options.detection.lost_frames) {
                have_tracking_hint = false;
                frames_without_near_candidate = 0;
            }
        }

        DetectionResult tracked = tracker.update(observation);
        const rs2::depth_frame depth = frames.get_depth_frame();
        updateCameraXyz(tracked, depth, ir_intrinsics);

        cv::Mat display;
        cv::cvtColor(ir_image, display, cv::COLOR_GRAY2BGR);
        drawResult(
            display,
            observation,
            tracked,
            options.emitter_enabled,
            options.detection.polarity);
        cv::imshow(window_name, display);

        const int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }

        const double timestamp_ms = infrared.get_timestamp();
        if (options.detection.print_interval_ms == 0 ||
            timestamp_ms - last_print_timestamp_ms >=
                options.detection.print_interval_ms ||
            !have_previous_output ||
            !sameDetection(previous_output, tracked)) {
            std::cout
                << std::fixed << std::setprecision(3)
                << "timestamp_ms=" << timestamp_ms
                << " found=" << (tracked.found ? "true" : "false")
                << " bbox_x=" << tracked.bbox.x
                << " bbox_y=" << tracked.bbox.y
                << " bbox_w=" << tracked.bbox.width
                << " bbox_h=" << tracked.bbox.height
                << " blob_count=" << tracked.blob_count
                << " confidence=" << tracked.confidence
                << " xyz_valid=" << (tracked.xyz_valid ? "true" : "false")
                << " x_m=" << tracked.x_m
                << " y_m=" << tracked.y_m
                << " z_m=" << tracked.z_m
                << std::endl;

            last_print_timestamp_ms = timestamp_ms;
            previous_output = tracked;
            have_previous_output = true;
        }
    }

    pipeline.stop();
    return 0;
}

} // namespace detect_2d
