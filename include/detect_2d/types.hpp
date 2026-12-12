#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace detect_2d {

enum class MarkerPolarity {
    Dark,
    Bright
};

struct DetectionConfig {
    MarkerPolarity polarity = MarkerPolarity::Bright;
    double local_threshold = 8.0;
    int min_peak = 80;
    int max_dark_peak = 215;
    int min_area = 3;
    int max_area = 80;
    double cluster_radius = 50.0;
    int min_blobs = 4;
    int max_blobs = 10;
    double pattern_tolerance = 0.15;
    double min_confidence = 0.75;
    int confirm_frames = 3;
    int lost_frames = 20;
    int print_interval_ms = 200;
    int top_hat_kernel = 15;
    double tracking_jump_limit = 80.0;
    double smoothing_alpha = 0.45;
};

struct DetectionResult {
    bool found = false;
    bool detected_this_frame = false;
    cv::Point2f center{0.0F, 0.0F};
    cv::Rect bbox;
    std::vector<cv::Point2f> blobs;
    int blob_count = 0;
    double confidence = 0.0;
    bool xyz_valid = false;
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;
};

} // namespace detect_2d
