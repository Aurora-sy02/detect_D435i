#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace detect_2d {

enum class MarkerPolarity {
    Dark,
    Bright
};

enum class TargetFace : std::uint8_t {
    A = 0,
    B = 1,
    C = 2
};

struct DetectionConfig {
    MarkerPolarity polarity = MarkerPolarity::Bright;
    double local_threshold = 15.0;
    int min_peak = 100;
    int rescue_min_peak = 80;
    int max_dark_peak = 215;
    int min_area = 25;
    int max_area = 200;
    int rescue_max_area = 600;
    double cluster_radius = 45.0;
    int min_blobs = 4;
    int max_blobs = 18;
    double pattern_tolerance = 0.10;
    int top_hat_kernel = 15;
    int print_interval_ms = 200;
};

struct ImageBlob {
    cv::Point2f center{0.0F, 0.0F};
    int area = 0;
    int peak = 0;
    double contrast = 0.0;
    double quality = 0.0;
};

struct TargetModelPoint {
    TargetFace face = TargetFace::A;
    int point_id = 0;
    cv::Point3d object_m;
    cv::Point2f face_xy_mm;
};

struct MarkerCluster {
    bool detected_this_frame = false;
    cv::Point2f center{0.0F, 0.0F};
    cv::Rect bbox;
    std::vector<ImageBlob> blobs;
    double confidence = 0.0;
};

struct MarkerMatch {
    TargetFace face = TargetFace::A;
    int point_id = 0;
    cv::Point3d object_m;
    cv::Point2f image;
    int blob_index = -1;
    bool inlier = false;
};

struct PoseEstimate {
    bool valid = false;
    bool locked = false;
    bool detected_this_frame = false;
    std::uint8_t face_mask = 0;
    int matched_count = 0;
    int inlier_count = 0;
    double reproj_rmse_px = 0.0;
    double max_reproj_px = 0.0;
    cv::Vec3d rvec{0.0, 0.0, 0.0};
    cv::Vec3d tvec{0.0, 0.0, 0.0};
    cv::Matx33d rotation = cv::Matx33d::eye();
    cv::Vec4d quaternion{0.0, 0.0, 0.0, 1.0};
    std::vector<MarkerMatch> matches;
};

} // namespace detect_2d
