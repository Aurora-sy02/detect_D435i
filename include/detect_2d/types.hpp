#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace detect_2d {

enum class TargetFace : std::uint8_t {
    A = 0,
    B = 1,
    C = 2
};

struct ArucoTagObservation {
    int id = -1;
    TargetFace face = TargetFace::A;
    std::array<cv::Point2f, 4> corners;
    bool inlier = false;
};

struct ArucoObservation {
    bool detected_this_frame = false;
    bool inverted = false;
    std::vector<int> visible_ids;
    std::vector<ArucoTagObservation> tags;
};

struct ArucoCornerMatch {
    TargetFace face = TargetFace::A;
    int tag_id = -1;
    int corner_index = 0;
    cv::Point3d object_m;
    cv::Point2f image;
    bool inlier = false;
};

struct PoseEstimate {
    bool valid = false;
    bool locked = false;
    bool detected_this_frame = false;
    std::uint8_t face_mask = 0;
    int tag_count = 0;
    int matched_count = 0;
    int inlier_count = 0;
    double reproj_rmse_px = 0.0;
    double max_reproj_px = 0.0;
    cv::Vec3d rvec{0.0, 0.0, 0.0};
    cv::Vec3d tvec{0.0, 0.0, 0.0};
    cv::Matx33d rotation = cv::Matx33d::eye();
    cv::Vec4d quaternion{0.0, 0.0, 0.0, 1.0};
    std::vector<ArucoCornerMatch> matches;
};

} // namespace detect_2d
