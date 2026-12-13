#pragma once

#include "detect_2d/types.hpp"

#include <opencv2/core.hpp>

#include <memory>
#include <vector>

namespace detect_2d {

struct PoseConfig {
    double signature_tolerance = 0.10;
    double homography_rmse_px = 2.0;
    double reproj_error_px = 2.0;
    double max_reproj_error_px = 4.0;
    double tracking_gate_px = 12.0;
    double smoothing_alpha = 0.35;
    double min_inlier_ratio = 0.75;
    int init_min_points_per_face = 5;
    int init_min_inliers = 7;
    int track_min_inliers = 4;
    int confirm_frames = 2;
    int lost_frames = 5;
};

class PoseEstimator {
public:
    explicit PoseEstimator(const PoseConfig& config);
    ~PoseEstimator();

    PoseEstimate update(
        const std::vector<MarkerCluster>& clusters,
        const cv::Matx33d& camera_matrix,
        const cv::Mat& distortion,
        double timestamp_ms);

    void reset();

private:
    struct Impl;
    PoseConfig config_;
    std::unique_ptr<Impl> impl_;
};

const char* faceName(TargetFace face);
const std::vector<TargetModelPoint>& targetModel();

} // namespace detect_2d
