#pragma once

#include "detect_2d/types.hpp"

#include <opencv2/core.hpp>

#include <array>
#include <memory>

namespace detect_2d {

inline constexpr double kArucoMarkerSizeM = 0.0075;
inline constexpr int kArucoIdA = 0;
inline constexpr int kArucoIdC = 2;

std::array<cv::Point3d, 4> arucoMarkerObjectCorners(TargetFace face);
ArucoObservation detectArucoMarkers(const cv::Mat& ir_image);

class ArucoPoseEstimator {
public:
    ArucoPoseEstimator();
    ~ArucoPoseEstimator();

    PoseEstimate update(
        const ArucoObservation& observation,
        const cv::Matx33d& camera_matrix,
        const cv::Mat& distortion,
        double timestamp_ms);

    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

const char* faceName(TargetFace face);

} // namespace detect_2d
