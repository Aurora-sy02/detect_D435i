#pragma once

#include "detect_2d/types.hpp"

namespace detect_2d {

class TargetTracker {
public:
    explicit TargetTracker(const DetectionConfig& config);

    DetectionResult update(const DetectionResult& observation);

private:
    DetectionConfig config_;
    bool has_candidate_ = false;
    bool confirmed_ = false;
    int consecutive_hits_ = 0;
    int consecutive_misses_ = 0;
    cv::Point2f candidate_center_{0.0F, 0.0F};
    cv::Point2f smoothed_center_{0.0F, 0.0F};
    DetectionResult last_observation_;
};

} // namespace detect_2d
