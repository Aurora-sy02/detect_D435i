#include "detect_2d/tracker.hpp"

#include <algorithm>
#include <cmath>

namespace detect_2d {
namespace {

double squaredDistance(const cv::Point2f& lhs, const cv::Point2f& rhs)
{
    const cv::Point2f delta = lhs - rhs;
    return static_cast<double>(delta.x) * delta.x +
           static_cast<double>(delta.y) * delta.y;
}

} // namespace

TargetTracker::TargetTracker(const DetectionConfig& config)
    : config_(config)
{
}

DetectionResult TargetTracker::update(const DetectionResult& observation)
{
    if (observation.detected_this_frame) {
        const bool matches_previous =
            has_candidate_ &&
            squaredDistance(observation.center, candidate_center_) <=
                config_.tracking_jump_limit * config_.tracking_jump_limit;

        if (matches_previous) {
            consecutive_hits_ = std::min(
                consecutive_hits_ + 1,
                config_.confirm_frames);
        } else {
            if (confirmed_) {
                confirmed_ = false;
            }
            consecutive_hits_ = 1;
            smoothed_center_ = observation.center;
        }

        has_candidate_ = true;
        candidate_center_ = observation.center;
        consecutive_misses_ = 0;

        if (!confirmed_ && consecutive_hits_ >= config_.confirm_frames) {
            confirmed_ = true;
        }

        if (confirmed_) {
            const double alpha = config_.smoothing_alpha;
            smoothed_center_.x = static_cast<float>(
                alpha * observation.center.x +
                (1.0 - alpha) * smoothed_center_.x);
            smoothed_center_.y = static_cast<float>(
                alpha * observation.center.y +
                (1.0 - alpha) * smoothed_center_.y);
        }

        last_observation_ = observation;
        if (confirmed_) {
            last_observation_.center = smoothed_center_;
        }
    } else {
        has_candidate_ = false;
        consecutive_hits_ = 0;
        ++consecutive_misses_;

        if (confirmed_ && consecutive_misses_ >= config_.lost_frames) {
            confirmed_ = false;
        }

        last_observation_.detected_this_frame = false;
    }

    DetectionResult result = last_observation_;
    result.found = confirmed_;
    result.detected_this_frame = observation.detected_this_frame;
    if (confirmed_) {
        result.center = smoothed_center_;
    }
    return result;
}

} // namespace detect_2d
