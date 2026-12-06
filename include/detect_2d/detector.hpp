#pragma once

#include "detect_2d/types.hpp"

#include <opencv2/core.hpp>

#include <vector>

namespace detect_2d {

std::vector<DetectionResult> detectReflectiveClusters(
    const cv::Mat& ir_image,
    const DetectionConfig& config);

DetectionResult detectReflectiveCluster(
    const cv::Mat& ir_image,
    const DetectionConfig& config);

} // namespace detect_2d
