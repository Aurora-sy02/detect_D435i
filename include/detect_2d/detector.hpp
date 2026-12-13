#pragma once

#include "detect_2d/types.hpp"

#include <vector>

namespace detect_2d {

std::vector<MarkerCluster> detectMarkerClusters(
    const cv::Mat& ir_image,
    const DetectionConfig& config);

MarkerCluster detectMarkerCluster(
    const cv::Mat& ir_image,
    const DetectionConfig& config);

} // namespace detect_2d
