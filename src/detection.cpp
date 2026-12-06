#include "detect_2d/detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace detect_2d {
namespace {

struct BlobCandidate {
    cv::Point2f center;
    int area = 0;
    int peak = 0;
    double contrast = 0.0;
};

double squaredDistance(const cv::Point2f& lhs, const cv::Point2f& rhs)
{
    const cv::Point2f delta = lhs - rhs;
    return static_cast<double>(delta.x) * delta.x +
           static_cast<double>(delta.y) * delta.y;
}

const std::array<cv::Point2f, 4> kMarkerLayout{{
    {0.0F, 0.0F},
    {30.0F, 0.0F},
    {12.0F, 14.0F},
    {0.0F, 25.0F}}};

std::array<double, 6> shapeSignature(const std::array<cv::Point2f, 4>& points)
{
    std::array<double, 6> distances{};
    std::size_t index = 0;

    for (std::size_t first = 0; first < points.size(); ++first) {
        for (std::size_t second = first + 1; second < points.size(); ++second) {
            distances[index++] = std::sqrt(squaredDistance(points[first], points[second]));
        }
    }

    std::sort(distances.begin(), distances.end(), std::greater<double>());
    const double longest = distances.front();
    if (longest <= std::numeric_limits<double>::epsilon()) {
        return {};
    }

    for (double& distance : distances) {
        distance /= longest;
    }
    return distances;
}

double patternError(
    const std::array<cv::Point2f, 4>& observed_points,
    double& minimum_pair_distance)
{
    static const std::array<double, 6> expected_signature =
        shapeSignature(kMarkerLayout);

    std::array<double, 6> observed_distances{};
    std::size_t index = 0;
    double minimum_distance = std::numeric_limits<double>::infinity();

    for (std::size_t first = 0; first < observed_points.size(); ++first) {
        for (std::size_t second = first + 1; second < observed_points.size(); ++second) {
            const double distance = std::sqrt(
                squaredDistance(observed_points[first], observed_points[second]));
            observed_distances[index++] = distance;
            minimum_distance = std::min(minimum_distance, distance);
        }
    }

    minimum_pair_distance = minimum_distance;
    std::sort(
        observed_distances.begin(),
        observed_distances.end(),
        std::greater<double>());

    const double longest = observed_distances.front();
    if (longest <= std::numeric_limits<double>::epsilon()) {
        return std::numeric_limits<double>::infinity();
    }

    double error = 0.0;
    for (std::size_t i = 0; i < observed_distances.size(); ++i) {
        const double normalized = observed_distances[i] / longest;
        error += std::abs(normalized - expected_signature[i]);
    }
    return error / static_cast<double>(observed_distances.size());
}

std::vector<BlobCandidate> extractBlobCandidates(
    const cv::Mat& ir_image,
    const DetectionConfig& config)
{
    if (ir_image.empty() || ir_image.type() != CV_8UC1) {
        throw std::invalid_argument("IR detector expects a non-empty CV_8UC1 image");
    }

    cv::Mat smoothed;
    cv::GaussianBlur(ir_image, smoothed, cv::Size(3, 3), 0.0);

    const cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(config.top_hat_kernel, config.top_hat_kernel));

    const bool detect_dark = config.polarity == MarkerPolarity::Dark;
    cv::Mat local_contrast;
    cv::morphologyEx(
        smoothed,
        local_contrast,
        detect_dark ? cv::MORPH_BLACKHAT : cv::MORPH_TOPHAT,
        kernel);

    cv::Mat contrast_mask;
    cv::threshold(
        local_contrast,
        contrast_mask,
        config.local_threshold,
        255,
        cv::THRESH_BINARY);

    cv::Mat intensity_mask;
    cv::compare(
        smoothed,
        detect_dark ? config.max_dark_peak : config.min_peak,
        intensity_mask,
        detect_dark ? cv::CMP_LE : cv::CMP_GE);

    cv::Mat candidate_mask;
    cv::bitwise_and(contrast_mask, intensity_mask, candidate_mask);

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int component_count = cv::connectedComponentsWithStats(
        candidate_mask,
        labels,
        stats,
        centroids,
        8,
        CV_32S);

    std::vector<BlobCandidate> candidates;
    candidates.reserve(static_cast<std::size_t>(std::max(0, component_count - 1)));

    for (int label = 1; label < component_count; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        const int left = stats.at<int>(label, cv::CC_STAT_LEFT);
        const int top = stats.at<int>(label, cv::CC_STAT_TOP);
        const int width = stats.at<int>(label, cv::CC_STAT_WIDTH);
        const int height = stats.at<int>(label, cv::CC_STAT_HEIGHT);

        if (area < config.min_area || area > config.max_area) {
            continue;
        }

        const int shorter_side = std::max(1, std::min(width, height));
        const int longer_side = std::max(width, height);
        const double fill_ratio =
            static_cast<double>(area) / static_cast<double>(width * height);
        if (longer_side > 2.5 * shorter_side || fill_ratio < 0.25) {
            continue;
        }

        int extreme_intensity =
            detect_dark ? std::numeric_limits<int>::max() : 0;
        double contrast_sum = 0.0;
        int contrast_count = 0;

        for (int row = top; row < top + height; ++row) {
            const int* label_row = labels.ptr<int>(row);
            const std::uint8_t* intensity_row = smoothed.ptr<std::uint8_t>(row);
            const std::uint8_t* contrast_row = local_contrast.ptr<std::uint8_t>(row);

            for (int column = left; column < left + width; ++column) {
                if (label_row[column] != label) {
                    continue;
                }
                const int intensity = intensity_row[column];
                if (detect_dark) {
                    extreme_intensity = std::min(extreme_intensity, intensity);
                } else {
                    extreme_intensity = std::max(extreme_intensity, intensity);
                }
                contrast_sum += contrast_row[column];
                ++contrast_count;
            }
        }

        if (contrast_count == 0) {
            continue;
        }
        if ((detect_dark && extreme_intensity > config.max_dark_peak) ||
            (!detect_dark && extreme_intensity < config.min_peak)) {
            continue;
        }

        BlobCandidate candidate;
        candidate.center = cv::Point2f(
            static_cast<float>(centroids.at<double>(label, 0)),
            static_cast<float>(centroids.at<double>(label, 1)));
        candidate.area = area;
        candidate.peak = extreme_intensity;
        candidate.contrast = contrast_sum / contrast_count;
        candidates.push_back(candidate);
    }

    return candidates;
}

} // namespace

std::vector<DetectionResult> detectReflectiveClusters(
    const cv::Mat& ir_image,
    const DetectionConfig& config)
{
    const std::vector<BlobCandidate> candidates = extractBlobCandidates(ir_image, config);
    std::vector<DetectionResult> results;

    if (candidates.size() < 4) {
        return results;
    }

    std::vector<bool> visited(candidates.size(), false);
    std::vector<std::vector<std::size_t>> clusters;

    for (std::size_t seed = 0; seed < candidates.size(); ++seed) {
        if (visited[seed]) {
            continue;
        }

        std::vector<std::size_t> cluster;
        std::vector<std::size_t> pending{seed};
        visited[seed] = true;

        while (!pending.empty()) {
            const std::size_t current = pending.back();
            pending.pop_back();
            cluster.push_back(current);

            for (std::size_t other = 0; other < candidates.size(); ++other) {
                if (visited[other]) {
                    continue;
                }

                if (squaredDistance(candidates[current].center, candidates[other].center) <=
                    config.cluster_radius * config.cluster_radius) {
                    visited[other] = true;
                    pending.push_back(other);
                }
            }
        }

        if (cluster.size() >= static_cast<std::size_t>(config.min_blobs) &&
            cluster.size() <= static_cast<std::size_t>(config.max_blobs)) {
            clusters.push_back(std::move(cluster));
        }
    }

    for (const std::vector<std::size_t>& cluster : clusters) {
        for (std::size_t a = 0; a + 3 < cluster.size(); ++a) {
            for (std::size_t b = a + 1; b + 2 < cluster.size(); ++b) {
                for (std::size_t c = b + 1; c + 1 < cluster.size(); ++c) {
                    for (std::size_t d = c + 1; d < cluster.size(); ++d) {
                        const std::array<std::size_t, 4> indices{
                            cluster[a], cluster[b], cluster[c], cluster[d]};
                        std::array<cv::Point2f, 4> observed_points{};
                        int minimum_area = std::numeric_limits<int>::max();
                        int maximum_area = 0;
                        double mean_peak = 0.0;
                        double mean_contrast = 0.0;

                        for (std::size_t i = 0; i < indices.size(); ++i) {
                            const BlobCandidate& candidate = candidates[indices[i]];
                            observed_points[i] = candidate.center;
                            minimum_area = std::min(minimum_area, candidate.area);
                            maximum_area = std::max(maximum_area, candidate.area);
                            mean_peak += candidate.peak;
                            mean_contrast += candidate.contrast;
                        }

                        if (maximum_area > 8 * minimum_area) {
                            continue;
                        }
                        std::array<int, 4> sorted_areas{};
                        for (std::size_t i = 0; i < indices.size(); ++i) {
                            sorted_areas[i] = candidates[indices[i]].area;
                        }
                        std::sort(
                            sorted_areas.begin(),
                            sorted_areas.end(),
                            std::greater<int>());
                        if (sorted_areas[0] < 1.8 * sorted_areas[1]) {
                            continue;
                        }

                        double minimum_pair_distance = 0.0;
                        const double error =
                            patternError(observed_points, minimum_pair_distance);
                        if (!std::isfinite(error) ||
                            error > config.pattern_tolerance ||
                            minimum_pair_distance < 4.0) {
                            continue;
                        }

                        mean_peak /= static_cast<double>(indices.size());
                        mean_contrast /= static_cast<double>(indices.size());

                        cv::Point2f center{0.0F, 0.0F};
                        int min_x = ir_image.cols - 1;
                        int min_y = ir_image.rows - 1;
                        int max_x = 0;
                        int max_y = 0;
                        for (const cv::Point2f& point : observed_points) {
                            center += point;
                            min_x = std::min(min_x, static_cast<int>(std::floor(point.x)));
                            min_y = std::min(min_y, static_cast<int>(std::floor(point.y)));
                            max_x = std::max(max_x, static_cast<int>(std::ceil(point.x)));
                            max_y = std::max(max_y, static_cast<int>(std::ceil(point.y)));
                        }
                        center.x /= static_cast<float>(observed_points.size());
                        center.y /= static_cast<float>(observed_points.size());

                        const int bbox_width = max_x - min_x + 1;
                        const int bbox_height = max_y - min_y + 1;
                        const double bbox_aspect =
                            static_cast<double>(std::max(bbox_width, bbox_height)) /
                            static_cast<double>(std::max(
                                1,
                                std::min(bbox_width, bbox_height)));
                        if (bbox_aspect > 4.0) {
                            continue;
                        }

                        double mean_radius = 0.0;
                        for (const cv::Point2f& point : observed_points) {
                            mean_radius += std::sqrt(squaredDistance(point, center));
                        }
                        mean_radius /= static_cast<double>(observed_points.size());

                        const double shape_score =
                            config.pattern_tolerance > 0.0
                                ? 1.0 - std::clamp(
                                      error / config.pattern_tolerance,
                                      0.0,
                                      1.0)
                                : 1.0;
                        const double compactness =
                            1.0 - std::clamp(
                                      mean_radius / config.cluster_radius,
                                      0.0,
                                      1.0);
                        const double peak_score =
                            std::clamp(mean_peak / 255.0, 0.0, 1.0);
                        const double contrast_score =
                            std::clamp(mean_contrast / 64.0, 0.0, 1.0);
                        const double polarity_score =
                            config.polarity == MarkerPolarity::Dark
                                ? contrast_score
                                : peak_score;
                        const double score =
                            0.50 * shape_score +
                            0.15 * compactness +
                            0.20 * polarity_score +
                            0.15 * contrast_score;

                        if (score < config.min_confidence) {
                            continue;
                        }

                        DetectionResult result;
                        result.detected_this_frame = true;
                        result.center = center;
                        result.blob_count = static_cast<int>(observed_points.size());
                        result.confidence = score;
                        result.blobs.assign(
                            observed_points.begin(),
                            observed_points.end());
                        result.bbox = cv::Rect(
                            min_x,
                            min_y,
                            std::max(1, bbox_width),
                            std::max(1, bbox_height));
                        results.push_back(std::move(result));
                    }
                }
            }
        }
    }

    std::sort(
        results.begin(),
        results.end(),
        [](const DetectionResult& lhs, const DetectionResult& rhs) {
            return lhs.confidence > rhs.confidence;
        });
    return results;
}

DetectionResult detectReflectiveCluster(
    const cv::Mat& ir_image,
    const DetectionConfig& config)
{
    std::vector<DetectionResult> results =
        detectReflectiveClusters(ir_image, config);
    if (results.empty()) {
        return {};
    }
    return results.front();
}

} // namespace detect_2d
