#include "detect_2d/detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace detect_2d {
namespace {

double squaredDistance(const cv::Point2f& lhs, const cv::Point2f& rhs)
{
    const cv::Point2f delta = lhs - rhs;
    return static_cast<double>(delta.x) * delta.x +
           static_cast<double>(delta.y) * delta.y;
}

class DisjointSet {
public:
    explicit DisjointSet(std::size_t size)
        : parent_(size), rank_(size, 0)
    {
        std::iota(parent_.begin(), parent_.end(), 0);
    }

    std::size_t find(std::size_t index)
    {
        if (parent_[index] != index) {
            parent_[index] = find(parent_[index]);
        }
        return parent_[index];
    }

    void unite(std::size_t lhs, std::size_t rhs)
    {
        lhs = find(lhs);
        rhs = find(rhs);
        if (lhs == rhs) {
            return;
        }

        if (rank_[lhs] < rank_[rhs]) {
            std::swap(lhs, rhs);
        }
        parent_[rhs] = lhs;
        if (rank_[lhs] == rank_[rhs]) {
            ++rank_[lhs];
        }
    }

private:
    std::vector<std::size_t> parent_;
    std::vector<int> rank_;
};

std::vector<ImageBlob> extractBlobCandidates(
    const cv::Mat& ir_image,
    const DetectionConfig& config,
    int reference_width)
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
    const double resolution_scale =
        static_cast<double>(
            reference_width > 0 ? reference_width : ir_image.cols) /
        1280.0;
    const int effective_min_area = std::max(
        1,
        static_cast<int>(std::lround(
            config.min_area * resolution_scale * resolution_scale)));
    const int effective_max_area = std::max(
        effective_min_area,
        static_cast<int>(std::lround(
            config.max_area * resolution_scale * resolution_scale)));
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

    std::vector<ImageBlob> candidates;
    candidates.reserve(static_cast<std::size_t>(std::max(0, component_count - 1)));

    for (int label = 1; label < component_count; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        const int left = stats.at<int>(label, cv::CC_STAT_LEFT);
        const int top = stats.at<int>(label, cv::CC_STAT_TOP);
        const int width = stats.at<int>(label, cv::CC_STAT_WIDTH);
        const int height = stats.at<int>(label, cv::CC_STAT_HEIGHT);

        if (area < effective_min_area || area > effective_max_area) {
            continue;
        }

        const int shorter_side = std::max(1, std::min(width, height));
        const int longer_side = std::max(width, height);
        const double fill_ratio =
            static_cast<double>(area) / static_cast<double>(width * height);
        if (longer_side > 3.5 * shorter_side || fill_ratio < 0.20) {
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

        const double contrast = contrast_sum / contrast_count;
        const double intensity_score = detect_dark
            ? 1.0 - std::clamp(extreme_intensity / 255.0, 0.0, 1.0)
            : std::clamp(extreme_intensity / 255.0, 0.0, 1.0);
        const double contrast_score =
            std::clamp(contrast / 64.0, 0.0, 1.0);

        ImageBlob candidate;
        candidate.center = cv::Point2f(
            static_cast<float>(centroids.at<double>(label, 0)),
            static_cast<float>(centroids.at<double>(label, 1)));
        candidate.area = area;
        candidate.peak = extreme_intensity;
        candidate.contrast = contrast;
        candidate.quality =
            0.55 * intensity_score + 0.45 * contrast_score;
        candidates.push_back(candidate);
    }

    return candidates;
}

MarkerCluster makeCluster(
    const std::vector<ImageBlob>& candidates,
    const std::vector<std::size_t>& indices,
    const cv::Size& image_size)
{
    MarkerCluster cluster;
    cluster.detected_this_frame = true;
    cluster.blobs.reserve(indices.size());

    int min_x = image_size.width - 1;
    int min_y = image_size.height - 1;
    int max_x = 0;
    int max_y = 0;
    cv::Point2f center{0.0F, 0.0F};
    double quality_sum = 0.0;

    for (const std::size_t index : indices) {
        const ImageBlob& blob = candidates[index];
        cluster.blobs.push_back(blob);
        center += blob.center;
        quality_sum += blob.quality;
        min_x = std::min(min_x, static_cast<int>(std::floor(blob.center.x)));
        min_y = std::min(min_y, static_cast<int>(std::floor(blob.center.y)));
        max_x = std::max(max_x, static_cast<int>(std::ceil(blob.center.x)));
        max_y = std::max(max_y, static_cast<int>(std::ceil(blob.center.y)));
    }

    const float inverse_count =
        1.0F / static_cast<float>(cluster.blobs.size());
    cluster.center = center * inverse_count;
    cluster.bbox = cv::Rect(
        min_x,
        min_y,
        std::max(1, max_x - min_x + 1),
        std::max(1, max_y - min_y + 1));
    cluster.confidence =
        (quality_sum / static_cast<double>(cluster.blobs.size())) *
        std::min(1.0, static_cast<double>(cluster.blobs.size()) / 12.0);
    return cluster;
}

} // namespace

std::vector<MarkerCluster> detectMarkerClusters(
    const cv::Mat& ir_image,
    const DetectionConfig& config)
{
    const std::vector<ImageBlob> candidates =
        extractBlobCandidates(ir_image, config, ir_image.cols);
    std::vector<MarkerCluster> results;

    if (candidates.size() < static_cast<std::size_t>(config.min_blobs)) {
        return results;
    }

    const double scale = static_cast<double>(ir_image.cols) / 1280.0;
    const double radius = std::max(6.0, config.cluster_radius * scale);
    const double radius_squared = radius * radius;

    DisjointSet sets(candidates.size());
    for (std::size_t first = 0; first < candidates.size(); ++first) {
        for (std::size_t second = first + 1;
             second < candidates.size();
             ++second) {
            if (squaredDistance(
                    candidates[first].center,
                    candidates[second].center) <= radius_squared) {
                sets.unite(first, second);
            }
        }
    }

    std::vector<std::vector<std::size_t>> components(candidates.size());
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        components[sets.find(index)].push_back(index);
    }

    for (const std::vector<std::size_t>& component : components) {
        if (component.size() < static_cast<std::size_t>(config.min_blobs)) {
            continue;
        }

        std::vector<std::size_t> selected = component;
        if (selected.size() > static_cast<std::size_t>(config.max_blobs)) {
            cv::Point2f median_center{0.0F, 0.0F};
            for (const std::size_t index : selected) {
                median_center += candidates[index].center;
            }
            median_center *=
                1.0F / static_cast<float>(selected.size());
            std::sort(
                selected.begin(),
                selected.end(),
                [&](std::size_t lhs, std::size_t rhs) {
                    return squaredDistance(
                               candidates[lhs].center,
                               median_center) <
                           squaredDistance(
                               candidates[rhs].center,
                               median_center);
                });
            selected.resize(
                static_cast<std::size_t>(config.max_blobs));
            std::sort(selected.begin(), selected.end());
        }
        results.push_back(
            makeCluster(candidates, selected, ir_image.size()));
    }

    std::sort(
        results.begin(),
        results.end(),
        [](const MarkerCluster& lhs, const MarkerCluster& rhs) {
            if (lhs.blobs.size() != rhs.blobs.size()) {
                return lhs.blobs.size() > rhs.blobs.size();
            }
            return lhs.confidence > rhs.confidence;
        });

    if (!results.empty() &&
        results.front().blobs.size() >= 6 &&
        config.rescue_min_peak < config.min_peak &&
        config.rescue_max_area > config.max_area) {
        const int margin = std::max(
            20,
            static_cast<int>(std::lround(1.5 * radius)));
        cv::Rect roi(
            results.front().bbox.x - margin,
            results.front().bbox.y - margin,
            results.front().bbox.width + 2 * margin,
            results.front().bbox.height + 2 * margin);
        roi &= cv::Rect(0, 0, ir_image.cols, ir_image.rows);

        if (roi.width > 0 && roi.height > 0) {
            DetectionConfig rescue_config = config;
            rescue_config.min_peak = config.rescue_min_peak;
            rescue_config.max_area = config.rescue_max_area;
            std::vector<ImageBlob> rescue =
                extractBlobCandidates(
                    ir_image(roi),
                    rescue_config,
                    ir_image.cols);

            std::vector<ImageBlob> merged = results.front().blobs;
            for (ImageBlob blob : rescue) {
                blob.center += cv::Point2f(
                    static_cast<float>(roi.x),
                    static_cast<float>(roi.y));
                const bool duplicate = std::any_of(
                    merged.begin(),
                    merged.end(),
                    [&](const ImageBlob& existing) {
                        return squaredDistance(
                                   existing.center,
                                   blob.center) <= 2.0 * 2.0;
                    });
                if (!duplicate) {
                    merged.push_back(blob);
                }
            }

            std::stable_sort(
                merged.begin() + static_cast<std::ptrdiff_t>(
                                     results.front().blobs.size()),
                merged.end(),
                [](const ImageBlob& lhs, const ImageBlob& rhs) {
                    return lhs.quality > rhs.quality;
                });
            if (merged.size() >
                static_cast<std::size_t>(config.max_blobs)) {
                merged.resize(
                    static_cast<std::size_t>(config.max_blobs));
            }

            std::vector<std::size_t> indices(merged.size());
            std::iota(indices.begin(), indices.end(), 0);
            results.front() =
                makeCluster(merged, indices, ir_image.size());
        }
    }

    return results;
}

MarkerCluster detectMarkerCluster(
    const cv::Mat& ir_image,
    const DetectionConfig& config)
{
    const std::vector<MarkerCluster> results =
        detectMarkerClusters(ir_image, config);
    if (results.empty()) {
        return {};
    }
    return results.front();
}

} // namespace detect_2d
