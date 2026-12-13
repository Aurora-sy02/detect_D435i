#include "detect_2d/pose.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace detect_2d {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kApothemMm = 21.5;

bool poseDebugEnabled()
{
    static const bool enabled = std::getenv("DETECT_6D_DEBUG") != nullptr;
    return enabled;
}

struct FaceDefinition {
    TargetFace face;
    double angle_deg;
    std::array<cv::Point2f, 6> face_xy_mm;
};

std::vector<TargetModelPoint> buildModel()
{
    const std::array<FaceDefinition, 3> faces{{
        {TargetFace::A,
         0.0,
         {{{30.0F, -7.0F},
           {27.0F, 7.0F},
           {12.0F, 8.0F},
           {2.0F, -8.0F},
           {-16.0F, 7.0F},
           {-29.0F, -1.0F}}}},
        {TargetFace::B,
         60.0,
         {{{30.0F, 7.0F},
           {25.0F, -7.0F},
           {11.0F, 0.0F},
           {-4.0F, 8.0F},
           {-20.0F, -8.0F},
           {-30.0F, 2.0F}}}},
        {TargetFace::C,
         -60.0,
         {{{31.0F, 0.0F},
           {19.0F, -8.0F},
           {14.0F, 8.0F},
           {-1.0F, -8.0F},
           {-17.0F, 7.0F},
           {-30.0F, -2.0F}}}},
    }};

    std::vector<TargetModelPoint> result;
    result.reserve(18);
    for (const FaceDefinition& face : faces) {
        const double angle = face.angle_deg * kPi / 180.0;
        const double sine = std::sin(angle);
        const double cosine = std::cos(angle);

        for (int index = 0; index < 6; ++index) {
            const float r_mm = face.face_xy_mm[static_cast<std::size_t>(index)].x;
            const float s_mm = face.face_xy_mm[static_cast<std::size_t>(index)].y;
            TargetModelPoint point;
            point.face = face.face;
            point.point_id = index + 1;
            point.face_xy_mm = face.face_xy_mm[static_cast<std::size_t>(index)];
            point.object_m = cv::Point3d(
                static_cast<double>(r_mm) / 1000.0,
                (kApothemMm * sine + s_mm * cosine) / 1000.0,
                (-kApothemMm * cosine + s_mm * sine) / 1000.0);
            result.push_back(point);
        }
    }
    return result;
}

double squaredDistance(const cv::Point2f& lhs, const cv::Point2f& rhs)
{
    const cv::Point2f delta = lhs - rhs;
    return static_cast<double>(delta.x) * delta.x +
           static_cast<double>(delta.y) * delta.y;
}

std::vector<double> shapeSignature(const std::vector<cv::Point2f>& points)
{
    std::vector<double> distances;
    distances.reserve(points.size() * (points.size() - 1) / 2);
    for (std::size_t first = 0; first < points.size(); ++first) {
        for (std::size_t second = first + 1; second < points.size(); ++second) {
            distances.push_back(std::sqrt(
                squaredDistance(points[first], points[second])));
        }
    }

    std::sort(distances.begin(), distances.end(), std::greater<double>());
    if (distances.empty() ||
        distances.front() <= std::numeric_limits<double>::epsilon()) {
        return {};
    }
    const double longest = distances.front();
    for (double& distance : distances) {
        distance /= longest;
    }
    return distances;
}

double signatureError(
    const std::vector<double>& lhs,
    const std::vector<double>& rhs)
{
    if (lhs.size() != rhs.size() || lhs.empty()) {
        return std::numeric_limits<double>::infinity();
    }

    double error = 0.0;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        error += std::abs(lhs[index] - rhs[index]);
    }
    return error / static_cast<double>(lhs.size());
}

void enumerateCombinations(
    int count,
    int choose,
    const std::function<void(const std::vector<int>&)>& visitor)
{
    if (choose < 0 || choose > count) {
        return;
    }

    std::vector<int> current(static_cast<std::size_t>(choose));
    std::function<void(int, int)> recurse =
        [&](int start, int depth) {
            if (depth == choose) {
                visitor(current);
                return;
            }
            for (int value = start; value <= count - (choose - depth); ++value) {
                current[static_cast<std::size_t>(depth)] = value;
                recurse(value + 1, depth + 1);
            }
        };
    recurse(0, 0);
}

std::array<int, 3> bestTriangle(const std::vector<cv::Point2f>& points)
{
    std::array<int, 3> best{0, 1, 2};
    double best_area = -1.0;
    for (int first = 0; first < static_cast<int>(points.size()); ++first) {
        for (int second = first + 1;
             second < static_cast<int>(points.size());
             ++second) {
            for (int third = second + 1;
                 third < static_cast<int>(points.size());
                 ++third) {
                const cv::Point2f a = points[static_cast<std::size_t>(first)];
                const cv::Point2f b = points[static_cast<std::size_t>(second)];
                const cv::Point2f c = points[static_cast<std::size_t>(third)];
                const double area = std::abs(
                    static_cast<double>(b.x - a.x) * (c.y - a.y) -
                    static_cast<double>(b.y - a.y) * (c.x - a.x));
                if (area > best_area) {
                    best_area = area;
                    best = {first, second, third};
                }
            }
        }
    }
    return best;
}

double projectionRms(
    const std::vector<cv::Point2f>& source,
    const std::vector<cv::Point2f>& image,
    const cv::Mat& transform)
{
    if (transform.empty()) {
        return std::numeric_limits<double>::infinity();
    }

    cv::Mat source_mat(
        static_cast<int>(source.size()),
        1,
        CV_32FC2,
        const_cast<cv::Point2f*>(source.data()));
    cv::Mat projected;
    if (transform.rows == 2) {
        cv::transform(source_mat, projected, transform);
    } else {
        cv::perspectiveTransform(source_mat, projected, transform);
    }

    double sum = 0.0;
    for (int index = 0; index < projected.rows; ++index) {
        const cv::Point2f point = projected.at<cv::Point2f>(index);
        const cv::Point2f expected =
            image[static_cast<std::size_t>(index)];
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
            return std::numeric_limits<double>::infinity();
        }
        sum += squaredDistance(point, expected);
    }
    return std::sqrt(sum / static_cast<double>(projected.rows));
}

struct TemplateSubset {
    TargetFace face = TargetFace::A;
    std::vector<int> local_indices;
    std::vector<int> model_indices;
    std::vector<cv::Point2f> face_points;
    std::vector<double> signature;
};

std::vector<TemplateSubset> makeTemplateSubsets(int count)
{
    std::vector<TemplateSubset> result;
    for (int face_index = 0; face_index < 3; ++face_index) {
        const TargetFace face = static_cast<TargetFace>(face_index);
        enumerateCombinations(
            6,
            count,
            [&](const std::vector<int>& local_indices) {
                TemplateSubset subset;
                subset.face = face;
                subset.local_indices = local_indices;
                for (const int local_index : local_indices) {
                    subset.face_points.push_back(
                        targetModel()[static_cast<std::size_t>(
                            face_index * 6 + local_index)].face_xy_mm);
                    subset.model_indices.push_back(face_index * 6 + local_index);
                }
                subset.signature = shapeSignature(subset.face_points);
                result.push_back(std::move(subset));
            });
    }
    return result;
}

struct RawHypothesis {
    const TemplateSubset* subset = nullptr;
    std::vector<int> observed_indices;
    double signature_error = std::numeric_limits<double>::infinity();
};

struct FaceHypothesis {
    TargetFace face = TargetFace::A;
    std::vector<int> observed_indices;
    std::vector<int> model_indices;
    double signature_error = std::numeric_limits<double>::infinity();
    double homography_rms = std::numeric_limits<double>::infinity();
};

std::optional<FaceHypothesis> homographyFromPermutation(
    const RawHypothesis& raw,
    const std::vector<cv::Point2f>& observed_points,
    const std::vector<int>& permutation,
    double maximum_rms)
{
    const std::vector<cv::Point2f>& source_points =
        raw.subset->face_points;
    std::vector<cv::Point2f> source_in_order;
    source_in_order.reserve(permutation.size());
    for (const int index : permutation) {
        source_in_order.push_back(
            source_points[static_cast<std::size_t>(index)]);
    }

    const cv::Mat homography = cv::findHomography(
        source_in_order,
        observed_points,
        0);
    const double rms = projectionRms(
        source_in_order,
        observed_points,
        homography);
    if (!std::isfinite(rms) || rms > maximum_rms) {
        return std::nullopt;
    }

    FaceHypothesis result;
    result.face = raw.subset->face;
    result.observed_indices = raw.observed_indices;
    result.signature_error = raw.signature_error;
    result.homography_rms = rms;
    result.model_indices.reserve(permutation.size());
    for (const int index : permutation) {
        result.model_indices.push_back(
            raw.subset->model_indices[static_cast<std::size_t>(index)]);
    }
    return result;
}

std::vector<FaceHypothesis> generateFaceHypotheses(
    const MarkerCluster& cluster,
    int count,
    const PoseConfig& config)
{
    std::vector<cv::Point2f> observed;
    observed.reserve(cluster.blobs.size());
    for (const ImageBlob& blob : cluster.blobs) {
        observed.push_back(blob.center);
    }

    const std::vector<TemplateSubset> templates =
        makeTemplateSubsets(count);
    std::array<std::vector<RawHypothesis>, 3> raw_by_face;
    std::array<double, 3> minimum_errors{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity()};

    enumerateCombinations(
        static_cast<int>(observed.size()),
        count,
        [&](const std::vector<int>& combination) {
            std::vector<cv::Point2f> points;
            points.reserve(combination.size());
            for (const int index : combination) {
                points.push_back(
                    observed[static_cast<std::size_t>(index)]);
            }
            const std::vector<double> signature = shapeSignature(points);
            for (const TemplateSubset& subset : templates) {
                const int face_index =
                    static_cast<int>(subset.face);
                const double error =
                    signatureError(signature, subset.signature);
                minimum_errors[static_cast<std::size_t>(face_index)] =
                    std::min(
                        minimum_errors[static_cast<std::size_t>(face_index)],
                        error);
                if (error <= config.signature_tolerance) {
                    raw_by_face[static_cast<std::size_t>(face_index)]
                        .push_back(RawHypothesis{
                            &subset,
                            combination,
                            error});
                }
            }
        });

    std::vector<FaceHypothesis> hypotheses;
    constexpr std::size_t kRawPerFace = 32;
    constexpr std::size_t kHypothesesPerFace = 8;
    constexpr std::size_t kAffinePermutations = 6;

    for (std::size_t face_index = 0;
         face_index < raw_by_face.size();
         ++face_index) {
        std::vector<RawHypothesis>& raw_list = raw_by_face[face_index];
        if (poseDebugEnabled()) {
            std::cerr
                << "pose-debug: k=" << count
                << " face=" << face_index
                << " min_signature_error=" << minimum_errors[face_index];
        }
        std::sort(
            raw_list.begin(),
            raw_list.end(),
            [](const RawHypothesis& lhs, const RawHypothesis& rhs) {
                return lhs.signature_error < rhs.signature_error;
            });
        if (raw_list.size() > kRawPerFace) {
            raw_list.resize(kRawPerFace);
        }
        if (poseDebugEnabled()) {
            std::cerr
                << "pose-debug: k=" << count
                << " face=" << face_index
                << " raw=" << raw_list.size();
        }

        std::vector<FaceHypothesis> face_hypotheses;
        for (const RawHypothesis& raw : raw_list) {
            std::vector<cv::Point2f> observed_points;
            observed_points.reserve(raw.observed_indices.size());
            for (const int index : raw.observed_indices) {
                observed_points.push_back(
                    observed[static_cast<std::size_t>(index)]);
            }

            std::vector<int> permutation(
                static_cast<std::size_t>(count));
            std::iota(permutation.begin(), permutation.end(), 0);
            const std::array<int, 3> anchors =
                bestTriangle(raw.subset->face_points);

            std::vector<std::pair<double, std::vector<int>>> ranked;
            do {
                std::array<int, 3> destination_indices{};
                for (int source_index = 0; source_index < count; ++source_index) {
                    const auto found = std::find(
                        permutation.begin(),
                        permutation.end(),
                        source_index);
                    if (found != permutation.end()) {
                        destination_indices[
                            static_cast<std::size_t>(source_index)] =
                            static_cast<int>(
                                std::distance(permutation.begin(), found));
                    }
                }

                std::vector<cv::Point2f> source_triangle;
                std::vector<cv::Point2f> image_triangle;
                for (const int anchor : anchors) {
                    source_triangle.push_back(
                        raw.subset->face_points[
                            static_cast<std::size_t>(anchor)]);
                    image_triangle.push_back(
                        observed_points[static_cast<std::size_t>(
                            destination_indices[
                                static_cast<std::size_t>(anchor)])]);
                }

                const cv::Mat affine =
                    cv::getAffineTransform(source_triangle, image_triangle);
                std::vector<cv::Point2f> predicted;
                predicted.reserve(raw.subset->face_points.size());
                for (const int index : permutation) {
                    predicted.push_back(
                        raw.subset->face_points[
                            static_cast<std::size_t>(index)]);
                }
                const double error =
                    projectionRms(predicted, observed_points, affine);
                ranked.emplace_back(error, permutation);
            } while (std::next_permutation(
                permutation.begin(),
                permutation.end()));

            std::sort(
                ranked.begin(),
                ranked.end(),
                [](const auto& lhs, const auto& rhs) {
                    return lhs.first < rhs.first;
                });

            const std::size_t limit =
                std::min(kAffinePermutations, ranked.size());
            for (std::size_t index = 0; index < limit; ++index) {
                const auto hypothesis = homographyFromPermutation(
                    raw,
                    observed_points,
                    ranked[index].second,
                    config.homography_rmse_px);
                if (hypothesis.has_value()) {
                    face_hypotheses.push_back(*hypothesis);
                }
            }
        }

        std::sort(
            face_hypotheses.begin(),
            face_hypotheses.end(),
            [](const FaceHypothesis& lhs, const FaceHypothesis& rhs) {
                if (lhs.homography_rms != rhs.homography_rms) {
                    return lhs.homography_rms < rhs.homography_rms;
                }
                return lhs.signature_error < rhs.signature_error;
            });
        if (face_hypotheses.size() > kHypothesesPerFace) {
            face_hypotheses.resize(kHypothesesPerFace);
        }
        if (poseDebugEnabled()) {
            std::cerr << " hypotheses=" << face_hypotheses.size() << '\n';
        }
        hypotheses.insert(
            hypotheses.end(),
            face_hypotheses.begin(),
            face_hypotheses.end());
    }

    return hypotheses;
}

cv::Matx33d rodriguesToMat(const cv::Mat& rotation)
{
    if (rotation.rows != 3 || rotation.cols != 3) {
        throw std::invalid_argument("Rotation matrix must be 3x3");
    }
    cv::Mat rotation64;
    rotation.convertTo(rotation64, CV_64F);
    return cv::Matx33d(
        rotation64.at<double>(0, 0),
        rotation64.at<double>(0, 1),
        rotation64.at<double>(0, 2),
        rotation64.at<double>(1, 0),
        rotation64.at<double>(1, 1),
        rotation64.at<double>(1, 2),
        rotation64.at<double>(2, 0),
        rotation64.at<double>(2, 1),
        rotation64.at<double>(2, 2));
}

cv::Vec4d quaternionFromRotation(const cv::Matx33d& rotation)
{
    const double trace = rotation(0, 0) + rotation(1, 1) + rotation(2, 2);
    cv::Vec4d quaternion;

    if (trace > 0.0) {
        const double scale = std::sqrt(trace + 1.0) * 2.0;
        quaternion[3] = 0.25 * scale;
        quaternion[0] = (rotation(2, 1) - rotation(1, 2)) / scale;
        quaternion[1] = (rotation(0, 2) - rotation(2, 0)) / scale;
        quaternion[2] = (rotation(1, 0) - rotation(0, 1)) / scale;
    } else if (rotation(0, 0) > rotation(1, 1) &&
               rotation(0, 0) > rotation(2, 2)) {
        const double scale =
            std::sqrt(1.0 + rotation(0, 0) - rotation(1, 1) -
                      rotation(2, 2)) * 2.0;
        quaternion[3] = (rotation(2, 1) - rotation(1, 2)) / scale;
        quaternion[0] = 0.25 * scale;
        quaternion[1] = (rotation(0, 1) + rotation(1, 0)) / scale;
        quaternion[2] = (rotation(0, 2) + rotation(2, 0)) / scale;
    } else if (rotation(1, 1) > rotation(2, 2)) {
        const double scale =
            std::sqrt(1.0 + rotation(1, 1) - rotation(0, 0) -
                      rotation(2, 2)) * 2.0;
        quaternion[3] = (rotation(0, 2) - rotation(2, 0)) / scale;
        quaternion[0] = (rotation(0, 1) + rotation(1, 0)) / scale;
        quaternion[1] = 0.25 * scale;
        quaternion[2] = (rotation(1, 2) + rotation(2, 1)) / scale;
    } else {
        const double scale =
            std::sqrt(1.0 + rotation(2, 2) - rotation(0, 0) -
                      rotation(1, 1)) * 2.0;
        quaternion[3] = (rotation(1, 0) - rotation(0, 1)) / scale;
        quaternion[0] = (rotation(0, 2) + rotation(2, 0)) / scale;
        quaternion[1] = (rotation(1, 2) + rotation(2, 1)) / scale;
        quaternion[2] = 0.25 * scale;
    }

    const double norm = cv::norm(quaternion);
    if (norm > std::numeric_limits<double>::epsilon()) {
        quaternion /= norm;
    }
    if (quaternion[3] < 0.0) {
        quaternion *= -1.0;
    }
    return quaternion;
}

double rotationAngleDegrees(
    const cv::Matx33d& lhs,
    const cv::Matx33d& rhs)
{
    const cv::Matx33d relative = lhs * rhs.t();
    const double cosine = std::clamp(
        (relative(0, 0) + relative(1, 1) + relative(2, 2) - 1.0) / 2.0,
        -1.0,
        1.0);
    return std::acos(cosine) * 180.0 / kPi;
}

cv::Vec4d slerp(
    const cv::Vec4d& start,
    const cv::Vec4d& end,
    double alpha)
{
    cv::Vec4d target = end;
    double dot = start.dot(target);
    if (dot < 0.0) {
        target *= -1.0;
        dot = -dot;
    }
    dot = std::clamp(dot, -1.0, 1.0);

    cv::Vec4d result;
    if (dot > 0.9995) {
        result = start + alpha * (target - start);
    } else {
        const double theta = std::acos(dot);
        const double sine = std::sin(theta);
        const double start_weight = std::sin((1.0 - alpha) * theta) / sine;
        const double end_weight = std::sin(alpha * theta) / sine;
        result = start_weight * start + end_weight * target;
    }

    const double norm = cv::norm(result);
    if (norm > std::numeric_limits<double>::epsilon()) {
        result /= norm;
    }
    if (result[3] < 0.0) {
        result *= -1.0;
    }
    return result;
}

bool allPointsInFront(
    const std::vector<cv::Point3d>& object_points,
    const cv::Mat& rvec,
    const cv::Mat& tvec)
{
    cv::Mat rotation;
    cv::Rodrigues(rvec, rotation);
    for (const cv::Point3d& point : object_points) {
        const cv::Vec3d transformed =
            rodriguesToMat(rotation) *
                cv::Vec3d(point.x, point.y, point.z) +
            cv::Vec3d(
                tvec.at<double>(0),
                tvec.at<double>(1),
                tvec.at<double>(2));
        if (transformed[2] <= 0.03) {
            return false;
        }
    }
    return true;
}

void computeErrors(
    const std::vector<cv::Point3d>& object_points,
    const std::vector<cv::Point2f>& image_points,
    const cv::Mat& rvec,
    const cv::Mat& tvec,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    std::vector<double>& errors)
{
    cv::Mat camera_matrix_mat;
    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
    std::vector<cv::Point2d> projected;
    cv::projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix_mat,
        distortion,
        projected);

    errors.clear();
    errors.reserve(projected.size());
    for (std::size_t index = 0; index < projected.size(); ++index) {
        errors.push_back(std::sqrt(
            squaredDistance(
                cv::Point2f(
                    static_cast<float>(projected[index].x),
                    static_cast<float>(projected[index].y)),
                image_points[index])));
    }
}

PoseEstimate makePoseEstimate(
    const std::vector<MarkerMatch>& matches,
    const cv::Mat& rvec,
    const cv::Mat& tvec,
    const std::vector<double>& errors,
    double inlier_threshold,
    int face_count,
    bool locked)
{
    PoseEstimate result;
    result.detected_this_frame = true;
    result.locked = locked;
    result.matches = matches;
    result.matched_count = static_cast<int>(matches.size());
    result.rvec = cv::Vec3d(
        rvec.at<double>(0),
        rvec.at<double>(1),
        rvec.at<double>(2));
    result.tvec = cv::Vec3d(
        tvec.at<double>(0),
        tvec.at<double>(1),
        tvec.at<double>(2));

    cv::Mat rotation;
    cv::Rodrigues(rvec, rotation);
    result.rotation = rodriguesToMat(rotation);
    result.quaternion = quaternionFromRotation(result.rotation);

    double squared_sum = 0.0;
    double maximum = 0.0;
    std::array<int, 3> face_counts{};
    for (std::size_t index = 0; index < errors.size(); ++index) {
        const bool inlier = errors[index] <= inlier_threshold;
        result.matches[index].inlier = inlier;
        if (inlier) {
            ++result.inlier_count;
            result.face_mask |=
                static_cast<std::uint8_t>(
                    1U << static_cast<unsigned>(result.matches[index].face));
            ++face_counts[static_cast<std::size_t>(
                result.matches[index].face)];
        }
        if (inlier) {
            squared_sum += errors[index] * errors[index];
            maximum = std::max(maximum, errors[index]);
        }
    }
    if (result.inlier_count > 0) {
        result.reproj_rmse_px =
            std::sqrt(
                squared_sum /
                static_cast<double>(result.inlier_count));
    }
    result.max_reproj_px = maximum;

    result.valid =
        result.inlier_count > 0 &&
        result.tvec[2] > 0.03 &&
        face_count > 0;
    return result;
}

std::optional<PoseEstimate> solveGeneralPose(
    std::vector<MarkerMatch> matches,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    const PoseConfig& config,
    int minimum_inliers,
    bool require_two_faces)
{
    if (matches.size() < 6) {
        return std::nullopt;
    }

    std::vector<cv::Point3d> object_points;
    std::vector<cv::Point2f> image_points;
    object_points.reserve(matches.size());
    image_points.reserve(matches.size());
    for (const MarkerMatch& match : matches) {
        object_points.push_back(match.object_m);
        image_points.push_back(match.image);
    }

    cv::Mat camera_matrix_mat;
    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
    cv::Mat rvec;
    cv::Mat tvec;
    std::vector<int> ransac_inliers;

    bool solved = false;
    try {
        solved = cv::solvePnPRansac(
            object_points,
            image_points,
            camera_matrix_mat,
            distortion,
            rvec,
            tvec,
            false,
            300,
            config.reproj_error_px,
            0.99,
            ransac_inliers,
            cv::SOLVEPNP_EPNP);
    } catch (const cv::Exception&) {
        return std::nullopt;
    }

    if (!solved || ransac_inliers.size() < 6) {
        return std::nullopt;
    }

    std::vector<cv::Point3d> inlier_object;
    std::vector<cv::Point2f> inlier_image;
    inlier_object.reserve(ransac_inliers.size());
    inlier_image.reserve(ransac_inliers.size());
    for (const int index : ransac_inliers) {
        inlier_object.push_back(
            object_points[static_cast<std::size_t>(index)]);
        inlier_image.push_back(
            image_points[static_cast<std::size_t>(index)]);
    }

    try {
        cv::solvePnPRefineLM(
            inlier_object,
            inlier_image,
            camera_matrix_mat,
            distortion,
            rvec,
            tvec);
    } catch (const cv::Exception&) {
        return std::nullopt;
    }

    if (!allPointsInFront(inlier_object, rvec, tvec)) {
        return std::nullopt;
    }

    std::vector<double> errors;
    computeErrors(
        object_points,
        image_points,
        rvec,
        tvec,
        camera_matrix,
        distortion,
        errors);

    PoseEstimate result = makePoseEstimate(
        std::move(matches),
        rvec,
        tvec,
        errors,
        config.reproj_error_px,
        require_two_faces ? 2 : 1,
        false);

    std::array<int, 3> face_counts{};
    for (const MarkerMatch& match : result.matches) {
        if (match.inlier) {
            ++face_counts[static_cast<std::size_t>(match.face)];
        }
    }
    const int represented_faces = static_cast<int>(std::count_if(
        face_counts.begin(),
        face_counts.end(),
        [](int count) { return count >= 1; }));
    const int strongest_face = *std::max_element(
        face_counts.begin(),
        face_counts.end());
    const double inlier_ratio =
        result.matched_count > 0
            ? static_cast<double>(result.inlier_count) /
                  static_cast<double>(result.matched_count)
            : 0.0;

    result.valid =
        result.inlier_count >= minimum_inliers &&
        inlier_ratio >= config.min_inlier_ratio &&
        result.reproj_rmse_px <= config.reproj_error_px &&
        result.max_reproj_px <= config.max_reproj_error_px &&
        (require_two_faces
             ? represented_faces >= 2 &&
                   strongest_face >= config.init_min_points_per_face
             : represented_faces >= 1);
    return result;
}

std::optional<PoseEstimate> solvePlanarPose(
    std::vector<MarkerMatch> matches,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    const PoseConfig& config,
    const cv::Matx33d* previous_rotation,
    const cv::Vec3d* previous_translation)
{
    if (matches.size() < 4) {
        return std::nullopt;
    }

    const TargetFace face = matches.front().face;
    if (std::any_of(
            matches.begin(),
            matches.end(),
            [face](const MarkerMatch& match) {
                return match.face != face;
            })) {
        return std::nullopt;
    }

    std::vector<cv::Point3d> object_points;
    std::vector<cv::Point2f> image_points;
    object_points.reserve(matches.size());
    image_points.reserve(matches.size());
    for (const MarkerMatch& match : matches) {
        object_points.push_back(match.object_m);
        image_points.push_back(match.image);
    }

    cv::Mat camera_matrix_mat;
    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
    std::vector<cv::Mat> rvecs;
    std::vector<cv::Mat> tvecs;
    try {
        const int solution_count = cv::solvePnPGeneric(
            object_points,
            image_points,
            camera_matrix_mat,
            distortion,
            rvecs,
            tvecs,
            false,
            cv::SOLVEPNP_IPPE);
        if (solution_count <= 0) {
            return std::nullopt;
        }
    } catch (const cv::Exception&) {
        return std::nullopt;
    }

    int best_index = -1;
    double best_cost = std::numeric_limits<double>::infinity();
    for (int index = 0; index < static_cast<int>(rvecs.size()); ++index) {
        if (!allPointsInFront(
                object_points,
                rvecs[static_cast<std::size_t>(index)],
                tvecs[static_cast<std::size_t>(index)])) {
            continue;
        }
        cv::Mat rotation_mat;
        cv::Rodrigues(rvecs[static_cast<std::size_t>(index)], rotation_mat);
        const cv::Matx33d rotation = rodriguesToMat(rotation_mat);
        const cv::Vec3d translation(
            tvecs[static_cast<std::size_t>(index)].at<double>(0),
            tvecs[static_cast<std::size_t>(index)].at<double>(1),
            tvecs[static_cast<std::size_t>(index)].at<double>(2));

        double cost = 0.0;
        if (previous_rotation != nullptr && previous_translation != nullptr) {
            cost = rotationAngleDegrees(rotation, *previous_rotation) +
                   100.0 * cv::norm(translation - *previous_translation);
        } else {
            cost = translation[2];
        }
        if (cost < best_cost) {
            best_cost = cost;
            best_index = index;
        }
    }
    if (best_index < 0) {
        return std::nullopt;
    }

    cv::Mat rvec = rvecs[static_cast<std::size_t>(best_index)].clone();
    cv::Mat tvec = tvecs[static_cast<std::size_t>(best_index)].clone();
    try {
        cv::solvePnPRefineLM(
            object_points,
            image_points,
            camera_matrix_mat,
            distortion,
            rvec,
            tvec);
    } catch (const cv::Exception&) {
        return std::nullopt;
    }

    std::vector<double> errors;
    computeErrors(
        object_points,
        image_points,
        rvec,
        tvec,
        camera_matrix,
        distortion,
        errors);
    PoseEstimate result = makePoseEstimate(
        std::move(matches),
        rvec,
        tvec,
        errors,
        config.reproj_error_px,
        1,
        true);
    const double inlier_ratio =
        result.matched_count > 0
            ? static_cast<double>(result.inlier_count) /
                  static_cast<double>(result.matched_count)
            : 0.0;
    result.valid =
        result.inlier_count >= config.track_min_inliers &&
        inlier_ratio >= config.min_inlier_ratio &&
        result.reproj_rmse_px <= config.reproj_error_px &&
        result.max_reproj_px <= config.max_reproj_error_px;
    return result;
}

class MarkerMotionFilter {
public:
    MarkerMotionFilter()
        : filter_(4, 2, 0, CV_64F)
    {
        filter_.transitionMatrix = cv::Mat::eye(4, 4, CV_64F);
        filter_.transitionMatrix.at<double>(0, 2) = 1.0;
        filter_.transitionMatrix.at<double>(1, 3) = 1.0;

        filter_.measurementMatrix = cv::Mat::zeros(2, 4, CV_64F);
        filter_.measurementMatrix.at<double>(0, 0) = 1.0;
        filter_.measurementMatrix.at<double>(1, 1) = 1.0;

        cv::setIdentity(filter_.processNoiseCov, cv::Scalar::all(0.02));
        filter_.processNoiseCov.at<double>(2, 2) = 0.5;
        filter_.processNoiseCov.at<double>(3, 3) = 0.5;
        cv::setIdentity(filter_.measurementNoiseCov, cv::Scalar::all(4.0));
        cv::setIdentity(filter_.errorCovPre, cv::Scalar::all(25.0));
        cv::setIdentity(filter_.errorCovPost, cv::Scalar::all(25.0));
    }

    void initialize(const cv::Point2f& measurement)
    {
        filter_.statePost = cv::Mat::zeros(4, 1, CV_64F);
        filter_.statePost.at<double>(0) = measurement.x;
        filter_.statePost.at<double>(1) = measurement.y;
        filter_.statePre = filter_.statePost.clone();
        cv::setIdentity(filter_.errorCovPost, cv::Scalar::all(25.0));
        initialized_ = true;
    }

    cv::Point2f predict()
    {
        const cv::Mat state = filter_.predict();
        return cv::Point2f(
            static_cast<float>(state.at<double>(0)),
            static_cast<float>(state.at<double>(1)));
    }

    void correct(const cv::Point2f& measurement)
    {
        cv::Mat value(2, 1, CV_64F);
        value.at<double>(0) = measurement.x;
        value.at<double>(1) = measurement.y;
        filter_.correct(value);
    }

    bool initialized() const
    {
        return initialized_;
    }

    cv::Matx22d positionCovariance() const
    {
        return cv::Matx22d(
            filter_.errorCovPre.at<double>(0, 0),
            filter_.errorCovPre.at<double>(0, 1),
            filter_.errorCovPre.at<double>(1, 0),
            filter_.errorCovPre.at<double>(1, 1));
    }

    cv::Point2f velocity() const
    {
        return cv::Point2f(
            static_cast<float>(filter_.statePre.at<double>(2)),
            static_cast<float>(filter_.statePre.at<double>(3)));
    }

private:
    cv::KalmanFilter filter_;
    bool initialized_ = false;
};

bool samePose(
    const PoseEstimate& lhs,
    const PoseEstimate& rhs)
{
    return rotationAngleDegrees(lhs.rotation, rhs.rotation) < 15.0 &&
           cv::norm(lhs.tvec - rhs.tvec) < 0.05;
}

double mahalanobisSquared(
    const cv::Point2f& point,
    const cv::Point2f& mean,
    const cv::Matx22d& covariance)
{
    cv::Matx22d inverse;
    if (std::abs(cv::determinant(covariance)) < 1e-9 ||
        !cv::invert(covariance, inverse)) {
        return std::numeric_limits<double>::infinity();
    }
    const cv::Vec2d delta(
        point.x - mean.x,
        point.y - mean.y);
    return delta.dot(inverse * delta);
}

} // namespace

struct PoseEstimator::Impl {
    struct TrackState {
        bool active = false;
        MarkerMotionFilter filter;
    };

    explicit Impl(const PoseConfig& config)
        : config(config)
    {
    }

    PoseConfig config;
    bool locked = false;
    int misses = 0;
    int confirm_hits = 0;
    int init_cooldown_frames = 0;
    std::optional<PoseEstimate> pending;
    PoseEstimate last_output;
    bool has_raw_pose = false;
    cv::Vec3d raw_rvec{0.0, 0.0, 0.0};
    cv::Vec3d raw_tvec{0.0, 0.0, 0.0};
    cv::Matx33d raw_rotation = cv::Matx33d::eye();
    cv::Vec3d raw_translation_velocity{0.0, 0.0, 0.0};
    cv::Matx33d raw_rotation_velocity = cv::Matx33d::eye();
    bool has_motion_model = false;
    std::array<TrackState, 18> tracks;

    void resetState()
    {
        locked = false;
        misses = 0;
        confirm_hits = 0;
        init_cooldown_frames = 0;
        pending.reset();
        last_output = {};
        has_raw_pose = false;
        raw_translation_velocity = cv::Vec3d(0.0, 0.0, 0.0);
        raw_rotation_velocity = cv::Matx33d::eye();
        has_motion_model = false;
        for (TrackState& track : tracks) {
            track = TrackState{};
        }
    }

    std::vector<cv::Point2f> projectModel(
        const cv::Matx33d& camera_matrix,
        const cv::Mat& distortion) const
    {
        std::vector<cv::Point3d> object_points;
        object_points.reserve(targetModel().size());
        for (const TargetModelPoint& point : targetModel()) {
            object_points.push_back(point.object_m);
        }

        cv::Mat camera_matrix_mat;
        cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
        cv::Matx33d predicted_rotation = raw_rotation;
        cv::Vec3d predicted_translation = raw_tvec;
        if (has_motion_model) {
            predicted_rotation =
                raw_rotation_velocity * raw_rotation;
            predicted_translation =
                raw_tvec + 0.80 * raw_translation_velocity;
        }

        cv::Mat rvec;
        cv::Rodrigues(cv::Mat(predicted_rotation), rvec);
        if (rvec.rows != 3 || rvec.cols != 1) {
            rvec = rvec.reshape(1, 3);
        }
        cv::Mat tvec(3, 1, CV_64F);
        tvec.at<double>(0) = predicted_translation[0];
        tvec.at<double>(1) = predicted_translation[1];
        tvec.at<double>(2) = predicted_translation[2];

        std::vector<cv::Point2d> projected_double;
        cv::projectPoints(
            object_points,
            rvec,
            tvec,
            camera_matrix_mat,
            distortion,
            projected_double);
        std::vector<cv::Point2f> projected;
        projected.reserve(projected_double.size());
        for (const cv::Point2d& point : projected_double) {
            projected.emplace_back(
                static_cast<float>(point.x),
                static_cast<float>(point.y));
        }
        return projected;
    }

    void seedTracks(const PoseEstimate& pose)
    {
        for (TrackState& track : tracks) {
            track = {};
        }
        for (const MarkerMatch& match : pose.matches) {
            if (!match.inlier) {
                continue;
            }
            const int index =
                static_cast<int>(match.face) * 6 + match.point_id - 1;
            tracks[static_cast<std::size_t>(index)].active = true;
            tracks[static_cast<std::size_t>(index)].filter.initialize(
                match.image);
        }
    }

    void updateRawPose(const PoseEstimate& pose)
    {
        if (has_raw_pose) {
            raw_translation_velocity = pose.tvec - raw_tvec;
            raw_rotation_velocity = pose.rotation * raw_rotation.t();
            has_motion_model = true;
        }
        raw_rvec = pose.rvec;
        raw_tvec = pose.tvec;
        raw_rotation = pose.rotation;
        has_raw_pose = true;
    }

    PoseEstimate applySmoothing(const PoseEstimate& current)
    {
        PoseEstimate output = current;
        output.locked = locked;
        if (!last_output.valid) {
            last_output = current;
            return output;
        }

        const double angle = rotationAngleDegrees(
            current.rotation,
            last_output.rotation);
        const double translation_jump =
            cv::norm(current.tvec - last_output.tvec);
        output.tvec =
            config.smoothing_alpha * current.tvec +
            (1.0 - config.smoothing_alpha) * last_output.tvec;
        output.quaternion = slerp(
            last_output.quaternion,
            current.quaternion,
            config.smoothing_alpha);

        const cv::Matx33d smoothed_rotation(
            1.0 - 2.0 * (output.quaternion[1] * output.quaternion[1] +
                        output.quaternion[2] * output.quaternion[2]),
            2.0 * (output.quaternion[0] * output.quaternion[1] -
                   output.quaternion[2] * output.quaternion[3]),
            2.0 * (output.quaternion[0] * output.quaternion[2] +
                   output.quaternion[1] * output.quaternion[3]),
            2.0 * (output.quaternion[0] * output.quaternion[1] +
                   output.quaternion[2] * output.quaternion[3]),
            1.0 - 2.0 * (output.quaternion[0] * output.quaternion[0] +
                        output.quaternion[2] * output.quaternion[2]),
            2.0 * (output.quaternion[1] * output.quaternion[2] -
                   output.quaternion[0] * output.quaternion[3]),
            2.0 * (output.quaternion[0] * output.quaternion[2] -
                   output.quaternion[1] * output.quaternion[3]),
            2.0 * (output.quaternion[1] * output.quaternion[2] +
                   output.quaternion[0] * output.quaternion[3]),
            1.0 - 2.0 * (output.quaternion[0] * output.quaternion[0] +
                        output.quaternion[1] * output.quaternion[1]));
        cv::Mat rvec;
        cv::Rodrigues(
            cv::Mat(smoothed_rotation),
            rvec);
        output.rotation = smoothed_rotation;
        output.rvec = cv::Vec3d(
            rvec.at<double>(0),
            rvec.at<double>(1),
            rvec.at<double>(2));

        if (angle > 45.0 || translation_jump > 0.10) {
            output = current;
        }
        last_output = output;
        return output;
    }

    std::optional<PoseEstimate> initializeFromCluster(
        const MarkerCluster& cluster,
        const cv::Matx33d& camera_matrix,
        const cv::Mat& distortion)
    {
        for (const int count : {6, 5, 4}) {
            std::vector<FaceHypothesis> hypotheses =
                generateFaceHypotheses(cluster, count, config);
            if (hypotheses.empty()) {
                continue;
            }

            std::array<std::vector<const FaceHypothesis*>, 3> by_face;
            for (const FaceHypothesis& hypothesis : hypotheses) {
                by_face[static_cast<std::size_t>(hypothesis.face)]
                    .push_back(&hypothesis);
            }

            std::optional<PoseEstimate> best_pose;
            double best_score =
                std::numeric_limits<double>::infinity();

            auto try_seed_hypothesis =
                [&](const FaceHypothesis& seed) {
                    std::vector<MarkerMatch> seed_matches;
                    seed_matches.reserve(seed.observed_indices.size());
                    for (std::size_t index = 0;
                         index < seed.observed_indices.size();
                         ++index) {
                        const TargetModelPoint& model_point =
                            targetModel()[static_cast<std::size_t>(
                                seed.model_indices[index])];
                        MarkerMatch match;
                        match.face = model_point.face;
                        match.point_id = model_point.point_id;
                        match.object_m = model_point.object_m;
                        match.image =
                            cluster.blobs[static_cast<std::size_t>(
                                seed.observed_indices[index])]
                                .center;
                        match.blob_index = seed.observed_indices[index];
                        seed_matches.push_back(match);
                    }

                    std::vector<cv::Point3d> seed_object_points;
                    std::vector<cv::Point2f> seed_image_points;
                    seed_object_points.reserve(seed_matches.size());
                    seed_image_points.reserve(seed_matches.size());
                    for (const MarkerMatch& match : seed_matches) {
                        seed_object_points.push_back(match.object_m);
                        seed_image_points.push_back(match.image);
                    }
                    cv::Mat camera_matrix_mat;
                    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
                    std::vector<cv::Mat> ip_rvecs;
                    std::vector<cv::Mat> ip_tvecs;
                    try {
                        cv::solvePnPGeneric(
                            seed_object_points,
                            seed_image_points,
                            camera_matrix_mat,
                            distortion,
                            ip_rvecs,
                            ip_tvecs,
                            false,
                            cv::SOLVEPNP_IPPE);
                    } catch (const cv::Exception&) {
                        return;
                    }

                    std::vector<PoseEstimate> seed_poses;
                    for (std::size_t solution_index = 0;
                         solution_index < ip_rvecs.size();
                         ++solution_index) {
                        if (!allPointsInFront(
                                seed_object_points,
                                ip_rvecs[solution_index],
                                ip_tvecs[solution_index])) {
                            continue;
                        }
                        cv::Mat solution_rvec =
                            ip_rvecs[solution_index].clone();
                        cv::Mat solution_tvec =
                            ip_tvecs[solution_index].clone();
                        try {
                            cv::solvePnPRefineLM(
                                seed_object_points,
                                seed_image_points,
                                camera_matrix_mat,
                                distortion,
                                solution_rvec,
                                solution_tvec);
                        } catch (const cv::Exception&) {
                            continue;
                        }
                        std::vector<double> errors;
                        computeErrors(
                            seed_object_points,
                            seed_image_points,
                            solution_rvec,
                            solution_tvec,
                            camera_matrix,
                            distortion,
                            errors);
                        PoseEstimate candidate = makePoseEstimate(
                            seed_matches,
                            solution_rvec,
                            solution_tvec,
                            errors,
                            config.reproj_error_px,
                            1,
                            false);
                        if (candidate.inlier_count >=
                            config.track_min_inliers) {
                            seed_poses.push_back(std::move(candidate));
                        }
                    }
                    if (seed_poses.empty()) {
                        return;
                    }

                    for (const PoseEstimate& seed_pose : seed_poses) {
                    std::vector<cv::Point3d> object_points;
                    object_points.reserve(targetModel().size());
                    for (const TargetModelPoint& point : targetModel()) {
                        object_points.push_back(point.object_m);
                    }
                    cv::Mat rvec(3, 1, CV_64F);
                    cv::Mat tvec(3, 1, CV_64F);
                    for (int index = 0; index < 3; ++index) {
                        rvec.at<double>(index) = seed_pose.rvec[index];
                        tvec.at<double>(index) = seed_pose.tvec[index];
                    }
                    std::vector<cv::Point2d> projected_double;
                    cv::projectPoints(
                        object_points,
                        rvec,
                        tvec,
                        camera_matrix_mat,
                        distortion,
                        projected_double);

                    struct SeedAssociation {
                        double distance = 0.0;
                        int model_index = -1;
                        int blob_index = -1;
                    };
                    std::vector<SeedAssociation> associations;
                    const double gate = std::max(
                        12.0,
                        1.5 * config.tracking_gate_px);
                    for (int model_index = 0;
                         model_index <
                             static_cast<int>(projected_double.size());
                         ++model_index) {
                        const cv::Point2f predicted(
                            static_cast<float>(
                                projected_double[
                                    static_cast<std::size_t>(
                                        model_index)]
                                    .x),
                            static_cast<float>(
                                projected_double[
                                    static_cast<std::size_t>(
                                        model_index)]
                                    .y));
                        for (int blob_index = 0;
                             blob_index <
                                 static_cast<int>(cluster.blobs.size());
                             ++blob_index) {
                            const double distance = std::sqrt(
                                squaredDistance(
                                    predicted,
                                    cluster.blobs[
                                        static_cast<std::size_t>(
                                            blob_index)]
                                        .center));
                            if (distance <= gate) {
                                associations.push_back(
                                    SeedAssociation{
                                        distance,
                                        model_index,
                                        blob_index});
                            }
                        }
                    }
                    std::sort(
                        associations.begin(),
                        associations.end(),
                        [](const SeedAssociation& lhs,
                           const SeedAssociation& rhs) {
                            return lhs.distance < rhs.distance;
                        });

                    std::array<bool, 18> model_used{};
                    std::vector<bool> blob_used(
                        cluster.blobs.size(),
                        false);
                    std::vector<MarkerMatch> combined;
                    for (const SeedAssociation& association : associations) {
                        if (model_used[static_cast<std::size_t>(
                                association.model_index)] ||
                            blob_used[static_cast<std::size_t>(
                                association.blob_index)]) {
                            continue;
                        }
                        model_used[static_cast<std::size_t>(
                            association.model_index)] = true;
                        blob_used[static_cast<std::size_t>(
                            association.blob_index)] = true;
                        const TargetModelPoint& point =
                            targetModel()[static_cast<std::size_t>(
                                association.model_index)];
                        MarkerMatch match;
                        match.face = point.face;
                        match.point_id = point.point_id;
                        match.object_m = point.object_m;
                        match.image =
                            cluster.blobs[static_cast<std::size_t>(
                                association.blob_index)]
                                .center;
                        match.blob_index = association.blob_index;
                        combined.push_back(match);
                    }

                    std::array<int, 3> association_counts{};
                    for (const MarkerMatch& match : combined) {
                        ++association_counts[
                            static_cast<std::size_t>(match.face)];
                    }
                    if (poseDebugEnabled()) {
                        std::cerr
                            << "pose-debug: seed face="
                            << static_cast<int>(seed.face)
                            << " solution t=" << seed_pose.tvec
                            << " q=" << seed_pose.quaternion
                            << " associations=" << combined.size()
                            << " A=" << association_counts[0]
                            << " B=" << association_counts[1]
                            << " C=" << association_counts[2]
                            << '\n';
                    }

                    const std::optional<PoseEstimate> pose =
                        solveGeneralPose(
                            std::move(combined),
                            camera_matrix,
                            distortion,
                            config,
                            config.init_min_inliers,
                            true);
                    if (!pose.has_value() || !pose->valid) {
                        if (poseDebugEnabled()) {
                            std::array<int, 3> inlier_counts{};
                            if (pose.has_value()) {
                                for (const MarkerMatch& match : pose->matches) {
                                    if (match.inlier) {
                                        ++inlier_counts[
                                            static_cast<std::size_t>(
                                                match.face)];
                                    }
                                }
                            }
                            std::cerr
                                << "pose-debug: seed face="
                                << static_cast<int>(seed.face)
                                << " global invalid"
                                << " matched="
                                << (pose.has_value()
                                        ? pose->matched_count
                                        : 0)
                                << " inliers="
                                << (pose.has_value()
                                        ? pose->inlier_count
                                        : 0)
                                << " rmse="
                                << (pose.has_value()
                                        ? pose->reproj_rmse_px
                                        : 0.0)
                                << " faces="
                                << (pose.has_value()
                                        ? std::to_string(
                                              static_cast<int>(
                                                  pose->face_mask))
                                        : "-")
                                << " inlier_faces="
                                << inlier_counts[0] << ","
                                << inlier_counts[1] << ","
                                << inlier_counts[2]
                                << '\n';
                        }
                        continue;
                    }
                    const double score =
                        pose->reproj_rmse_px -
                        0.05 * static_cast<double>(pose->inlier_count);
                    if (!best_pose.has_value() || score < best_score) {
                        best_pose = *pose;
                        best_score = score;
                    }
                    }
                };

            for (const FaceHypothesis& hypothesis : hypotheses) {
                try_seed_hypothesis(hypothesis);
            }
            if (best_pose.has_value()) {
                return best_pose;
            }

            auto try_combination =
                [&](const std::vector<const FaceHypothesis*>& combination) {
                    std::vector<int> used;
                    std::vector<MarkerMatch> matches;
                    for (const FaceHypothesis* hypothesis : combination) {
                        for (std::size_t index = 0;
                             index < hypothesis->observed_indices.size();
                             ++index) {
                            const int observed_index =
                                hypothesis->observed_indices[index];
                            if (std::find(
                                    used.begin(),
                                    used.end(),
                                    observed_index) != used.end()) {
                                return;
                            }
                            used.push_back(observed_index);

                            const TargetModelPoint& model_point =
                                targetModel()[static_cast<std::size_t>(
                                    hypothesis->model_indices[index])];
                            MarkerMatch match;
                            match.face = model_point.face;
                            match.point_id = model_point.point_id;
                            match.object_m = model_point.object_m;
                            match.image =
                                cluster.blobs[
                                    static_cast<std::size_t>(
                                        observed_index)]
                                    .center;
                            match.blob_index = observed_index;
                            matches.push_back(match);
                        }
                    }

                    const std::optional<PoseEstimate> pose =
                        solveGeneralPose(
                            std::move(matches),
                            camera_matrix,
                            distortion,
                            config,
                            config.init_min_inliers,
                            true);
                    if (!pose.has_value() || !pose->valid) {
                        if (poseDebugEnabled()) {
                            std::cerr
                                << "pose-debug: combination faces="
                                << combination.size()
                                << " invalid"
                                << " matched="
                                << (pose.has_value()
                                        ? pose->matched_count
                                        : 0)
                                << " inliers="
                                << (pose.has_value()
                                        ? pose->inlier_count
                                        : 0)
                                << '\n';
                        }
                        return;
                    }
                    if (poseDebugEnabled()) {
                        std::cerr
                            << "pose-debug: VALID faces="
                            << combination.size()
                            << " matched=" << pose->matched_count
                            << " inliers=" << pose->inlier_count
                            << " rmse=" << pose->reproj_rmse_px
                            << '\n';
                    }
                    const double score =
                        pose->reproj_rmse_px -
                        0.05 * static_cast<double>(pose->inlier_count);
                    if (!best_pose.has_value() || score < best_score) {
                        best_pose = *pose;
                        best_score = score;
                    }
                };

            for (int first = 0; first < 3; ++first) {
                for (int second = first + 1; second < 3; ++second) {
                    for (const FaceHypothesis* lhs :
                         by_face[static_cast<std::size_t>(first)]) {
                        for (const FaceHypothesis* rhs :
                             by_face[static_cast<std::size_t>(second)]) {
                            try_combination({lhs, rhs});
                        }
                    }
                }
            }

            const std::size_t triple_limit = 4;
            for (std::size_t a = 0;
                 a < std::min(triple_limit, by_face[0].size());
                 ++a) {
                for (std::size_t b = 0;
                     b < std::min(triple_limit, by_face[1].size());
                     ++b) {
                    for (std::size_t c = 0;
                         c < std::min(triple_limit, by_face[2].size());
                         ++c) {
                        try_combination(
                            {by_face[0][a],
                             by_face[1][b],
                             by_face[2][c]});
                    }
                }
            }

            if (best_pose.has_value()) {
                return best_pose;
            }
        }
        return std::nullopt;
    }

    std::optional<PoseEstimate> trackCluster(
        const MarkerCluster& cluster,
        const cv::Matx33d& camera_matrix,
        const cv::Mat& distortion)
    {
        if (!has_raw_pose || cluster.blobs.empty()) {
            return std::nullopt;
        }

        const std::vector<cv::Point2f> projected =
            projectModel(camera_matrix, distortion);
        cv::Matx33d prior_rotation = raw_rotation;
        cv::Vec3d prior_translation = raw_tvec;
        if (has_motion_model) {
            prior_rotation =
                raw_rotation_velocity * raw_rotation;
            prior_translation =
                raw_tvec + 0.80 * raw_translation_velocity;
        }
        struct PotentialMatch {
            double cost = 0.0;
            int model_index = -1;
            int blob_index = -1;
        };
        std::vector<PotentialMatch> potential;
        std::array<cv::Point2f, 18> predictions{};

        for (int model_index = 0;
             model_index < static_cast<int>(targetModel().size());
             ++model_index) {
            TrackState& track =
                tracks[static_cast<std::size_t>(model_index)];
            const cv::Point2f projected_point =
                projected[static_cast<std::size_t>(model_index)];
            cv::Point2f prediction = projected_point;
            bool filter_available = false;
            if (track.active && track.filter.initialized()) {
                const cv::Point2f filter_prediction =
                    track.filter.predict();
                prediction =
                    0.60F * filter_prediction + 0.40F * projected_point;
                filter_available = true;
            }
            predictions[static_cast<std::size_t>(model_index)] =
                prediction;

            double gate = config.tracking_gate_px;
            if (filter_available) {
                const double speed =
                    cv::norm(track.filter.velocity());
                gate = std::clamp(
                    config.tracking_gate_px + 0.75 * speed,
                    config.tracking_gate_px,
                    3.0 * config.tracking_gate_px);
            }
            for (int blob_index = 0;
                 blob_index < static_cast<int>(cluster.blobs.size());
                 ++blob_index) {
                const cv::Point2f blob =
                    cluster.blobs[static_cast<std::size_t>(blob_index)].center;
                const double distance = std::sqrt(
                    squaredDistance(blob, prediction));
                if (distance > gate) {
                    continue;
                }
                double covariance_score = 0.0;
                if (filter_available) {
                    covariance_score = mahalanobisSquared(
                        blob,
                        prediction,
                        track.filter.positionCovariance());
                    if (covariance_score > 36.0) {
                        continue;
                    }
                }
                potential.push_back(PotentialMatch{
                    distance + 0.05 * covariance_score,
                    model_index,
                    blob_index});
            }
        }

        std::sort(
            potential.begin(),
            potential.end(),
            [](const PotentialMatch& lhs, const PotentialMatch& rhs) {
                return lhs.cost < rhs.cost;
            });

        std::array<bool, 18> model_used{};
        std::vector<bool> blob_used(cluster.blobs.size(), false);
        std::vector<MarkerMatch> matches;
        for (const PotentialMatch& candidate : potential) {
            if (model_used[static_cast<std::size_t>(candidate.model_index)] ||
                blob_used[static_cast<std::size_t>(candidate.blob_index)]) {
                continue;
            }
            model_used[static_cast<std::size_t>(candidate.model_index)] = true;
            blob_used[static_cast<std::size_t>(candidate.blob_index)] = true;

            const TargetModelPoint& point =
                targetModel()[static_cast<std::size_t>(
                    candidate.model_index)];
            MarkerMatch match;
            match.face = point.face;
            match.point_id = point.point_id;
            match.object_m = point.object_m;
            match.image =
                cluster.blobs[static_cast<std::size_t>(
                    candidate.blob_index)].center;
            match.blob_index = candidate.blob_index;
            matches.push_back(match);
        }

        if (matches.size() < 4) {
            return std::nullopt;
        }

        std::array<int, 3> face_counts{};
        for (const MarkerMatch& match : matches) {
            ++face_counts[static_cast<std::size_t>(match.face)];
        }
        const int usable_faces = static_cast<int>(std::count_if(
            face_counts.begin(),
            face_counts.end(),
            [](int count) { return count >= 4; }));

        std::optional<PoseEstimate> pose;
        if (usable_faces >= 2 && matches.size() >= 6) {
            pose = solveGeneralPose(
                std::move(matches),
                camera_matrix,
                distortion,
                config,
                config.track_min_inliers,
                false);
        } else {
            if (face_counts[0] >= face_counts[1] &&
                face_counts[0] >= face_counts[2]) {
                matches.erase(
                    std::remove_if(
                        matches.begin(),
                        matches.end(),
                        [](const MarkerMatch& match) {
                            return match.face != TargetFace::A;
                        }),
                    matches.end());
            } else if (face_counts[1] >= face_counts[2]) {
                matches.erase(
                    std::remove_if(
                        matches.begin(),
                        matches.end(),
                        [](const MarkerMatch& match) {
                            return match.face != TargetFace::B;
                        }),
                    matches.end());
            } else {
                matches.erase(
                    std::remove_if(
                        matches.begin(),
                        matches.end(),
                        [](const MarkerMatch& match) {
                            return match.face != TargetFace::C;
                        }),
                    matches.end());
            }
            pose = solvePlanarPose(
                std::move(matches),
                camera_matrix,
                distortion,
                config,
                &prior_rotation,
                &prior_translation);
        }

        if (!pose.has_value() || !pose->valid) {
            return std::nullopt;
        }

        for (int model_index = 0;
             model_index < static_cast<int>(targetModel().size());
             ++model_index) {
            tracks[static_cast<std::size_t>(model_index)].active = false;
        }
        for (const MarkerMatch& match : pose->matches) {
            if (!match.inlier) {
                continue;
            }
            const int index =
                static_cast<int>(match.face) * 6 + match.point_id - 1;
            TrackState& track = tracks[static_cast<std::size_t>(index)];
            if (!track.filter.initialized()) {
                track.filter.initialize(match.image);
            } else {
                track.filter.correct(match.image);
            }
            track.active = true;
        }
        return pose;
    }

    void registerSuccess(const std::optional<PoseEstimate>& pose)
    {
        misses = 0;
        if (!pose.has_value()) {
            return;
        }
        updateRawPose(*pose);
        seedTracks(*pose);
        locked = true;
        confirm_hits = config.confirm_frames;
        pending.reset();
    }

    void registerMiss()
    {
        ++misses;
        pending.reset();
        confirm_hits = 0;
        if (misses >= config.lost_frames) {
            resetState();
        }
    }
};

const std::vector<TargetModelPoint>& targetModel()
{
    static const std::vector<TargetModelPoint> points = buildModel();
    return points;
}

const char* faceName(TargetFace face)
{
    switch (face) {
    case TargetFace::A:
        return "A";
    case TargetFace::B:
        return "B";
    case TargetFace::C:
        return "C";
    }
    return "?";
}

PoseEstimator::PoseEstimator(const PoseConfig& config)
    : config_(config), impl_(std::make_unique<Impl>(config))
{
}

PoseEstimator::~PoseEstimator() = default;

void PoseEstimator::reset()
{
    impl_->resetState();
}

PoseEstimate PoseEstimator::update(
    const std::vector<MarkerCluster>& clusters,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    double timestamp_ms)
{
    (void)timestamp_ms;
    std::optional<PoseEstimate> candidate_for_output;
    if (clusters.empty()) {
        impl_->registerMiss();
        PoseEstimate result = impl_->last_output;
        result.valid = false;
        result.detected_this_frame = false;
        result.locked = impl_->locked;
        return result;
    }

    if (impl_->has_raw_pose) {
        std::optional<PoseEstimate> best_tracked;
        double best_score =
            std::numeric_limits<double>::infinity();
        for (const MarkerCluster& cluster : clusters) {
            const std::optional<PoseEstimate> tracked =
                impl_->trackCluster(cluster, camera_matrix, distortion);
            if (!tracked.has_value()) {
                continue;
            }
            const double score =
                tracked->reproj_rmse_px -
                0.05 * static_cast<double>(tracked->inlier_count);
            if (!best_tracked.has_value() || score < best_score) {
                best_tracked = tracked;
                best_score = score;
            }
        }

        if (best_tracked.has_value()) {
            if (!impl_->locked) {
                if (impl_->pending.has_value() &&
                    samePose(*impl_->pending, *best_tracked)) {
                    ++impl_->confirm_hits;
                } else {
                    impl_->pending = *best_tracked;
                    impl_->confirm_hits = 1;
                }
                impl_->updateRawPose(*best_tracked);
                impl_->seedTracks(*best_tracked);
                if (impl_->confirm_hits <
                    impl_->config.confirm_frames) {
                    PoseEstimate result = *best_tracked;
                    result.valid = false;
                    result.locked = false;
                    impl_->misses = 0;
                    return result;
                }
            }
            impl_->registerSuccess(best_tracked);
            return impl_->applySmoothing(*best_tracked);
        }

        impl_->registerMiss();
        PoseEstimate result = impl_->last_output;
        result.valid = false;
        result.detected_this_frame = true;
        result.locked = impl_->locked;
        return result;
    }

    if (impl_->init_cooldown_frames > 0) {
        --impl_->init_cooldown_frames;
        PoseEstimate result = impl_->last_output;
        result.valid = false;
        result.detected_this_frame = true;
        result.locked = false;
        return result;
    }

    bool attempted_initialization = false;
    for (std::size_t index = 0;
         index < std::min<std::size_t>(1, clusters.size());
         ++index) {
        if (clusters[index].blobs.size() < 8) {
            continue;
        }
        attempted_initialization = true;
        const std::optional<PoseEstimate> initialized =
            impl_->initializeFromCluster(
                clusters[index],
                camera_matrix,
                distortion);
        if (!initialized.has_value() || !initialized->valid) {
            continue;
        }

        impl_->pending = *initialized;
        impl_->init_cooldown_frames = 0;
        const int visible_faces = static_cast<int>(
            ((initialized->face_mask & 1U) != 0U) +
            ((initialized->face_mask & 2U) != 0U) +
            ((initialized->face_mask & 4U) != 0U));
        const bool strong_initialization =
            initialized->inlier_count >= 12 &&
            visible_faces >= 2;
        impl_->confirm_hits = strong_initialization
            ? impl_->config.confirm_frames
            : 1;
        impl_->updateRawPose(*initialized);
        impl_->seedTracks(*initialized);
        impl_->misses = 0;

        if (impl_->confirm_hits >= impl_->config.confirm_frames) {
            impl_->registerSuccess(initialized);
            return impl_->applySmoothing(*initialized);
        }
        candidate_for_output = *initialized;
        candidate_for_output->valid = false;
        candidate_for_output->locked = false;
        break;
    }

    if (!candidate_for_output.has_value() && attempted_initialization) {
        impl_->init_cooldown_frames = 4;
    }

    if (candidate_for_output.has_value()) {
        impl_->misses = 0;
        return *candidate_for_output;
    }

    impl_->registerMiss();
    PoseEstimate result = impl_->last_output;
    result.valid = false;
    result.detected_this_frame = true;
    result.locked = impl_->locked;
    return result;
}

} // namespace detect_2d
