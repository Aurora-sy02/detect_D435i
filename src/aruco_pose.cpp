#include "detect_2d/aruco_pose.hpp"

#include <opencv2/aruco.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace detect_2d {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kApothemM = 0.0215;
constexpr double kReprojErrorPx = 2.0;
constexpr double kMaxReprojErrorPx = 4.0;
constexpr double kSmoothingAlpha = 0.35;
constexpr double kMinInlierRatio = 0.75;
constexpr int kConfirmFrames = 2;
constexpr int kLostFrames = 5;

struct TagFaceModel {
    TargetFace face;
    int id;
    cv::Point3d center_m;
    cv::Point3d right;
    cv::Point3d down;
    cv::Point3d normal;
};

const std::array<TagFaceModel, 2>& tagFaces()
{
    constexpr double angle_c = -60.0 * kPi / 180.0;
    constexpr double sy = -0.86602540378443864676;
    constexpr double cz = -0.5;
    static const std::array<TagFaceModel, 2> models{{
        {
            TargetFace::A,
            kArucoIdA,
            cv::Point3d(0.0, 0.0, -kApothemM),
            cv::Point3d(1.0, 0.0, 0.0),
            cv::Point3d(0.0, 1.0, 0.0),
            cv::Point3d(0.0, 0.0, -1.0),
        },
        {
            TargetFace::C,
            kArucoIdC,
            cv::Point3d(
                0.0,
                kApothemM * sy,
                kApothemM * cz),
            cv::Point3d(1.0, 0.0, 0.0),
            cv::Point3d(
                0.0,
                std::cos(angle_c),
                std::sin(angle_c)),
            cv::Point3d(0.0, sy, cz),
        },
    }};
    return models;
}

const TagFaceModel* modelForId(int id)
{
    for (const TagFaceModel& model : tagFaces()) {
        if (model.id == id) {
            return &model;
        }
    }
    return nullptr;
}

const TagFaceModel* modelForFace(TargetFace face)
{
    for (const TagFaceModel& model : tagFaces()) {
        if (model.face == face) {
            return &model;
        }
    }
    return nullptr;
}

std::array<cv::Point3d, 4> cornersForModel(const TagFaceModel& model)
{
    const double half = 0.5 * kArucoMarkerSizeM;
    const cv::Point3d u = model.right * half;
    const cv::Point3d v = model.down * half;
    return {{
        model.center_m - u - v,
        model.center_m + u - v,
        model.center_m + u + v,
        model.center_m - u + v,
    }};
}

double squaredDistance(const cv::Point2f& lhs, const cv::Point2f& rhs)
{
    const cv::Point2f delta = lhs - rhs;
    return static_cast<double>(delta.x) * delta.x +
           static_cast<double>(delta.y) * delta.y;
}

cv::Matx33d rodriguesToMat(const cv::Mat& rotation)
{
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
    const double trace =
        rotation(0, 0) + rotation(1, 1) + rotation(2, 2);
    cv::Vec4d q;
    if (trace > 0.0) {
        const double scale = std::sqrt(trace + 1.0) * 2.0;
        q[3] = 0.25 * scale;
        q[0] = (rotation(2, 1) - rotation(1, 2)) / scale;
        q[1] = (rotation(0, 2) - rotation(2, 0)) / scale;
        q[2] = (rotation(1, 0) - rotation(0, 1)) / scale;
    } else if (rotation(0, 0) > rotation(1, 1) &&
               rotation(0, 0) > rotation(2, 2)) {
        const double scale =
            std::sqrt(1.0 + rotation(0, 0) - rotation(1, 1) -
                      rotation(2, 2)) * 2.0;
        q[3] = (rotation(2, 1) - rotation(1, 2)) / scale;
        q[0] = 0.25 * scale;
        q[1] = (rotation(0, 1) + rotation(1, 0)) / scale;
        q[2] = (rotation(0, 2) + rotation(2, 0)) / scale;
    } else if (rotation(1, 1) > rotation(2, 2)) {
        const double scale =
            std::sqrt(1.0 + rotation(1, 1) - rotation(0, 0) -
                      rotation(2, 2)) * 2.0;
        q[3] = (rotation(0, 2) - rotation(2, 0)) / scale;
        q[0] = (rotation(0, 1) + rotation(1, 0)) / scale;
        q[1] = 0.25 * scale;
        q[2] = (rotation(1, 2) + rotation(2, 1)) / scale;
    } else {
        const double scale =
            std::sqrt(1.0 + rotation(2, 2) - rotation(0, 0) -
                      rotation(1, 1)) * 2.0;
        q[3] = (rotation(1, 0) - rotation(0, 1)) / scale;
        q[0] = (rotation(0, 2) + rotation(2, 0)) / scale;
        q[1] = (rotation(1, 2) + rotation(2, 1)) / scale;
        q[2] = 0.25 * scale;
    }

    const double norm = cv::norm(q);
    if (norm > std::numeric_limits<double>::epsilon()) {
        q /= norm;
    }
    if (q[3] < 0.0) {
        q *= -1.0;
    }
    return q;
}

double rotationAngleDegrees(
    const cv::Matx33d& lhs,
    const cv::Matx33d& rhs)
{
    const cv::Matx33d relative = lhs * rhs.t();
    const double cosine = std::clamp(
        (relative(0, 0) + relative(1, 1) +
         relative(2, 2) - 1.0) / 2.0,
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
        result =
            std::sin((1.0 - alpha) * theta) / sine * start +
            std::sin(alpha * theta) / sine * target;
    }
    result /= cv::norm(result);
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
    cv::Mat rotation_mat;
    cv::Rodrigues(rvec, rotation_mat);
    const cv::Matx33d rotation = rodriguesToMat(rotation_mat);
    const cv::Vec3d translation(
        tvec.at<double>(0),
        tvec.at<double>(1),
        tvec.at<double>(2));
    for (const cv::Point3d& point : object_points) {
        const cv::Vec3d transformed =
            rotation * cv::Vec3d(point.x, point.y, point.z) +
            translation;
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
        const cv::Point2f point(
            static_cast<float>(projected[index].x),
            static_cast<float>(projected[index].y));
        errors.push_back(
            std::sqrt(squaredDistance(point, image_points[index])));
    }
}

PoseEstimate makeEstimate(
    const ArucoObservation& observation,
    const std::vector<ArucoCornerMatch>& matches,
    const cv::Mat& rvec,
    const cv::Mat& tvec,
    const std::vector<double>& errors)
{
    PoseEstimate result;
    result.detected_this_frame = observation.detected_this_frame;
    result.tag_count = static_cast<int>(observation.tags.size());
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

    cv::Mat rotation_mat;
    cv::Rodrigues(rvec, rotation_mat);
    result.rotation = rodriguesToMat(rotation_mat);
    result.quaternion = quaternionFromRotation(result.rotation);

    double squared_sum = 0.0;
    double maximum = 0.0;
    std::array<int, 2> tag_inliers{};
    for (std::size_t index = 0; index < errors.size(); ++index) {
        const bool inlier = errors[index] <= kReprojErrorPx;
        result.matches[index].inlier = inlier;
        if (!inlier) {
            continue;
        }
        ++result.inlier_count;
        result.face_mask |=
            static_cast<std::uint8_t>(
                1U << static_cast<unsigned>(
                    result.matches[index].face));
        if (result.matches[index].tag_id == kArucoIdA) {
            ++tag_inliers[0];
        } else if (result.matches[index].tag_id == kArucoIdC) {
            ++tag_inliers[1];
        }
        squared_sum += errors[index] * errors[index];
        maximum = std::max(maximum, errors[index]);
    }
    if (result.inlier_count > 0) {
        result.reproj_rmse_px = std::sqrt(
            squared_sum /
            static_cast<double>(result.inlier_count));
    }
    result.max_reproj_px = maximum;
    return result;
}

std::vector<ArucoCornerMatch> matchesForObservation(
    const ArucoObservation& observation)
{
    std::vector<ArucoCornerMatch> matches;
    for (const ArucoTagObservation& tag : observation.tags) {
        const TagFaceModel* model = modelForId(tag.id);
        if (model == nullptr) {
            continue;
        }
        const std::array<cv::Point3d, 4> object =
            cornersForModel(*model);
        for (int corner = 0; corner < 4; ++corner) {
            ArucoCornerMatch match;
            match.face = model->face;
            match.tag_id = tag.id;
            match.corner_index = corner;
            match.object_m = object[static_cast<std::size_t>(corner)];
            match.image = tag.corners[static_cast<std::size_t>(corner)];
            matches.push_back(match);
        }
    }
    return matches;
}

std::optional<PoseEstimate> solveMultiTag(
    const ArucoObservation& observation,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion)
{
    std::vector<ArucoCornerMatch> matches =
        matchesForObservation(observation);
    if (matches.size() != 8) {
        return std::nullopt;
    }

    std::vector<cv::Point3d> object_points;
    std::vector<cv::Point2f> image_points;
    object_points.reserve(matches.size());
    image_points.reserve(matches.size());
    for (const ArucoCornerMatch& match : matches) {
        object_points.push_back(match.object_m);
        image_points.push_back(match.image);
    }

    cv::Mat camera_matrix_mat;
    cv::Mat(camera_matrix).copyTo(camera_matrix_mat);
    cv::Mat rvec;
    cv::Mat tvec;
    std::vector<int> inliers;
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
            240,
            kReprojErrorPx,
            0.99,
            inliers,
            cv::SOLVEPNP_EPNP);
    } catch (const cv::Exception&) {
        return std::nullopt;
    }
    if (!solved || inliers.size() < 6) {
        return std::nullopt;
    }

    std::vector<cv::Point3d> inlier_object;
    std::vector<cv::Point2f> inlier_image;
    for (const int index : inliers) {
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
    PoseEstimate estimate = makeEstimate(
        observation,
        matches,
        rvec,
        tvec,
        errors);
    const int inliers_a = static_cast<int>(std::count_if(
        estimate.matches.begin(),
        estimate.matches.end(),
        [](const ArucoCornerMatch& match) {
            return match.inlier && match.tag_id == kArucoIdA;
        }));
    const int inliers_c = static_cast<int>(std::count_if(
        estimate.matches.begin(),
        estimate.matches.end(),
        [](const ArucoCornerMatch& match) {
            return match.inlier && match.tag_id == kArucoIdC;
        }));
    const double inlier_ratio =
        estimate.matched_count > 0
            ? static_cast<double>(estimate.inlier_count) /
                  static_cast<double>(estimate.matched_count)
            : 0.0;
    estimate.valid =
        estimate.inlier_count >= 6 &&
        inliers_a >= 2 &&
        inliers_c >= 2 &&
        inlier_ratio >= kMinInlierRatio &&
        estimate.reproj_rmse_px <= kReprojErrorPx &&
        estimate.max_reproj_px <= kMaxReprojErrorPx;
    return estimate;
}

std::optional<PoseEstimate> solveSingleTag(
    const ArucoObservation& observation,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    const cv::Matx33d* prior_rotation,
    const cv::Vec3d* prior_translation)
{
    if (observation.tags.size() != 1) {
        return std::nullopt;
    }
    const ArucoTagObservation& tag = observation.tags.front();
    const TagFaceModel* model = modelForId(tag.id);
    if (model == nullptr) {
        return std::nullopt;
    }

    const std::array<cv::Point3d, 4> object_array =
        cornersForModel(*model);
    std::vector<cv::Point3d> object_points(
        object_array.begin(),
        object_array.end());
    std::vector<cv::Point2f> image_points(
        tag.corners.begin(),
        tag.corners.end());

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
        cv::Rodrigues(
            rvecs[static_cast<std::size_t>(index)],
            rotation_mat);
        const cv::Matx33d rotation = rodriguesToMat(rotation_mat);
        const cv::Vec3d translation(
            tvecs[static_cast<std::size_t>(index)].at<double>(0),
            tvecs[static_cast<std::size_t>(index)].at<double>(1),
            tvecs[static_cast<std::size_t>(index)].at<double>(2));
        const cv::Vec3d normal_camera =
            rotation * cv::Vec3d(
                model->normal.x,
                model->normal.y,
                model->normal.z);
        const double facing = normal_camera.dot(translation);
        double cost = facing;
        if (prior_rotation != nullptr && prior_translation != nullptr) {
            cost =
                rotationAngleDegrees(rotation, *prior_rotation) +
                100.0 * cv::norm(translation - *prior_translation);
        } else if (facing >= 0.0) {
            continue;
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
    PoseEstimate estimate = makeEstimate(
        observation,
        matchesForObservation(observation),
        rvec,
        tvec,
        errors);
    estimate.valid =
        estimate.inlier_count >= 3 &&
        estimate.reproj_rmse_px <= kReprojErrorPx &&
        estimate.max_reproj_px <= kMaxReprojErrorPx;
    return estimate;
}

bool samePose(
    const PoseEstimate& lhs,
    const PoseEstimate& rhs)
{
    return rotationAngleDegrees(lhs.rotation, rhs.rotation) < 15.0 &&
           cv::norm(lhs.tvec - rhs.tvec) < 0.05;
}

bool detectOnPolarity(
    const cv::Mat& image,
    cv::Ptr<cv::aruco::Dictionary> dictionary,
    cv::Ptr<cv::aruco::DetectorParameters> parameters,
    std::vector<int>& visible_ids,
    std::vector<ArucoTagObservation>& tags)
{
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    cv::aruco::detectMarkers(
        image,
        dictionary,
        corners,
        ids,
        parameters);
    visible_ids = ids;
    tags.clear();
    for (std::size_t index = 0; index < ids.size(); ++index) {
        const TagFaceModel* model = modelForId(ids[index]);
        if (model == nullptr ||
            corners[index].size() != 4) {
            continue;
        }
        ArucoTagObservation tag;
        tag.id = ids[index];
        tag.face = model->face;
        for (int corner = 0; corner < 4; ++corner) {
            tag.corners[static_cast<std::size_t>(corner)] =
                corners[index][static_cast<std::size_t>(corner)];
        }
        tags.push_back(tag);
    }
    return !tags.empty();
}

} // namespace

std::array<cv::Point3d, 4> arucoMarkerObjectCorners(TargetFace face)
{
    const TagFaceModel* model = modelForFace(face);
    if (model == nullptr) {
        return {};
    }
    return cornersForModel(*model);
}

ArucoObservation detectArucoMarkers(const cv::Mat& ir_image)
{
    if (ir_image.empty() || ir_image.type() != CV_8UC1) {
        throw std::invalid_argument(
            "ArUco detector expects a non-empty CV_8UC1 image");
    }

    static const cv::Ptr<cv::aruco::Dictionary> dictionary =
        cv::aruco::getPredefinedDictionary(
            cv::aruco::DICT_4X4_50);
    static const cv::Ptr<cv::aruco::DetectorParameters> parameters =
        []() {
            cv::Ptr<cv::aruco::DetectorParameters> value =
                cv::aruco::DetectorParameters::create();
            value->adaptiveThreshWinSizeMin = 3;
            value->adaptiveThreshWinSizeMax = 15;
            value->adaptiveThreshWinSizeStep = 4;
            value->minMarkerPerimeterRate = 0.005;
            value->maxMarkerPerimeterRate = 4.0;
            value->polygonalApproxAccuracyRate = 0.05;
            value->cornerRefinementMethod =
                cv::aruco::CORNER_REFINE_SUBPIX;
            value->cornerRefinementWinSize = 3;
            value->cornerRefinementMaxIterations = 20;
            value->cornerRefinementMinAccuracy = 0.1;
            value->minOtsuStdDev = 1.0;
            value->errorCorrectionRate = 1.0;
            return value;
        }();

    ArucoObservation result;
    if (detectOnPolarity(
            ir_image,
            dictionary,
            parameters,
            result.visible_ids,
            result.tags)) {
        result.detected_this_frame = true;
        result.inverted = false;
        return result;
    }

    cv::Mat inverted;
    cv::bitwise_not(ir_image, inverted);
    if (detectOnPolarity(
            inverted,
            dictionary,
            parameters,
            result.visible_ids,
            result.tags)) {
        result.detected_this_frame = true;
        result.inverted = true;
        return result;
    }
    result.tags.clear();
    return result;
}

struct ArucoPoseEstimator::Impl {
    bool locked = false;
    int misses = 0;
    int confirm_hits = 0;
    std::optional<PoseEstimate> pending;
    PoseEstimate last_output;

    bool has_raw_pose = false;
    cv::Vec3d raw_rvec{0.0, 0.0, 0.0};
    cv::Vec3d raw_tvec{0.0, 0.0, 0.0};
    cv::Matx33d raw_rotation = cv::Matx33d::eye();
    cv::Vec3d translation_velocity{0.0, 0.0, 0.0};
    cv::Matx33d rotation_velocity = cv::Matx33d::eye();
    bool has_motion_model = false;

    void resetState()
    {
        locked = false;
        misses = 0;
        confirm_hits = 0;
        pending.reset();
        last_output = {};
        has_raw_pose = false;
        has_motion_model = false;
        translation_velocity = cv::Vec3d(0.0, 0.0, 0.0);
        rotation_velocity = cv::Matx33d::eye();
    }

    void updateRawPose(const PoseEstimate& pose)
    {
        if (has_raw_pose) {
            translation_velocity = pose.tvec - raw_tvec;
            rotation_velocity =
                pose.rotation * raw_rotation.t();
            has_motion_model = true;
        }
        raw_rvec = pose.rvec;
        raw_tvec = pose.tvec;
        raw_rotation = pose.rotation;
        has_raw_pose = true;
    }

    cv::Matx33d priorRotation() const
    {
        return has_motion_model
            ? rotation_velocity * raw_rotation
            : raw_rotation;
    }

    cv::Vec3d priorTranslation() const
    {
        return has_motion_model
            ? raw_tvec + 0.8 * translation_velocity
            : raw_tvec;
    }

    PoseEstimate smooth(const PoseEstimate& current)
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
            kSmoothingAlpha * current.tvec +
            (1.0 - kSmoothingAlpha) * last_output.tvec;
        output.quaternion = slerp(
            last_output.quaternion,
            current.quaternion,
            kSmoothingAlpha);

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
        cv::Rodrigues(cv::Mat(smoothed_rotation), rvec);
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

    void registerSuccess(const PoseEstimate& pose)
    {
        updateRawPose(pose);
        locked = true;
        misses = 0;
        confirm_hits = kConfirmFrames;
        pending.reset();
    }

    void registerMiss()
    {
        ++misses;
        confirm_hits = 0;
        pending.reset();
        if (misses >= kLostFrames) {
            resetState();
        }
    }
};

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

ArucoPoseEstimator::ArucoPoseEstimator()
    : impl_(std::make_unique<Impl>())
{
}

ArucoPoseEstimator::~ArucoPoseEstimator() = default;

void ArucoPoseEstimator::reset()
{
    impl_->resetState();
}

PoseEstimate ArucoPoseEstimator::update(
    const ArucoObservation& observation,
    const cv::Matx33d& camera_matrix,
    const cv::Mat& distortion,
    double timestamp_ms)
{
    (void)timestamp_ms;
    PoseEstimate result;
    result.detected_this_frame = observation.detected_this_frame;
    result.locked = impl_->locked;
    result.tag_count = static_cast<int>(observation.tags.size());
    result.matches = matchesForObservation(observation);
    result.matched_count = static_cast<int>(result.matches.size());

    if (observation.tags.empty()) {
        impl_->registerMiss();
        PoseEstimate miss = impl_->last_output;
        miss.valid = false;
        miss.locked = impl_->locked;
        miss.detected_this_frame = false;
        miss.tag_count = 0;
        miss.matches.clear();
        miss.matched_count = 0;
        miss.face_mask = 0;
        miss.inlier_count = 0;
        miss.reproj_rmse_px = 0.0;
        miss.max_reproj_px = 0.0;
        return miss;
    }

    std::optional<PoseEstimate> candidate;
    if (observation.tags.size() == 2) {
        candidate = solveMultiTag(
            observation,
            camera_matrix,
            distortion);
    }
    if (!candidate.has_value() || !candidate->valid) {
        for (const ArucoTagObservation& tag : observation.tags) {
            ArucoObservation single;
            single.detected_this_frame = true;
            single.tags.push_back(tag);
            const cv::Matx33d prior_rotation = impl_->priorRotation();
            const cv::Vec3d prior_translation = impl_->priorTranslation();
            const std::optional<PoseEstimate> single_pose =
                solveSingleTag(
                    single,
                    camera_matrix,
                    distortion,
                    impl_->has_raw_pose ? &prior_rotation : nullptr,
                    impl_->has_raw_pose ? &prior_translation : nullptr);
            if (single_pose.has_value() &&
                single_pose->valid) {
                candidate = single_pose;
                break;
            }
        }
    }

    if (!candidate.has_value() || !candidate->valid) {
        impl_->registerMiss();
        result.valid = false;
        result.locked = impl_->locked;
        return result;
    }

    candidate->detected_this_frame = true;
    candidate->tag_count = static_cast<int>(observation.tags.size());
    if (!impl_->locked) {
        if (impl_->pending.has_value() &&
            samePose(*impl_->pending, *candidate)) {
            ++impl_->confirm_hits;
        } else {
            impl_->pending = *candidate;
            impl_->confirm_hits = 1;
        }
        if (impl_->confirm_hits < kConfirmFrames) {
            candidate->valid = false;
            candidate->locked = false;
            return *candidate;
        }
    }

    impl_->registerSuccess(*candidate);
    return impl_->smooth(*candidate);
}

} // namespace detect_2d
