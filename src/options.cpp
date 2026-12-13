#include "detect_2d/options.hpp"

#include <algorithm>
#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace detect_2d {
namespace {

int parseInt(const std::string& option, const std::string& value)
{
    std::size_t parsed = 0;
    int result = 0;
    try {
        result = std::stoi(value, &parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument(option + " expects an integer, got '" + value + "'");
    }

    if (parsed != value.size()) {
        throw std::invalid_argument(option + " expects an integer, got '" + value + "'");
    }
    return result;
}

double parseDouble(const std::string& option, const std::string& value)
{
    std::size_t parsed = 0;
    double result = 0.0;
    try {
        result = std::stod(value, &parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument(option + " expects a number, got '" + value + "'");
    }

    if (parsed != value.size()) {
        throw std::invalid_argument(option + " expects a number, got '" + value + "'");
    }
    return result;
}

void validateConfig(const DetectionConfig& config)
{
    if (config.local_threshold < 0.0) {
        throw std::invalid_argument("--local-threshold must be non-negative");
    }
    if (config.min_peak < 0 || config.min_peak > 255) {
        throw std::invalid_argument("--min-peak must be in [0, 255]");
    }
    if (config.rescue_min_peak < 0 ||
        config.rescue_min_peak > config.min_peak) {
        throw std::invalid_argument(
            "--rescue-min-peak must be in [0, --min-peak]");
    }
    if (config.max_dark_peak < 0 || config.max_dark_peak > 255) {
        throw std::invalid_argument("--max-dark-peak must be in [0, 255]");
    }
    if (config.min_area < 1 || config.max_area < config.min_area) {
        throw std::invalid_argument("--min-area/--max-area are invalid");
    }
    if (config.rescue_max_area < config.max_area) {
        throw std::invalid_argument(
            "--rescue-max-area must be at least --max-area");
    }
    if (config.cluster_radius <= 0.0) {
        throw std::invalid_argument("--cluster-radius must be positive");
    }
    if (config.min_blobs < 4 || config.max_blobs < config.min_blobs ||
        config.max_blobs > 32) {
        throw std::invalid_argument(
            "--min-blobs/--max-blobs must satisfy 4 <= min <= max <= 32");
    }
    if (config.pattern_tolerance < 0.0 || config.pattern_tolerance > 0.25) {
        throw std::invalid_argument("--pattern-tolerance must be in [0, 0.25]");
    }
    if (config.print_interval_ms < 0) {
        throw std::invalid_argument("--print-interval-ms must be non-negative");
    }
    if (config.top_hat_kernel < 3 || config.top_hat_kernel % 2 == 0) {
        throw std::invalid_argument("top-hat kernel must be a positive odd number >= 3");
    }
}

void validatePoseConfig(const PoseConfig& config)
{
    if (config.signature_tolerance < 0.0 ||
        config.signature_tolerance > 0.25) {
        throw std::invalid_argument(
            "--pattern-tolerance must be in [0, 0.25]");
    }
    if (config.homography_rmse_px <= 0.0 ||
        config.reproj_error_px <= 0.0 ||
        config.max_reproj_error_px < config.reproj_error_px) {
        throw std::invalid_argument(
            "pose reprojection thresholds are invalid");
    }
    if (config.tracking_gate_px <= 0.0) {
        throw std::invalid_argument(
            "--pose-tracking-gate-px must be positive");
    }
    if (config.smoothing_alpha <= 0.0 || config.smoothing_alpha > 1.0) {
        throw std::invalid_argument(
            "--pose-smoothing-alpha must be in (0, 1]");
    }
    if (config.init_min_points_per_face < 4 ||
        config.init_min_points_per_face > 6) {
        throw std::invalid_argument(
            "minimum points per initialization face must be in [4, 6]");
    }
    if (config.init_min_inliers < 6) {
        throw std::invalid_argument(
            "pose initialization requires at least 6 inliers");
    }
    if (config.track_min_inliers < 4) {
        throw std::invalid_argument(
            "pose tracking requires at least 4 inliers");
    }
    if (config.confirm_frames < 1 || config.lost_frames < 1) {
        throw std::invalid_argument(
            "pose confirmation and loss frame counts must be positive");
    }
}

void validateCameraOptions(const AppOptions& options)
{
    if (options.exposure < -1) {
        throw std::invalid_argument("--exposure must be positive");
    }
    if (options.gain < -1) {
        throw std::invalid_argument("--gain must be positive");
    }
    if (options.auto_exposure < -1 || options.auto_exposure > 1) {
        throw std::invalid_argument("--auto-exposure expects 'on' or 'off'");
    }
    if ((options.ir_width == 0) != (options.ir_height == 0) ||
        (options.ir_width == 0) != (options.ir_fps == 0) ||
        options.ir_width < 0 || options.ir_height < 0 ||
        options.ir_fps < 0) {
        throw std::invalid_argument("--ir-profile is invalid");
    }
    if (options.display_fps < 1 || options.display_fps > 240) {
        throw std::invalid_argument("--display-fps must be in [1, 240]");
    }
}

} // namespace

void printUsage(const char* program)
{
    std::cout
        << "用法：" << program << " [选项]\n\n"
        << "从 D435i Infrared 1 图像中识别六棱柱 A/B/C 三面并输出 6D 位姿。\n\n"
        << "选项：\n"
        << "  --emitter on|off          开启或关闭 D435i 红外投影器（默认：关闭）\n"
        << "  --polarity dark|bright    检测暗斑或亮斑（默认：亮斑）\n"
        << "  --exposure VALUE          设置红外手动曝光，并关闭自动曝光\n"
        << "  --gain VALUE              设置红外增益，并关闭自动曝光\n"
        << "  --auto-exposure on|off    开启或关闭红外自动曝光\n"
        << "  --local-threshold VALUE   顶帽/黑帽局部对比度阈值(默认:15)\n"
        << "  --min-peak VALUE          亮斑模式最小灰度值(默认:100)\n"
        << "  --rescue-min-peak VALUE   目标附近暗斑补点阈值(默认:80)\n"
        << "  --max-dark-peak VALUE     暗斑模式最大灰度值(默认:215)\n"
        << "  --min-area VALUE          1280x720 下连通域最小面积(默认:25)\n"
        << "  --max-area VALUE          1280x720 下连通域最大面积(默认:200)\n"
        << "  --rescue-max-area VALUE   目标附近补点最大面积(默认:600)\n"
        << "  --cluster-radius VALUE    1280x720 下候选点聚类距离(默认:45)\n"
        << "  --min-blobs VALUE         点簇最少点数(默认:4)\n"
        << "  --max-blobs VALUE         点簇最多点数(默认:18)\n"
        << "  --pattern-tolerance VALUE 面模板距离签名容差(默认:0.10)\n"
        << "  --pose-reproj-error PX    6D PnP 重投影误差上限(默认:2.0)\n"
        << "  --pose-tracking-gate-px PX 跟踪关联门限(默认:12.0)\n"
        << "  --pose-smoothing-alpha A  位姿平滑系数，范围 0~1(默认:0.35)\n"
        << "  --confirm-frames VALUE    初始位姿确认帧数(默认:2)\n"
        << "  --lost-frames VALUE       清除锁定位姿的丢失帧数(默认:5)\n"
        << "  --print-interval-ms VALUE 控制台输出周期,单位毫秒(默认:200)\n"
        << "  --no-gui                  不创建 OpenCV 窗口，仅终端输出\n"
        << "  --ir-profile WxH@F        指定 IR1 分辨率和帧率(默认:848x480@60)\n"
        << "  --display-fps VALUE       窗口最大刷新率，默认 30\n"
        << "  --self-test               无相机时运行检测自检\n"
        << "  --dump-ir PATH            保存首帧 Infrared 1 图像后退出\n"
        << "  --help                    显示此帮助信息\n\n"
        << "目标模型:A/B/C 三面各 6 个 3 mm 反光点。\n\n"
        << "在图像窗口中按 q 或 Esc 退出。\n";
}

AppOptions parseArgs(int argc, char** argv)
{
    AppOptions options;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];

        const auto requireValue = [&](const std::string& option) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(option + " requires a value");
            }
            return argv[++i];
        };

        if (argument == "--help" || argument == "-h") {
            options.show_help = true;
        } else if (argument == "--self-test") {
            options.run_self_test = true;
        } else if (argument == "--no-gui" || argument == "--headless") {
            options.no_gui = true;
        } else if (argument == "--ir-profile") {
            const std::string value = requireValue(argument);
            std::string normalized = value;
            std::replace(normalized.begin(), normalized.end(), 'x', ' ');
            std::replace(normalized.begin(), normalized.end(), 'X', ' ');
            std::replace(normalized.begin(), normalized.end(), '@', ' ');
            std::istringstream stream(normalized);
            if (!(stream >> options.ir_width >> options.ir_height >>
                  options.ir_fps) ||
                !(stream >> std::ws).eof()) {
                throw std::invalid_argument(
                    "--ir-profile expects WIDTHxHEIGHT@FPS");
            }
        } else if (argument == "--display-fps") {
            options.display_fps =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--dump-ir") {
            options.dump_ir_path = requireValue(argument);
            if (options.dump_ir_path.empty()) {
                throw std::invalid_argument("--dump-ir requires a non-empty path");
            }
        } else if (argument == "--emitter") {
            const std::string value = requireValue(argument);
            if (value == "on") {
                options.emitter_enabled = true;
            } else if (value == "off") {
                options.emitter_enabled = false;
            } else {
                throw std::invalid_argument("--emitter expects 'on' or 'off'");
            }
        } else if (argument == "--polarity") {
            const std::string value = requireValue(argument);
            if (value == "dark") {
                options.detection.polarity = MarkerPolarity::Dark;
            } else if (value == "bright") {
                options.detection.polarity = MarkerPolarity::Bright;
            } else {
                throw std::invalid_argument("--polarity expects 'dark' or 'bright'");
            }
        } else if (argument == "--exposure") {
            options.exposure =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--gain") {
            options.gain =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--auto-exposure") {
            const std::string value = requireValue(argument);
            if (value == "on") {
                options.auto_exposure = 1;
            } else if (value == "off") {
                options.auto_exposure = 0;
            } else {
                throw std::invalid_argument(
                    "--auto-exposure expects 'on' or 'off'");
            }
        } else if (argument == "--local-threshold") {
            options.detection.local_threshold =
                parseDouble(argument, requireValue(argument));
        } else if (argument == "--min-peak") {
            options.detection.min_peak =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--rescue-min-peak") {
            options.detection.rescue_min_peak =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--max-dark-peak") {
            options.detection.max_dark_peak =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--min-area") {
            options.detection.min_area =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--max-area") {
            options.detection.max_area =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--rescue-max-area") {
            options.detection.rescue_max_area =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--cluster-radius") {
            options.detection.cluster_radius =
                parseDouble(argument, requireValue(argument));
        } else if (argument == "--min-blobs") {
            options.detection.min_blobs =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--max-blobs") {
            options.detection.max_blobs =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--pattern-tolerance") {
            options.detection.pattern_tolerance =
                parseDouble(argument, requireValue(argument));
        } else if (argument == "--confirm-frames") {
            options.pose.confirm_frames =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--lost-frames") {
            options.pose.lost_frames =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--print-interval-ms") {
            options.detection.print_interval_ms =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--pose-reproj-error") {
            options.pose.reproj_error_px =
                parseDouble(argument, requireValue(argument));
            options.pose.max_reproj_error_px =
                2.0 * options.pose.reproj_error_px;
        } else if (argument == "--pose-tracking-gate-px") {
            options.pose.tracking_gate_px =
                parseDouble(argument, requireValue(argument));
        } else if (argument == "--pose-smoothing-alpha") {
            options.pose.smoothing_alpha =
                parseDouble(argument, requireValue(argument));
        } else {
            throw std::invalid_argument("unknown option: " + argument);
        }
    }

    validateConfig(options.detection);
    options.pose.signature_tolerance =
        options.detection.pattern_tolerance;
    validatePoseConfig(options.pose);
    validateCameraOptions(options);
    return options;
}

} // namespace detect_2d
