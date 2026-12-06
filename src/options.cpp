#include "detect_2d/options.hpp"

#include <exception>
#include <iostream>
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
    if (config.max_dark_peak < 0 || config.max_dark_peak > 255) {
        throw std::invalid_argument("--max-dark-peak must be in [0, 255]");
    }
    if (config.min_area < 1 || config.max_area < config.min_area) {
        throw std::invalid_argument("--min-area/--max-area are invalid");
    }
    if (config.cluster_radius <= 0.0) {
        throw std::invalid_argument("--cluster-radius must be positive");
    }
    if (config.min_blobs < 4 || config.max_blobs < config.min_blobs ||
        config.max_blobs > 12) {
        throw std::invalid_argument(
            "--min-blobs/--max-blobs must satisfy 4 <= min <= max <= 12");
    }
    if (config.pattern_tolerance < 0.0 || config.pattern_tolerance > 0.5) {
        throw std::invalid_argument("--pattern-tolerance must be in [0, 0.5]");
    }
    if (config.min_confidence < 0.0 || config.min_confidence > 1.0) {
        throw std::invalid_argument("--min-confidence must be in [0, 1]");
    }
    if (config.confirm_frames < 1) {
        throw std::invalid_argument("--confirm-frames must be at least 1");
    }
    if (config.lost_frames < 1) {
        throw std::invalid_argument("--lost-frames must be at least 1");
    }
    if (config.print_interval_ms < 0) {
        throw std::invalid_argument("--print-interval-ms must be non-negative");
    }
    if (config.top_hat_kernel < 3 || config.top_hat_kernel % 2 == 0) {
        throw std::invalid_argument("top-hat kernel must be a positive odd number >= 3");
    }
    if (config.tracking_jump_limit <= 0.0) {
        throw std::invalid_argument("tracking jump limit must be positive");
    }
    if (config.smoothing_alpha <= 0.0 || config.smoothing_alpha > 1.0) {
        throw std::invalid_argument("smoothing alpha must be in (0, 1]");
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
}

} // namespace

void printUsage(const char* program)
{
    std::cout
        << "用法：" << program << " [选项]\n\n"
        << "从 D435i 的 Infrared 1 图像中检测一个红外反光标记点簇。\n\n"
        << "选项：\n"
        << "  --emitter on|off          开启或关闭 D435i 红外投影器（默认：关闭）\n"
        << "  --polarity dark|bright    检测暗斑或亮斑（默认：亮斑）\n"
        << "  --exposure VALUE          设置红外手动曝光，并关闭自动曝光\n"
        << "  --gain VALUE              设置红外增益，并关闭自动曝光\n"
        << "  --auto-exposure on|off    开启或关闭红外自动曝光\n"
        << "  --local-threshold VALUE   顶帽/黑帽局部对比度阈值(默认:8)\n"
        << "  --min-peak VALUE          亮斑模式最小灰度值(默认:80)\n"
        << "  --max-dark-peak VALUE     暗斑模式最大灰度值(默认:215)\n"
        << "  --min-area VALUE          连通域最小面积(默认:3)\n"
        << "  --max-area VALUE          连通域最大面积(默认:80)\n"
        << "  --cluster-radius VALUE    候选点最大聚类距离，单位像素(默认:50)\n"
        << "  --min-blobs VALUE         四点匹配前点簇最少点数，范围 4~6)默认:4)\n"
        << "  --max-blobs VALUE         点簇最多点数(默认:10)\n"
        << "  --pattern-tolerance VALUE 四点形状归一化误差上限(默认:0.15)\n"
        << "  --min-confidence VALUE    最低匹配置信度，范围 0~1(默认:0.70)\n"
        << "  --confirm-frames VALUE    确认目标所需连续帧数(默认:3)\n"
        << "  --lost-frames VALUE       取消目标的连续丢失帧数(默认:20)\n"
        << "  --print-interval-ms VALUE 控制台输出周期,单位毫秒(默认:200)\n"
        << "  --self-test               无相机时运行检测自检\n"
        << "  --dump-ir PATH            保存首帧 Infrared 1 图像后退出\n"
        << "  --help                    显示此帮助信息\n\n"
        << "贴纸布局:3 mm 主点位于 (0,0) mm,2 mm 点位于\n"
        << "(20,0)、(12,14) 和 (0,20) mm。允许等比缩放和旋转。\n\n"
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
        } else if (argument == "--max-dark-peak") {
            options.detection.max_dark_peak =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--min-area") {
            options.detection.min_area =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--max-area") {
            options.detection.max_area =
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
        } else if (argument == "--min-confidence") {
            options.detection.min_confidence =
                parseDouble(argument, requireValue(argument));
        } else if (argument == "--confirm-frames") {
            options.detection.confirm_frames =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--lost-frames") {
            options.detection.lost_frames =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--print-interval-ms") {
            options.detection.print_interval_ms =
                parseInt(argument, requireValue(argument));
        } else {
            throw std::invalid_argument("unknown option: " + argument);
        }
    }

    validateConfig(options.detection);
    validateCameraOptions(options);
    return options;
}

} // namespace detect_2d
