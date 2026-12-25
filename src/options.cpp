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
        throw std::invalid_argument(
            option + " expects an integer, got '" + value + "'");
    }
    if (parsed != value.size()) {
        throw std::invalid_argument(
            option + " expects an integer, got '" + value + "'");
    }
    return result;
}

void validateOptions(const AppOptions& options)
{
    if (options.exposure < -1) {
        throw std::invalid_argument("--exposure must be positive");
    }
    if (options.gain < -1) {
        throw std::invalid_argument("--gain must be positive");
    }
    if (options.auto_exposure < -1 || options.auto_exposure > 1) {
        throw std::invalid_argument(
            "--auto-exposure expects 'on' or 'off'");
    }
    if (options.ir_width <= 0 || options.ir_height <= 0 ||
        options.ir_fps <= 0) {
        throw std::invalid_argument("--ir-profile is invalid");
    }
    if (options.display_fps < 1 || options.display_fps > 240) {
        throw std::invalid_argument(
            "--display-fps must be in [1, 240]");
    }
    if (options.print_interval_ms < 0) {
        throw std::invalid_argument(
            "--print-interval-ms must be non-negative");
    }
}

} // namespace

void printUsage(const char* program)
{
    std::cout
        << "用法：" << program << " [选项]\n\n"
        << "从 D435i Infrared 1 图像检测 A/C 面上的两个 ArUco 标签并输出 6D 位姿。\n\n"
        << "固定目标：\n"
        << "  DICT_4X4_50，黑色方框 7.5 mm，ID 0→A 面，ID 2→C 面\n\n"
        << "选项：\n"
        << "  --emitter on|off          开启或关闭 D435i 红外投影器（默认：关闭）\n"
        << "  --exposure VALUE          手动红外曝光(默认:2000)\n"
        << "  --gain VALUE              红外增益(默认:32)\n"
        << "  --auto-exposure on|off    自动红外曝光(默认:off)\n"
        << "  --ir-profile WxH@F        指定 IR1 分辨率和帧率(默认:1280x720@30)\n"
        << "  --display-fps VALUE       窗口最大刷新率(默认:30)\n"
        << "  --no-gui                  不创建 OpenCV 窗口，仅终端输出\n"
        << "  --print-interval-ms VALUE 控制台输出周期(默认:200)\n"
        << "  --dump-ir PATH            保存首帧 Infrared 1 图像后退出\n"
        << "  --self-test               无相机时运行 ArUco 检测和 PnP 自检\n"
        << "  --help                    显示此帮助信息\n\n"
        << "在图像窗口中按 q 或 Esc 退出。\n";
}

AppOptions parseArgs(int argc, char** argv)
{
    AppOptions options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const auto requireValue =
            [&](const std::string& option) -> std::string {
                if (index + 1 >= argc) {
                    throw std::invalid_argument(
                        option + " requires a value");
                }
                return argv[++index];
            };

        if (argument == "--help" || argument == "-h") {
            options.show_help = true;
        } else if (argument == "--self-test") {
            options.run_self_test = true;
        } else if (argument == "--no-gui" ||
                   argument == "--headless") {
            options.no_gui = true;
        } else if (argument == "--ir-profile") {
            std::string normalized = requireValue(argument);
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
        } else if (argument == "--print-interval-ms") {
            options.print_interval_ms =
                parseInt(argument, requireValue(argument));
        } else if (argument == "--dump-ir") {
            options.dump_ir_path = requireValue(argument);
            if (options.dump_ir_path.empty()) {
                throw std::invalid_argument(
                    "--dump-ir requires a non-empty path");
            }
        } else if (argument == "--emitter") {
            const std::string value = requireValue(argument);
            if (value == "on") {
                options.emitter_enabled = true;
            } else if (value == "off") {
                options.emitter_enabled = false;
            } else {
                throw std::invalid_argument(
                    "--emitter expects 'on' or 'off'");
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
        } else {
            throw std::invalid_argument(
                "unknown option: " + argument);
        }
    }

    validateOptions(options);
    return options;
}

} // namespace detect_2d
