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
    if (options.auto_exposure < -1 || options.auto_exposure > 1) {
        throw std::invalid_argument("--auto-exposure expects 'on' or 'off'");
    }
}

} // namespace

void printUsage(const char* program)
{
    std::cout
        << "Usage: " << program << " [options]\n\n"
        << "Detect one IR-reflective marker cluster in the D435i Infrared 1 stream.\n\n"
        << "Options:\n"
        << "  --emitter on|off          Enable/disable D435i IR projector (default: on)\n"
        << "  --polarity dark|bright    Detect dark spots or bright spots (default: bright)\n"
        << "  --exposure VALUE          Set manual IR exposure; disables auto exposure\n"
        << "  --auto-exposure on|off    Enable or disable automatic IR exposure\n"
        << "  --local-threshold VALUE   Minimum local black/top-hat contrast (default: 8)\n"
        << "  --min-peak VALUE          Bright-mode minimum intensity (default: 80)\n"
        << "  --max-dark-peak VALUE     Dark-mode maximum intensity (default: 215)\n"
        << "  --min-area VALUE          Minimum connected-component area (default: 3)\n"
        << "  --max-area VALUE          Maximum connected-component area (default: 80)\n"
        << "  --cluster-radius VALUE    Maximum marker distance in pixels (default: 50)\n"
        << "  --min-blobs VALUE         Minimum points before 4-point matching, 4-6 (default: 4)\n"
        << "  --max-blobs VALUE         Maximum points in a cluster (default: 10)\n"
        << "  --pattern-tolerance VALUE Maximum normalized shape error (default: 0.15)\n"
        << "  --min-confidence VALUE    Minimum confidence, 0-1 (default: 0.70)\n"
        << "  --confirm-frames VALUE    Consecutive frames needed to confirm (default: 3)\n"
        << "  --lost-frames VALUE       Missed frames before target is lost (default: 20)\n"
        << "  --print-interval-ms VALUE Console output period (default: 200)\n"
        << "  --self-test               Run detector tests without a camera\n"
        << "  --dump-ir PATH            Save the first IR1 frame and exit\n"
        << "  --help                    Show this help\n\n"
        << "Sticker layout: 3 mm at (0,0) mm, and 2 mm points near\n"
        << "(20,0), (12,14), and (0,20) mm. Scale and rotation are allowed.\n\n"
        << "Press q or Esc in the image window to exit.\n";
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
