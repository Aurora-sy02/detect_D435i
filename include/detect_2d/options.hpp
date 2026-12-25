#pragma once

#include <string>

namespace detect_2d {

struct AppOptions {
    bool emitter_enabled = false;
    bool no_gui = false;
    int ir_width = 1280;
    int ir_height = 720;
    int ir_fps = 30;
    int display_fps = 30;
    int print_interval_ms = 200;
    bool show_help = false;
    bool run_self_test = false;
    std::string dump_ir_path;
    int exposure = 2000;
    int gain = 32;
    int auto_exposure = 0;
};

void printUsage(const char* program);
AppOptions parseArgs(int argc, char** argv);

} // namespace detect_2d
