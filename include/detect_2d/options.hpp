#pragma once

#include "detect_2d/pose.hpp"
#include "detect_2d/types.hpp"

#include <string>

namespace detect_2d {

struct AppOptions {
    DetectionConfig detection;
    PoseConfig pose;
    bool emitter_enabled = false;
    bool no_gui = false;
    int ir_width = 848;
    int ir_height = 480;
    int ir_fps = 60;
    int display_fps = 30;
    bool show_help = false;
    bool run_self_test = false;
    std::string dump_ir_path;
    int exposure = -1;
    int gain = -1;
    int auto_exposure = -1;
};

void printUsage(const char* program);
AppOptions parseArgs(int argc, char** argv);

} // namespace detect_2d
