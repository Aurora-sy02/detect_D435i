#pragma once

#include "detect_2d/types.hpp"

#include <string>

namespace detect_2d {

struct AppOptions {
    DetectionConfig detection;
    bool emitter_enabled = true;
    bool show_help = false;
    bool run_self_test = false;
    std::string dump_ir_path;
};

void printUsage(const char* program);
AppOptions parseArgs(int argc, char** argv);

} // namespace detect_2d
