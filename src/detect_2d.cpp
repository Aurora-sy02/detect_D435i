#include "detect_2d/app.hpp"
#include "detect_2d/options.hpp"

#include <librealsense2/rs.hpp>

#include <exception>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv)
{
    try {
        const detect_2d::AppOptions options = detect_2d::parseArgs(argc, argv);
        if (options.show_help) {
            detect_2d::printUsage(argv[0]);
            return 0;
        }
        if (options.run_self_test) {
            return detect_2d::runSelfTest();
        }
        return detect_2d::runCamera(options);
    } catch (const rs2::error& error) {
        std::cerr
            << "RealSense error: "
            << error.get_failed_function() << '('
            << error.get_failed_args() << "): "
            << error.what() << '\n';
        return 1;
    } catch (const std::invalid_argument& error) {
        std::cerr << "Argument error: " << error.what() << "\n\n";
        detect_2d::printUsage(argv[0]);
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
