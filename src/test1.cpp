#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API

int main(int argc, char * argv[]) try
{
    rs2::colorizer color_map;
    rs2::pipeline pipe;

    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
    pipe.start(cfg);

    using namespace cv;

    namedWindow("Depth Image", WINDOW_AUTOSIZE);
    namedWindow("Color Image", WINDOW_AUTOSIZE);

    while (waitKey(1) < 0 && getWindowProperty("Depth Image", WND_PROP_AUTOSIZE) >= 0)
    {
        rs2::frameset data = pipe.wait_for_frames(); 
        rs2::frame depth = data.get_depth_frame();
        rs2::frame color = data.get_color_frame();

        if (!depth || !color)
            continue;
        rs2::frame depth_colorized = depth.apply_filter(color_map);
        //转换成视频帧
        auto depth_vf = depth_colorized.as<rs2::video_frame>();
        auto color_vf = color.as<rs2::video_frame>();

        // Create OpenCV matrix of size (w,h) from the colorized depth data
        Mat depth_image(Size(depth_vf.get_width(), depth_vf.get_height()), CV_8UC3, (void*)depth_colorized.get_data(), Mat::AUTO_STEP);
        Mat color_image(Size(color_vf.get_width(), color_vf.get_height()), CV_8UC3, (void*)color.get_data(), Mat::AUTO_STEP);
        // Update the window with new data
        imshow("Depth Image", depth_image);
        imshow("Color Image", color_image);
    }

    return EXIT_SUCCESS;
}
catch (const rs2::error & e)
{
    std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;
    return EXIT_FAILURE;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return EXIT_FAILURE;
}
