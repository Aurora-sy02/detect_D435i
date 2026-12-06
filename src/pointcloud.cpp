#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp> 

#include<iostream>

using namespace cv;

void process_pointcloud(const rs2::points& points,
                        const rs2::video_frame& color_frame,
                        double timestamp_ms){
    const rs2::vertex* vertices = points.get_vertices();
    const rs2::texture_coordinate* uv = points.get_texture_coordinates();

    const auto* pixels = static_cast<const std::uint8_t*>(color_frame.get_data());

    const int width = color_frame.get_width();
    const int height = color_frame.get_height();
    const int bpp = color_frame.get_bits_per_pixel();
    const int stride = color_frame.get_stride_in_bytes();

    std::size_t valid_count = 0;
    
    for(std::size_t i = 0; i<points.size();++i){
        const rs2::vertex& p = vertices[i];
        const rs2::texture_coordinate& t = uv[i];

        if(!std::isfinite(p.z)||p.z <= 0.2F || p.z >= 3.0F){
            continue;
        }

        if(!std::isfinite(t.u)||!std::isfinite(t.v)||
            t.u < 0.0F || t.u > 1.0F ||
            t.v < 0.0F || t.v > 1.0F){
            continue;
        }

        const int u = std::clamp(static_cast<int>(std::lround(t.u*(width-1))),
                                0, height-1);
        const int v = std::clamp(static_cast<int>(std::lround(t.v*(width-1))),
                                0, height-1);
        
        const std::uint8_t* pixel = pixels + v*stride + u*bpp;

        const std::uint8_t b = pixel[0];
        const std::uint8_t g = pixel[1];
        const std::uint8_t r = pixel[2];

        const float x = p.x;
        const float y = p.y;
        const float z = p.z;

        ++valid_count;

    }

    std::cout << "有效点: " << valid_count << "\r" << std::flush;
                        }

int main(){

    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int fps = 30;

    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, fps);
    cfg.enable_stream(RS2_STREAM_COLOR, width, height, RS2_FORMAT_BGR8, fps);
    
    rs2::pipeline pipe;
    rs2::pipeline_profile profile = pipe.start(cfg);

    std::cout << "设备：" 
              << profile.get_device().get_info(RS2_CAMERA_INFO_NAME)
              << std::endl;

    rs2::align align_to_color(RS2_STREAM_COLOR);
    rs2::pointcloud pointcloud;

    for(int i = 0; i < 30; i++){
        pipe.wait_for_frames();
    }

    std::size_t frame_number = 0;

    while(waitKey(1)<0){
        rs2::frameset frames = pipe.wait_for_frames();

        frames = align_to_color.process(frames);

        rs2::depth_frame depth_frame = frames.get_depth_frame();
        rs2::video_frame color_frame = frames.get_color_frame();
    
        if(!depth_frame || !color_frame){
            continue;
        }

        pointcloud.map_to(color_frame);

        rs2::points points = pointcloud.calculate(depth_frame);
        const double timestamp_ms = depth_frame.get_timestamp();

        process_pointcloud(points, color_frame, timestamp_ms);

        ++frame_number;

        if(frame_number % 30 == 0){
            std::cout << "\n已处理点云帧: "
                      << frame_number << std::endl;
        }
    }
    pipe.stop();

    return 0;
}
