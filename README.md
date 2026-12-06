# D435i 红外反光标记二维检测

本项目使用 Intel RealSense D435i 的 `Infrared 1` 图像检测红外反光标记组，输出标记点簇是否存在、二维中心和边界框。

当前程序针对以下场景进行了实测：

- 黑色或深色背景上的明亮反光点。
- 白色或高亮背景上的暗色标记边缘。
- 近距离工作，推荐距离约 `0.3～0.5 m`。
- 使用一个 3 mm 主点和三个 2 mm 编码点组成非对称四点图案。

程序输出的是四个标记点形成的点簇中心和包围框，不检测白色柱体或其他完整物体轮廓。

## 功能

- 只读取 D435i `Infrared 1` 的 `Y8` 图像。
- 自动选择 `848×480@60`、`848×480@30`、`640×360@60` 或 `640×360@30`。
- 支持亮斑和暗斑两种检测极性。
- 亮斑使用顶帽滤波 `MORPH_TOPHAT`。
- 暗斑使用黑帽滤波 `MORPH_BLACKHAT`。
- 使用连通域分析提取候选点。
- 根据距离将候选点聚合为点簇。
- 使用四点距离比例匹配预设贴纸布局。
- 使用连续帧确认、位置关联和中心平滑抑制误检和抖动。
- 支持内置红外投影器开关。
- 支持保存原始 IR1 图像和无需相机的合成自检。

## 项目结构

```text
.
├── CMakeLists.txt
├── README.md
├── include/
│   └── detect_2d/
│       ├── app.hpp
│       ├── detector.hpp
│       ├── options.hpp
│       ├── tracker.hpp
│       └── types.hpp
└── src/
    ├── app.cpp
    ├── detect_2d.cpp
    ├── detection.cpp
    ├── options.cpp
    ├── pointcloud.cpp
    ├── test1.cpp
    └── tracker.cpp
```

主要模块：

| 文件 | 作用 |
| --- | --- |
| `src/detect_2d.cpp` | 程序入口、异常处理 |
| `src/app.cpp` | RealSense 数据流、连续帧跟踪、显示和输出 |
| `src/detection.cpp` | 顶帽/黑帽滤波、连通域、点簇和图案匹配 |
| `src/tracker.cpp` | 连续帧确认、丢失判断和坐标平滑 |
| `src/options.cpp` | 命令行参数解析和校验 |
| `include/detect_2d/types.hpp` | 检测配置和结果类型 |

## 依赖

- CMake 3.16 或更高版本
- 支持 C++17 的编译器
- Intel RealSense SDK 2，即 `librealsense2`
- OpenCV 4

Ubuntu 上可使用 `pkg-config` 检查依赖：

```bash
pkg-config --modversion realsense2
pkg-config --modversion opencv4
```

## 构建

```bash
cd /home/aurora/intel_realsense/d435i
cmake -S . -B build
cmake --build build -j2
```

生成以下可执行文件：

```text
build/detect_2d
build/test1
build/pointcloud
```

## 运行

### 亮斑模式

当前贴纸实际表现为亮斑，默认使用该模式：

```bash
./build/detect_2d --polarity bright --emitter off
```

`--emitter off` 是当前实测效果最好的运行方式。如果关闭投影器后没有足够的环境红外光，可以使用外置 850nm LED，或改为：

```bash
./build/detect_2d --polarity bright --emitter on
```

使用内置投影器时，D435i 的点阵可能增加背景亮点和误检。

### 暗斑模式

如果贴纸边缘表现为暗点：

```bash
./build/detect_2d --polarity dark --emitter off
```

### 保存 IR1 图像

```bash
./build/detect_2d --polarity bright --emitter off --dump-ir /tmp/ir1.png
```

### 无相机自检

```bash
./build/detect_2d --self-test
```

成功时输出：

```text
Self-test passed: detection, confirmation, loss and filtering
```

### 操作

- 图像窗口中按 `q` 或 `Esc` 退出。
- 绿色矩形表示已确认的标记点簇边界框。
- 绿色十字表示平滑后的点簇中心。
- 黄色小圆表示当前帧候选反光点。

## 贴纸布局

标准四点布局使用毫米作为相对单位：

```text
3 mm 主点: (0, 0)
2 mm 点:   (20, 0)
2 mm 点:   (12, 14)
2 mm 点:   (0, 20)
```

示意图：

```text
●────────●
      ●
●
```

算法只比较六条点间距离的相对比例，因此整个图案可以等比缩放和旋转。

3 mm 主点需要比 2 mm 编码点明显更大。默认要求最大连通域面积至少是次大点的 `1.8` 倍。

## 检测流程

```text
启动 D435i IR1
    ↓
高斯模糊
    ↓
亮斑：顶帽滤波
暗斑：黑帽滤波
    ↓
局部对比度和灰度阈值
    ↓
连通域分析
    ↓
面积、长宽比和填充率过滤
    ↓
按 50 像素距离聚为点簇
    ↓
枚举四点组合
    ↓
匹配标准四点距离比例
    ↓
计算置信度
    ↓
连续三帧确认
    ↓
输出中心、边界框和状态
```

### 黑帽滤波

暗斑模式下使用：

```text
BlackHat = Closing(IR) - IR
```

该方法突出比局部背景更暗的小区域。

### 顶帽滤波

亮斑模式下使用：

```text
TopHat = IR - Opening(IR)
```

该方法突出比局部背景更亮的小区域。

### 四点形状匹配

对任意四点计算六条两两距离，按从大到小排序并除以最长距离：

```text
d1 / dmax, d2 / dmax, ..., d6 / dmax
```

这组比例不受整体缩放和旋转影响。候选比例与标准布局比例的平均误差必须小于 `pattern-tolerance`。

### 连续帧跟踪

- 默认连续 `3` 帧检测到同一位置附近的目标后才输出 `found=true`。
- 相邻帧中心距离不能超过 `tracking_jump_limit`，默认为 `80` 像素。
- 目标短暂丢失后保持状态，连续丢失 `5` 帧后输出 `found=false`。
- 确认后的中心坐标使用 EMA 平滑。

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--emitter on\|off` | `off` | 开启或关闭 D435i 红外投影器 |
| `--polarity dark\|bright` | `bright` | 检测暗斑或亮斑 |
| `--exposure VALUE` | 不修改 | 设置手动 IR 曝光并关闭自动曝光 |
| `--gain VALUE` | 不修改 | 设置 IR 增益并关闭自动曝光 |
| `--auto-exposure on\|off` | 不修改 | 开启或关闭自动 IR 曝光 |
| `--local-threshold` | `8` | 顶帽/黑帽局部对比度阈值 |
| `--min-peak` | `80` | 亮斑模式最小灰度值 |
| `--max-dark-peak` | `215` | 暗斑模式最大灰度值 |
| `--min-area` | `3` | 单个连通域最小面积 |
| `--max-area` | `80` | 单个连通域最大面积 |
| `--cluster-radius` | `50` | 点簇中相邻候选点的最大距离 |
| `--min-blobs` | `4` | 匹配前点簇最少点数 |
| `--max-blobs` | `10` | 匹配前点簇最多点数 |
| `--pattern-tolerance` | `0.15` | 四点形状平均误差上限 |
| `--min-confidence` | `0.70` | 最低匹配置信度 |
| `--confirm-frames` | `3` | 确认目标所需连续帧数 |
| `--lost-frames` | `20` | 取消目标所需连续丢失帧数 |
| `--print-interval-ms` | `200` | 控制台输出周期 |

查看完整帮助：

```bash
./build/detect_2d --help
```

## 输出格式

控制台会在目标状态变化或达到输出周期时打印：

```text
timestamp_ms=... found=true center_u=408.30 center_v=310.58 \
bbox_x=399 bbox_y=284 bbox_w=25 bbox_h=40 blob_count=4 confidence=0.67
```

字段说明：

| 字段 | 含义 |
| --- | --- |
| `timestamp_ms` | RealSense 帧时间戳 |
| `found` | 连续帧确认后的目标状态 |
| `center_u` | `Infrared 1` 坐标系中的中心横坐标 |
| `center_v` | `Infrared 1` 坐标系中的中心纵坐标 |
| `bbox_x/y/w/h` | 四点边界框 |
| `blob_count` | 参与匹配的候选点数量 |
| `confidence` | 匹配置信度 |

所有二维坐标均为 `Infrared 1` 原始像素坐标，不映射到彩色图像。

## 参数调优

### 真实目标漏检

依次尝试：

```bash
./build/detect_2d \
  --polarity bright \
  --emitter off \
  --local-threshold 5 \
  --min-peak 60
```

如果四点被拆成多个簇，可增大聚类半径：

```bash
--cluster-radius 55
```

### 背景误检较多

依次尝试：

```bash
--min-confidence 0.55
--pattern-tolerance 0.12
```

暗斑模式还可以降低最大灰度值：

```bash
--polarity dark --max-dark-peak 205
```

### 目标中心抖动

增加连续确认帧数并减小平滑系数：

```bash
--confirm-frames 5 --lost-frames 8
```

## 当前测试结果

当前四点布局 `(0,0)、(20,0)、(12,14)、(0,20)` 的测试状态：

- 亮斑合成图像自检通过。
- 暗斑合成图像自检通过。
- 四点连续帧确认和丢失逻辑通过。
- 真实新布局亮斑在静态帧中成功检出：中心约 `(388.8, 323.0)`，边界框约 `42×42`，置信度约 `0.802`。
- 实时测试连续三帧后成功确认，稳定输出阶段中心约 `(429.0, 242.2)`，边界框约 `41×44`，置信度约 `0.80`。
- 目标大幅移动或离开连续跟踪范围后会重新搜索；为获得持续结果，测试时应保持目标位于相机视野内并避免快速跳动。

内置投影器开启时，D435i 点阵会增加背景候选点，稳定性低于关闭投影器的模式。

## 注意事项

- 2 mm 和 3 mm 贴纸尺寸较小，建议距离保持在 `0.5 m` 以内。
- 白色表面过曝时，反光贴可能表现为暗点，应改用 `--polarity dark`。
- 暗色表面中的反光贴通常表现为亮点，应使用 `--polarity bright`。
- 四点必须保持固定的非对称布局。
- 输出边界框只包围贴纸点簇，不包围完整物体。
- 使用外置红外照明时，请避免直射眼睛，并使用符合安全要求的 LED 光源。
