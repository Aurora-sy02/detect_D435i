# D435i 六棱柱 ArUco 6D 位姿

本分支使用 D435i 的 `Infrared 1` 图像检测六棱柱 A/C 面上的两个
ArUco 标签，并输出棱柱几何中心相对 IR1 相机坐标系的 XYZ 位置和
`qx, qy, qz, qw` 四元数。

该分支不再使用反光贴纸。反光点基线保留在 `detect_6d` 分支，便于在
相同相机和机械臂条件下分别比较两个方案。

## 固定目标定义

- 字典：`DICT_4X4_50`
- 黑色方框边长：`7.5 mm`
- ID 0：A 面中心
- ID 2：C 面中心
- 不使用反光点、深度、IR2、RGB 或 IMU

这些目标参数直接写入程序，不通过命令行切换。

### 标签安装

从对应面外侧正看：

- 标签中心位于面的几何中心
- 标签水平轴沿棱柱 `+X`
- 标签上边朝上，不能任意旋转 90° 后仍使用同一角点映射

棱柱坐标：

```text
A 面中心 = (0, 0, -21.5) mm
C 面中心 = (0, -18.62, -10.75) mm
```

7.5 mm 是黑色方框边长，白边不计入标定尺寸。白边建议至少保留
1.5 mm，推荐 2～3 mm。

### 坐标定义

- 原点：六棱柱几何中心
- `+X`：沿棱柱长轴向右
- `+Y`：向下
- `+Z`：向前，即 IR1 光轴方向

`R,t` 表示目标坐标系到 IR1 相机坐标系的变换：

```text
P_camera = R * P_object + t
```

## 依赖

- CMake 3.16+
- C++17
- Intel RealSense SDK 2
- OpenCV 4，包含 `calib3d`、`aruco` 和 `highgui`

检查 OpenCV 是否包含 ArUco：

```bash
pkg-config --libs opencv4 | grep aruco
```

## 构建

```bash
cd /home/aurora/intel_realsense/d435i
cmake -S . -B build
cmake --build build -j2
```

生成：

```text
build/detect_6d
build/detect_3d      # detect_6d 兼容入口
build/test1
build/pointcloud
```

## 运行

默认 IR1 配置为 `1280×720@30`，适合当前 7.5 mm 小标签。

```bash
./build/detect_6d \
  --emitter off \
  --exposure 2000 \
  --gain 32 \
  --auto-exposure off
```

无界面运行：

```bash
./build/detect_6d \
  --no-gui \
  --emitter off \
  --exposure 2000 \
  --gain 32 \
  --auto-exposure off
```

机械臂运行时可显式切换到 60 FPS：

```bash
./build/detect_6d \
  --no-gui \
  --ir-profile 848x480@60 \
  --emitter off \
  --exposure 8000 \
  --gain 48 \
  --auto-exposure off
```

注意：7.5 mm 标签在 848×480 下模块像素较少，识别距离会明显短于
1280×720；若无法稳定解码，应优先提高标签尺寸。

### 保存 IR1 图像

```bash
./build/detect_6d \
  --dump-ir /tmp/aruco_ir1.png \
  --emitter off
```

### 无相机自检

```bash
./build/detect_6d --self-test
```

自检覆盖：

- `DICT_4X4_50` ID 0/2 解码
- 双标签 8 角点 PnP
- 棱柱中心平移和旋转
- 单标签 IPPE 跟踪
- IR 黑白极性自动反转
- 四元数规范化

## 输出

终端输出示例：

```text
timestamp_ms=... detect_ms=2.4 pose_ms=0.4 total_ms=3.1 fps=29.9 \
pose_valid=true locked=true tags=2 inverted=false faces=AC \
matched=8 inliers=8 reproj_rmse_px=0.62 max_reproj_px=1.21 \
x_m=0.010 y_m=-0.005 z_m=0.300 \
qx=... qy=... qz=... qw=...
```

字段说明：

| 字段 | 含义 |
|---|---|
| `tags` | 当前帧检测到的配置 ID 数量 |
| `inverted` | 本帧是否通过反转 IR 极性完成解码 |
| `faces` | 有效标签对应的面 |
| `matched` | 使用标签角点数，双标签为 8 |
| `inliers` | PnP 内点角点数 |
| `reproj_rmse_px` | 内点平均重投影 RMS |
| `x_m/y_m/z_m` | 棱柱几何中心在 IR1 坐标系中的位置 |
| `qx/qy/qz/qw` | 目标到 IR1 的四元数 |

## 命令行参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--emitter on\|off` | `off` | D435i IR 发射器 |
| `--exposure VALUE` | 不修改 | 手动 IR 曝光 |
| `--gain VALUE` | 不修改 | IR 增益 |
| `--auto-exposure on\|off` | 不修改 | IR 自动曝光 |
| `--ir-profile WxH@F` | `1280x720@30` | IR1 分辨率和帧率 |
| `--display-fps VALUE` | `30` | 窗口最大刷新率 |
| `--print-interval-ms VALUE` | `200` | 终端输出周期 |
| `--no-gui` | 关闭 | 不创建窗口 |
| `--dump-ir PATH` | 空 | 保存一帧 IR 后退出 |
| `--self-test` | 关闭 | 无相机自检 |

## 位姿策略与限制

- 优先使用 ID 0 和 ID 2 同时完成双标签初始化。
- 当前 7.5 mm 标签较小，允许单个已确认 ID 通过 IPPE 和面法线可见性
  约束初始化；单标签模式的深度和旋转稳定性低于双标签。
- 两个标签同时可见时使用 8 角点 `solvePnPRansac + LM`。
- 锁定后单标签可见时使用 `SOLVEPNP_IPPE`，结合上一帧在双解中选择。
- 连续丢失 5 帧后解除锁定。
- 7.5 mm 在 0.4～0.5 m 下像素尺寸较小，深度和旋转精度会明显下降。
- 近距离测试建议从 0.25～0.35 m 开始。
- 如果标签解码不稳定，优先扩大标签到 12～15 mm，而不是继续降低
  ArUco 检测阈值。
- 当 OpenCV 只能稳定读出一个 ID 时，终端 `ids=` 会列出原始解码 ID，
  `faces=` 显示最终参与位姿的面。
