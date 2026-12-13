# D435i 六棱柱红外目标 6D 位姿

本工程使用 Intel RealSense D435i 的 `Infrared 1` 图像检测六棱柱
表面上的反光贴纸，并输出棱柱几何中心相对 IR1 相机坐标系的
XYZ 位置和 `qx, qy, qz, qw` 四元数。

目标布局为 A/B/C 三个固定可见面，每面 6 个 3 mm 反光点。程序不使用
逐点深度，而是通过多面 2D-3D 对应和 PnP 求解米制位姿。

## 坐标定义

- 原点：六棱柱几何中心
- `+X`：沿棱柱长轴向右
- `+Y`：向下
- `+Z`：向前，即 IR1 光轴方向
- A 面在参考姿态下朝向相机，外法线为 `-Z`
- B/C 面相对 A 面分别绕 `+X` 旋转 `+60°/-60°`

`R,t` 表示目标坐标系到 IR1 相机坐标系的变换：

```text
P_camera = R * P_object + t
```

## 目标点模型

六边形对边距离为 43 mm，面中心到轴线的距离为：

```text
a = 21.5 mm
```

代码按以下面内坐标解析生成三维点，不依赖四舍五入后的手写小数。

| 点 | A 面 `(r,s)` mm | B 面 `(r,s)` mm | C 面 `(r,s)` mm |
|---|---:|---:|---:|
| 1 | `(30, -7)` | `(30, 7)` | `(31, 0)` |
| 2 | `(27, 7)` | `(25, -7)` | `(19, -8)` |
| 3 | `(12, 8)` | `(11, 0)` | `(14, 8)` |
| 4 | `(2, -8)` | `(-4, 8)` | `(-1, -8)` |
| 5 | `(-16, 7)` | `(-20, -8)` | `(-17, 7)` |
| 6 | `(-29, -1)` | `(-30, 2)` | `(-30, -2)` |

其中 `r` 沿棱柱轴 `X`，`s` 沿面的宽度方向。三维点由下式生成：

```text
X = r
Y = 21.5 sin(phi) + s cos(phi)
Z = -21.5 cos(phi) + s sin(phi)
```

A/B/C 分别使用 `phi = 0°/+60°/-60°`。

## 依赖

- CMake 3.16+
- C++17
- Intel RealSense SDK 2
- OpenCV 4，包含 `calib3d` 和 `video`

检查依赖：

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

生成：

```text
build/detect_6d
build/detect_3d      # detect_6d 的兼容名称
build/test1
build/pointcloud
```

## 运行

```bash
./build/detect_6d --emitter off --polarity bright
```

当前反光贴纸的推荐配置是关闭 IR 发射器。光线不足时可以使用外置
850 nm 光源，或尝试 `--emitter on` 并重新调整曝光。

针对当前高亮反光点的实测推荐组合：

```bash
./build/detect_6d \
  --emitter off \
  --polarity bright \
  --exposure 12000 \
  --gain 32 \
  --auto-exposure off \
  --local-threshold 15 \
  --min-peak 100 \
  --min-area 25 \
  --cluster-radius 45
```

只运行算法、不创建 OpenCV 窗口：

```bash
./build/detect_6d --no-gui --emitter off --polarity bright
```

无界面模式下仍会读取相机并输出全部位姿字段。程序始终丢弃排队旧帧，
只处理当前最新的一帧，避免处理速度不足时延迟持续累积。

机械臂运动场景推荐使用 848×480：

```bash
./build/detect_6d \
  --no-gui \
  --ir-profile 848x480@60 \
  --exposure 8000 \
  --gain 48 \
  --auto-exposure off
```

未指定 `--ir-profile` 时默认使用 `848×480@60`。需要更高精度时可显式
使用 `1280x720@30`；需要 90 FPS 时使用：

```bash
./build/detect_6d \
  --no-gui \
  --ir-profile 640x360@90 \
  --exposure 4000 \
  --gain 64 \
  --auto-exposure off
```

带窗口运行时可以限制界面刷新率而不限制算法：

```bash
./build/detect_6d \
  --ir-profile 848x480@60 \
  --display-fps 30
```

当前 D435i 实机测量：

| IR profile | 实际处理 FPS | 检测耗时 | 6D 跟踪耗时 | 典型 RMSE |
|---|---:|---:|---:|---:|
| 1280×720@30 | 30 | 5–9 ms | 0.3–0.6 ms | 0.7–1.2 px |
| 848×480@60 | 60 | 1.5–3 ms | 0.2–0.5 ms | 0.6–0.9 px |
| 640×360@90 | 90 | 1–1.3 ms | 0.2 ms | 0.5–0.7 px |

640×360@90 需要较短曝光补偿亮度；高精度优先使用 1280×720@30，
机械臂常规运行建议 848×480@60。

窗口操作：

- `q` 或 `Esc`：退出
- 黄色小圆：候选反光点
- 绿色圆和 `A1`～`C6`：PnP 内点及其对应目标点
- 红/绿/蓝线：目标坐标系三轴
- 顶部状态：可见面、匹配点、内点数和重投影误差

### 保存 IR1 图像

```bash
./build/detect_6d \
  --dump-ir /tmp/ir1.png \
  --emitter off
```

### 无相机自检

```bash
./build/detect_6d --self-test
```

自检覆盖：

- 多面反光点检测
- A/C 双面初始化和 6D PnP
- 单面 IPPE 跟踪
- 四元数归一化
- 无效帧拒绝

## 输出

终端按周期输出一行 `key=value` 数据：

```text
timestamp_ms=... pose_valid=true locked=true faces=AC matched=9 inliers=7 \
clusters=7 detect_ms=2.5 pose_ms=0.3 total_ms=3.0 fps=59.9 \
reproj_rmse_px=1.01 max_reproj_px=1.95 \
x_m=0.121 y_m=-0.014 z_m=0.446 \
qx=0.109 qy=0.272 qz=-0.061 qw=0.954
```

字段说明：

| 字段 | 含义 |
|---|---|
| `pose_valid` | 当前帧是否得到有效 6D 位姿 |
| `locked` | 是否已完成初始化并处于跟踪状态 |
| `detect_ms` | 反光点检测和聚类耗时 |
| `pose_ms` | 6D 关联、PnP 和跟踪耗时 |
| `total_ms` | 当前帧检测、位姿、绘制和窗口处理总耗时 |
| `fps` | 最近一个输出窗口内实际处理的相机帧率 |
| `faces` | 当前内点来自哪些面，例如 `AC` |
| `matched` | 当前关联的 2D-3D 点数量 |
| `inliers` | PnP 内点数量 |
| `reproj_rmse_px` | 内点平均重投影 RMS |
| `x_m/y_m/z_m` | 棱柱几何中心在 IR1 坐标系中的位置 |
| `qx/qy/qz/qw` | 目标到 IR1 的四元数，规范化且 `qw>=0` |

`pose_valid=false` 时仍会输出最后一帧位姿用于调试，但该 XYZ/四元数
不代表当前帧有效测量。

## 检测和位姿流程

```text
IR1 1280x720@30
    ↓
GaussianBlur + TopHat
    ↓
连通域、面积、形状和对比度过滤
    ↓
自适应点聚类和最多 18 个候选点
    ↓
A/B/C 三面 6/5/4 点模板假设
    ↓
距离签名 + 单应重投影验证
    ↓
单面候选位姿反投影，收集其他面的点
    ↓
多面 solvePnPRansac + LM
    ↓
2D Kalman 逐点预测和一对一关联
    ↓
双面/三面 RANSAC，单面 IPPE
    ↓
XYZ + 四元数
```

### 初始化和跟踪策略

- 初始化至少需要两个面的证据。
- 主面通常需要 5～6 个点，第二面可以只有 1～4 个点。
- 最终 PnP 至少需要 7 个内点，并且必须来自至少两个面。
- 初始化位姿需要连续两帧互相一致后才会锁定。
- 锁定后优先用上一帧位姿和逐点 Kalman 预测关联反光点。
- 两面及以上使用 `SOLVEPNP_EPNP` RANSAC；仅单面时使用
  `SOLVEPNP_IPPE`，并排除相机后方解，再按上一帧连续性选解。
- LM 精化后要求平均重投影不超过 2 px、最大误差不超过 4 px。
- 当前帧失败时输出 `pose_valid=false`；连续丢失 5 帧后清除锁定。

## 命令行参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--emitter on\|off` | `off` | D435i IR 发射器 |
| `--polarity dark\|bright` | `bright` | 反光点的亮/暗极性 |
| `--exposure VALUE` | 不修改 | 手动 IR 曝光 |
| `--gain VALUE` | 不修改 | IR 增益 |
| `--auto-exposure on\|off` | 不修改 | IR 自动曝光 |
| `--local-threshold` | `15` | TopHat/BlackHat 对比度阈值 |
| `--min-peak` | `100` | 亮斑最低灰度 |
| `--rescue-min-peak` | `80` | 高置信目标附近补点时的低灰度阈值 |
| `--max-dark-peak` | `215` | 暗斑最高灰度 |
| `--min-area` | `25` | 1280×720 下最小连通域面积 |
| `--max-area` | `200` | 1280×720 下最大连通域面积 |
| `--rescue-max-area` | `600` | 目标附近散焦/低反射点允许的最大面积 |
| `--cluster-radius` | `45` | 1280×720 下候选点聚类距离 |
| `--min-blobs` | `4` | 最小候选点数 |
| `--max-blobs` | `18` | 每个点簇参与初始化的最大点数 |
| `--pattern-tolerance` | `0.10` | 面模板距离签名容差 |
| `--pose-reproj-error` | `2.0` | PnP 内点阈值，单位像素 |
| `--pose-tracking-gate-px` | `12.0` | 跟踪关联基础门限 |
| `--pose-smoothing-alpha` | `0.35` | 平移 EMA 和四元数 SLERP 系数 |
| `--confirm-frames` | `2` | 初始位姿连续确认帧数 |
| `--lost-frames` | `5` | 清除锁定状态所需丢失帧数 |
| `--print-interval-ms` | `200` | 终端输出周期 |
| `--no-gui` | 关闭 | 不创建窗口，仅终端运行 |
| `--ir-profile` | `848x480@60` | 指定 `WIDTHxHEIGHT@FPS` |
| `--display-fps` | `30` | 窗口最大刷新率，算法仍处理所有最新帧 |
| `--dump-ir PATH` | 空 | 保存一帧 IR 后退出 |
| `--self-test` | 关闭 | 无相机自检 |

查看完整帮助：

```bash
./build/detect_6d --help
```

## 调整建议

- 如果点数量明显不足，优先将曝光调整到贴纸高亮但不大面积饱和。
- 如果背景误检严重，提高 `--min-peak`、`--min-area` 或
  `--local-threshold`。
- 如果目标附近点没有进入同一个点簇，可适当增大
  `--cluster-radius`；如果不同物体被粘连，则降低该值。
- 快速运动时仍丢点，可以提高 `--pose-tracking-gate-px`，但过大会
  增加相邻点误关联风险。
- 程序会根据逐点图像速度在 `1～3` 倍基础门限内自动扩大关联范围，
  并用上一帧平移/旋转速度预测下一帧位姿。
- 姿态抖动明显时可降低 `--pose-smoothing-alpha`；需要更低延迟时可
  提高到接近 `1`。

## 算法参考

遮挡优先假设、候选互斥、逐点运动预测和四元数平滑部分参考了：

- `stytim/RealSense-ToolTracker`，MIT License
- `andreaskeller96/HoloLens2-IRTracking`，MIT License
- A. Martin-Gomez et al., “STTAR: Surgical Tool Tracking using
  Off-the-Shelf Augmented Reality Head-Mounted Displays”

当前实现针对六棱柱多面反光贴纸和 2D PnP 重新实现，没有引入其球形
标记和逐点深度依赖。
