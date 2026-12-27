# 🎥 相机标定系统

通过棋盘格标定图片自动标定相机的内参和畸变系数，支持针孔相机与鱼眼相机两种模式。

## 📁 项目结构

```
相机标定/
├── data/                     # 标定图片（默认输入目录）
├── output/                   # 标定结果（默认输出目录）
├── runs/                     # UI 每次运行独立保存的图片与结果
├── ui/                       # PySide6 采集与标定向导
├── src/
│   ├── calibration.py        # 针孔模型标定
│   ├── fisheye_calibration.py# 鱼眼模型标定
│   ├── stereo_calibration.py # 双目外参与极线校正
│   ├── pipeline.py           # CLI 与 UI 共用的统一流水线
│   ├── utils.py              # 图片加载、角点检测、数据校验
│   └── visualize.py          # 结果可视化与报告
├── tests/                    # 合成数据自动化测试
├── take_photos.py            # 摄像头拍摄脚本
├── requirements.txt          # 运行依赖
├── requirements-dev.txt      # 测试依赖
├── calibration_config.json   # 棋盘格、相机设备与采集参数
├── run.sh                    # Linux 向导启动脚本
├── README.md
└── main.py                   # 主程序入口
```

## 🛠️ 安装

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

运行测试还需要：

```bash
pip install -r requirements-dev.txt
```

需要 OpenCV 4.8 或更高版本。

## 🚀 使用

### 图形向导（推荐）

```bash
./run.sh
```

选择针孔单目、鱼眼单目、针孔双目或鱼眼双目后，程序实时预览并自动检测棋盘格。用户移动相机/棋盘格；检测稳定、清晰且姿态有变化时自动抓拍。采集达标后自动调用统一流水线标定并显示关键误差和结果目录。

每次运行的图片和结果保存在 `runs/<时间戳>/data/` 与 `runs/<时间戳>/output/`。针孔模式以 30 张有效姿态为初始目标；鱼眼至少 10 张并需覆盖四象限。双目需要配置两台相机，并确保棋盘格同时出现在左右视野。质量未通过时保留图片并继续采集，每轮增加 10 张，单次运行最多 100 张。

当前示例配置默认单目设备为 `video0`，双目设备留空。接入双目硬件后，在 `calibration_config.json` 设置 `stereo_left_device` 和 `stereo_right_device`；设备可以是 `/dev/videoN`，也可以是稳定的 `/dev/v4l/by-path/...` 路径。当前配置请求 1280×720 分辨率，棋盘格内角点为 11×8、格子尺寸为 4.0。

若启动提示依赖缺失，按提示创建 `.venv` 并安装 `requirements.txt`。摄像头打不开时，检查设备连接与当前用户的视频设备访问权限。

### 命令行标定已有图片

针孔单目：

```bash
python main.py --input data --output output/manual
```

鱼眼单目：

```bash
python main.py --model fisheye --input data/fisheye --output output/fisheye_manual
```

双目图片放在包含 `left/` 与 `right/` 子目录的输入目录，左右文件主名必须匹配。添加 `--stereo`，可与 `--model fisheye` 组合。CLI 和 UI 均调用 `src/pipeline.py`。

### 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `pinhole` | `pinhole` 或 `fisheye` |
| `--stereo` | 关闭 | 双目标定，输入目录需包含 `left/`、`right/` 子目录 |
| `--input` | `data/` | 标定图片目录 |
| `--output` | `output/<时间戳>/` | 结果输出目录 |
| `--pattern` | `11 8` | 棋盘格内角点数量（宽 高） |
| `--square-size` | `4.0` | 棋盘格格子尺寸 |

示例：

```bash
python main.py --model fisheye --input data/fisheye --output output/fisheye_camera \
    --pattern 11 8 --square-size 4.0
```

## 📷 两种模型的区别

| 项目 | 针孔模式 | 鱼眼模式 |
|---|---|---|
| 投影模型 | 针孔 + 径向切向畸变 | Kannala-Brandt 鱼眼模型 |
| 畸变系数 | `k1 k2 p1 p2 k3`（5 个） | `k1 k2 k3 k4`（4 个） |
| 适用视场 | 普通镜头、轻度广角 | 超广角、鱼眼，最高约 180° |
| 最少有效图片 | 3 张 | 10 张 |
| 角点检测 | `findChessboardCorners` | `findChessboardCornersSB` 优先，失败回退 |
| 去畸变示例 | 不生成 | 生成 `undistort_sample_fisheye.jpg` |

> 两种模型的畸变系数含义不同，**不能互相套用**。下游程序应先读取 JSON 中的 `model` 和 `distortion_model` 字段。

## 🧾 采集要求

### 针孔模式

- 建议 20~30 张不同角度、不同位置的棋盘格图片
- 棋盘格完整出现在画面中，覆盖中心与四周
- 避免反光、模糊和过曝

### 鱼眼模式

- 至少 10 张有效图片，建议 15 张以上
- 所有有效图片分辨率必须一致
- 棋盘格依次覆盖画面中心、左上、右上、左下、右下和边缘
- 每个象限至少包含 10% 的角点，且至少来自 2 张不同图片
- 每张改变倾斜角度和距离，保证鱼眼畸变参数被充分约束
- 图形向导会实时提示当前缺少的象限，并自动筛除不清晰或重复姿态

程序会在标定前检查图片数量、分辨率一致性和四象限覆盖；不满足要求会直接停止并给出缺失区域。

## 📊 输出结果

### 针孔模式

文件名保持原样：

- `output/calibration_result.json`
- `output/calibration_report.txt`
- `output/calibration_summary.png`
- `output/corners_XX.jpg`

### 鱼眼模式

文件名统一加 `_fisheye` 后缀，不会覆盖针孔结果：

- `output/calibration_result_fisheye.json`
- `output/calibration_report_fisheye.txt`
- `output/calibration_summary_fisheye.png`
- `output/corners_fisheye_XX.jpg`
- `output/undistort_sample_fisheye.jpg`

### 双目模式

针孔结果写入 `stereo_calibration_result.json`、`stereo_calibration_report.txt` 和 `stereo_rectified_sample.jpg`；鱼眼结果使用 `_fisheye` 后缀。结果目录另含 `left/`、`right/` 两个子目录，各自保存完整单目标定产物。双目 JSON 包含左右相机内参、畸变、`R/T/E/F`、校正矩阵 `R1/R2/P1/P2/Q`、基线、RMS 和验收状态；校正示例图左右并排并叠加水平参考线。RMS 超过 1.0 像素仍保存结果供诊断；向导会继续补拍，未达验收标准不会显示成功。

### JSON 主要字段

| 字段 | 说明 |
|---|---|
| `model` | `pinhole` 或 `fisheye` |
| `distortion_model` | `radial_tangential` 或 `kannala_brandt` |
| `camera_matrix` | 3x3 相机内参矩阵 |
| `distortion_coefficients` | 畸变系数数组，长度随模型变化 |
| `reprojection_error` | 全局 RMS 重投影误差（像素） |
| `per_image_errors` | 每张图片的 RMS 重投影误差 |
| `edge_rms_error` | 鱼眼边缘区域 RMS（角点半径大于 70% 半对角线） |
| `undistort_camera_matrix` | 鱼眼去畸变使用的新相机矩阵 |
| `fov_scale` | 鱼眼去畸变视场参数，当前为 1.0 |
| `detection_methods` | 每张有效图片使用的检测方式（`sb` / `classic`） |
| `failed_images` | 未成功检测到棋盘格的图片 |
| `check_cond_disabled` | 鱼眼标定是否因条件数检查失败而关闭了 `CHECK_COND` |
| `acceptance_passed` | 鱼眼是否达到验收标准 |
| `acceptance_criteria` | 鱼眼验收阈值，包括全局 RMS、边缘 RMS 和边缘半径比例 |

鱼眼模式使用 `fov_scale=1.0`，去畸变示例会尽量保留全部视场，四角允许出现黑边。

## ✅ 验证

### 自动化测试

```bash
pytest
```

如果本机 pytest 被第三方插件（例如 ROS 的 launch_testing）干扰，可以禁用自动加载：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest
```

测试使用已知内参和畸变系数合成角点，验证：

- 鱼眼标定能恢复内参，内参相对误差 < 0.1%，RMS < 0.01 像素
- 针孔标定仍可正常运行，JSON 中 `model=pinhole`
- `findChessboardCornersSB` 的结果经过反转后与经典检测顺序一致
- 针孔与鱼眼双目标定能恢复合成数据的已知相对位姿，并生成可用校正映射
- 双目左右图按同名配对，缺失配对会明确报错

### 真实鱼眼验收

真实鱼眼图片只放在本地，不提交到仓库。建议将图片放入 `data/fisheye/`，然后运行：

```bash
python main.py --model fisheye --input data/fisheye
```

通过标准：

- 全局 RMS ≤ 1.0 像素
- 边缘区域 RMS ≤ 1.5 像素
- `undistort_sample_fisheye.jpg` 中画面边缘的直线基本平直

程序会在 `calibration_result_fisheye.json` 中写入 `acceptance_passed`。未达到阈值时会在控制台打印警告，但不会删除已生成的中间结果，便于排查。

> 合成测试只能证明数值链路正确，不能代替真实镜头验收。真实鱼眼图片未通过验收前，不应将鱼眼模式标记为已在实际镜头上可用。
