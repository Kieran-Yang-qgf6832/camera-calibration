# 🎥 相机标定系统

通过棋盘格标定图片自动标定相机的内参和畸变系数，支持针孔相机与鱼眼相机两种模式。

## 📁 项目结构

```
相机标定/
├── data/                     # 标定图片（默认输入目录）
├── output/                   # 标定结果（默认输出目录）
├── src/
│   ├── calibration.py        # 针孔模型标定
│   ├── fisheye_calibration.py# 鱼眼模型标定
│   ├── stereo_calibration.py # 双目外参与极线校正
│   ├── utils.py              # 图片加载、角点检测、数据校验
│   └── visualize.py          # 结果可视化与报告
├── tests/                    # 合成数据自动化测试
├── take_photos.py            # 摄像头拍摄脚本
├── requirements.txt          # 运行依赖
├── requirements-dev.txt      # 测试依赖
├── README.md
└── main.py                   # 主程序入口
```

## 🛠️ 安装

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

运行测试还需要：

```bash
pip install -r requirements-dev.txt
```

需要 OpenCV 4.8 或更高版本。

## 🚀 使用

### 针孔相机（默认）

```bash
python main.py
```

等价于：

```bash
python main.py --model pinhole
```

### 鱼眼相机

```bash
python main.py --model fisheye
```

### 双目相机

输入目录下创建 `left/`、`right/` 两个子目录，左右图像使用相同文件主名（扩展名可以不同），并保证每张棋盘格图像左右同步拍摄：

```text
data/stereo/
├── left/   # 0001.jpg, 0002.jpg, ...
└── right/  # 0001.png, 0002.png, ...
```

运行针孔或鱼眼双目标定：

```bash
python main.py --stereo --input data/stereo --output output/stereo
python main.py --stereo --model fisheye --input data/stereo --output output/stereo_fisheye
```

仅匹配左右均检测到角点的同名图片。针孔至少需要 3 对，鱼眼至少 10 对且左右分别满足四象限覆盖；左右及所有有效图片分辨率须一致。左右相机先分别标定，随后固定内参估计双目外参。

### 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `pinhole` | `pinhole` 或 `fisheye` |
| `--stereo` | 关闭 | 双目标定，输入目录需包含 `left/`、`right/` 子目录 |
| `--input` | `data/` | 标定图片目录 |
| `--output` | `output/` | 结果输出目录 |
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
- `take_photos.py` 启动后会打印上述拍摄提示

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

针孔结果写入 `stereo_calibration_result.json`、`stereo_calibration_report.txt` 和 `stereo_rectified_sample.jpg`；鱼眼结果使用 `_fisheye` 后缀。结果目录另含 `left/`、`right/` 两个子目录，各自保存完整单目标定产物。双目 JSON 包含左右相机内参、畸变、`R/T/E/F`、校正矩阵 `R1/R2/P1/P2/Q`、基线、RMS 和验收状态；校正示例图左右并排并叠加水平参考线。RMS 超过 1.0 像素仍保存结果并发出警告。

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