"""统一标定流水线。

把「针孔 / 鱼眼」× 「单目 / 双目」四种标定收敛到同一个入口：给定图片目录与输出目录，
自动加载图片、检测棋盘格角点、校验数据、执行标定，并输出 JSON、报告与可视化。

命令行（main.py）和图形界面（ui/）都调用 :func:`run`，因此两条入口的行为完全一致。
"""
import os
from dataclasses import dataclass, field

import cv2

from calibration import CameraCalibrator
from fisheye_calibration import FisheyeCalibrator
from stereo_calibration import StereoCalibrator
from utils import (
    load_images_with_paths,
    load_stereo_pairs,
    find_chessboard_corners,
    ensure_output_dir,
    check_image_shapes,
    check_quadrant_coverage,
    select_peripheral_image
)
from visualize import (
    draw_chessboard_corners,
    visualize_calibration_result,
    create_calibration_report
)


MODELS = ('pinhole', 'fisheye')
MODEL_LABELS = {'pinhole': '针孔', 'fisheye': '鱼眼'}


def model_suffix(model):
    """返回模型对应的输出文件名后缀"""
    return '' if model == 'pinhole' else '_fisheye'


def min_images(model):
    """返回该模型标定所需的最少有效图片数"""
    return FisheyeCalibrator.min_images if model == 'fisheye' else 3


def calibrator_class(model):
    """返回模型对应的单目标定器类"""
    return FisheyeCalibrator if model == 'fisheye' else CameraCalibrator


@dataclass
class CalibrationConfig:
    """一次标定的全部输入参数"""

    model: str = 'pinhole'
    stereo: bool = False
    input_dir: str = ''
    output_dir: str = ''
    pattern_size: tuple = (11, 8)
    square_size: float = 4.0

    def validate(self):
        """校验参数，返回错误信息；参数合法时返回 None"""
        if self.model not in MODELS:
            return f"不支持的相机模型: {self.model}"
        if not self.input_dir or not os.path.isdir(self.input_dir):
            return f"输入目录不存在: {self.input_dir}"
        if not self.output_dir:
            return "未指定输出目录"
        width, height = self.pattern_size
        if width < 2 or height < 2:
            return f"棋盘格内角点数量非法: {width}x{height}"
        if self.square_size <= 0:
            return f"格子尺寸必须为正数: {self.square_size}"
        return None

    @property
    def label(self):
        """人类可读的模式名称，例如「鱼眼双目」"""
        return f"{MODEL_LABELS[self.model]}{'双目' if self.stereo else '单目'}"


@dataclass
class CalibrationOutcome:
    """流水线执行结果，供 CLI 与 UI 共用"""

    success: bool
    message: str
    output_dir: str
    config: CalibrationConfig
    files: list = field(default_factory=list)
    camera: dict = None
    left: dict = None
    right: dict = None
    stereo: dict = None
    calibrators: dict = field(default_factory=dict)
    stereo_calibrator: object = None
    acceptance_passed: bool = True
    metrics: dict = field(default_factory=dict)


def _fail(config, message, log):
    log(f"❌ {message}")
    return CalibrationOutcome(False, message, config.output_dir, config)


def _readable(path):
    """把路径转成字符串，失败时返回空字符串"""
    return str(path) if path else ''


def _failed_image_names(image_paths, valid_ids):
    """返回未成功检测的图片文件名"""
    valid_set = set(valid_ids)
    return [
        image_paths[index].name
        for index in range(len(image_paths))
        if index not in valid_set
    ]


def _report_quadrant_coverage(all_corners, image_shape, log):
    """打印四象限覆盖情况，返回是否通过"""
    coverage = check_quadrant_coverage(all_corners, image_shape)

    log("🧭 四象限覆盖检查:")
    for quadrant in coverage['quadrants']:
        log(
            f"  {'✓' if quadrant['passed'] else '✗'} {quadrant['name']}: "
            f"{quadrant['points']} 个点 ({quadrant['ratio']:.1%}), "
            f"{quadrant['images']} 张图"
        )
    log(
        f"📌 门槛: 每象限至少 {coverage['min_ratio']:.0%} 角点、"
        f"至少 {coverage['min_images']} 张图"
    )
    return coverage['passed']


def _validate_fisheye_dataset(images, all_corners, all_ids, log):
    """校验鱼眼数据集的分辨率与四象限覆盖"""
    valid_shapes = [images[index].shape for index in all_ids]
    shapes_consistent, unique_shapes = check_image_shapes(valid_shapes)

    if not shapes_consistent:
        log("❌ 错误: 鱼眼标定要求所有有效图片分辨率一致")
        log(f"💡 当前分辨率: {unique_shapes}")
        return False

    if not _report_quadrant_coverage(all_corners, valid_shapes[0], log):
        log("❌ 错误: 四象限覆盖不足，请补拍缺失区域后重试")
        return False

    return True


def _build_mono_calibrator(config, images, image_paths, all_ids, all_corners, methods, log):
    """构建并执行单目标定，失败时返回 None"""
    model = config.model
    calibrator = calibrator_class(model)(config.pattern_size, config.square_size)

    for image_id, corners in zip(all_ids, all_corners):
        calibrator.add_corners(corners, images[image_id].shape)

    calibrator.failed_images = _failed_image_names(image_paths, all_ids)
    if model == 'fisheye':
        calibrator.detection_methods = [
            {'image': image_paths[image_id].name, 'method': method}
            for image_id, method in zip(all_ids, methods)
        ]

    if not calibrator.calibrate():
        log("❌ 标定失败，请检查图片质量")
        return None
    return calibrator


def _save_undistort_sample(calibrator, image_paths, all_ids, all_corners, output_dir, log, only_fisheye=True):
    """保存一张最靠近画面边缘的去畸变示例图"""
    selected_index = select_peripheral_image(all_corners, calibrator.image_shape)
    selected_image_id = all_ids[selected_index]

    color_image = cv2.imread(_readable(image_paths[selected_image_id]), cv2.IMREAD_COLOR)
    if color_image is None:
        log("⚠️ 无法读取彩色示例图，跳过去畸变示例输出")
        return None

    log(f"🖼️ 去畸变示例图: {image_paths[selected_image_id].name}")
    undistorted = calibrator.undistort_image(color_image)
    output_path = os.path.join(output_dir, 'undistort_sample_fisheye.jpg')
    if not cv2.imwrite(output_path, undistorted):
        log(f"⚠️ 保存失败: {output_path}")
        return None

    log(f"  ✓ 保存: {output_path}")
    return output_path


def _save_mono_outputs(calibrator, images, image_paths, all_corners, methods, output_dir, config, log):
    """输出单目标定的全部产物，返回写出的文件列表"""
    model = config.model
    suffix = model_suffix(model)
    files = []

    if model == 'fisheye':
        calibrator.detection_methods = [
            {'image': path.name, 'method': method}
            for path, method in zip(image_paths, methods)
        ]
        calibrator.compute_undistort_matrix()
        sample = _save_undistort_sample(
            calibrator,
            image_paths,
            list(range(len(images))),
            all_corners,
            output_dir,
            log
        )
        if sample:
            files.append(sample)

    calibrator.print_calibration_result()

    json_path = os.path.join(output_dir, f'calibration_result{suffix}.json')
    if calibrator.save_result(json_path):
        files.append(json_path)

    draw_chessboard_corners(images, all_corners, output_dir, calibrator.pattern_size, suffix)
    visualize_calibration_result(calibrator, images, all_corners, output_dir, suffix)
    create_calibration_report(calibrator, all_corners, output_dir, suffix)

    files.append(os.path.join(output_dir, f'calibration_summary{suffix}.png'))
    files.append(os.path.join(output_dir, f'calibration_report{suffix}.txt'))
    return files


def _run_monocular(config, log):
    """执行单目标定"""
    model = config.model
    minimum = min_images(model)

    log("📥 步骤 1/6: 加载标定图片")
    images, image_paths = load_images_with_paths(config.input_dir)
    if not images:
        return _fail(config, "没有找到可读取的图片，请检查输入目录", log)
    if len(images) < minimum:
        return _fail(
            config,
            f"图片数量不足: 当前 {len(images)} 张，{MODEL_LABELS[model]}单目至少需要 {minimum} 张",
            log
        )

    log("📥 步骤 2/6: 检测棋盘格角点")
    if model == 'fisheye':
        all_corners, all_ids, methods = find_chessboard_corners(
            images, config.pattern_size, method='fisheye', return_meta=True
        )
    else:
        all_corners, all_ids = find_chessboard_corners(images, config.pattern_size)
        methods = ['classic'] * len(all_ids)

    if not all_corners:
        return _fail(config, "没有检测到任何棋盘格，请确认棋盘格内角点数量与拍摄质量", log)

    log("📥 步骤 3/6: 校验数据集")
    if model == 'fisheye' and not _validate_fisheye_dataset(images, all_corners, all_ids, log):
        return _fail(config, "鱼眼数据集不满足要求", log)

    log("📥 步骤 4/6: 执行标定计算")
    calibrator = _build_mono_calibrator(
        config, images, image_paths, all_ids, all_corners, methods, log
    )
    if calibrator is None:
        return _fail(config, "单目标定计算失败", log)

    log("📥 步骤 5/6: 输出结果")
    ensure_output_dir(config.output_dir)
    valid_images = [images[index] for index in all_ids]
    valid_paths = [image_paths[index] for index in all_ids]
    files = _save_mono_outputs(
        calibrator, valid_images, valid_paths, all_corners, methods, config.output_dir, config, log
    )

    log("📥 步骤 6/6: 完成")
    message = f"{config.label}标定完成，结果已保存到 {config.output_dir}"
    return CalibrationOutcome(
        True,
        message,
        config.output_dir,
        config,
        files=files,
        camera=calibrator.get_calibration_result(),
        calibrators={'camera': calibrator},
        acceptance_passed=(
            calibrator.acceptance_passed() if model == 'fisheye' else True
        ),
        metrics={
            'reprojection_error': calibrator.reprojection_error,
            'edge_rms_error': getattr(calibrator, 'edge_rms_error', None),
            'num_images': len(all_corners),
        }
    )


def _run_stereo(config, log):
    """执行左右单目标定、双目标定与样例校正"""
    model = config.model
    detector_method = 'fisheye' if model == 'fisheye' else 'classic'
    minimum = min_images(model)

    log("📥 步骤 1/7: 读取左右配对图片")
    try:
        left_images, left_paths, right_images, right_paths = load_stereo_pairs(config.input_dir)
    except (OSError, ValueError) as error:
        return _fail(config, f"双目图片配对失败: {error}", log)
    if not left_images:
        return _fail(config, "双目输入目录中没有可读取的配对图片", log)

    log("📥 步骤 2/7: 校验左右分辨率")
    shapes_consistent, unique_shapes = check_image_shapes(
        [image.shape for image in left_images + right_images]
    )
    if not shapes_consistent:
        return _fail(config, f"双目要求左右所有图片分辨率一致，当前分辨率: {unique_shapes}", log)

    log("📥 步骤 3/7: 检测左右角点")
    left_corners, left_ids, left_methods = find_chessboard_corners(
        left_images, config.pattern_size, method=detector_method, return_meta=True
    )
    right_corners, right_ids, right_methods = find_chessboard_corners(
        right_images, config.pattern_size, method=detector_method, return_meta=True
    )
    left_corner_by_id = dict(zip(left_ids, left_corners))
    right_corner_by_id = dict(zip(right_ids, right_corners))
    valid_ids = sorted(left_corner_by_id.keys() & right_corner_by_id.keys())
    if len(valid_ids) < minimum:
        return _fail(
            config,
            f"双侧均检测到角点的配对不足: {len(valid_ids)}，至少需要 {minimum} 对",
            log
        )

    valid_left_corners = [left_corner_by_id[index] for index in valid_ids]
    valid_right_corners = [right_corner_by_id[index] for index in valid_ids]
    valid_left_images = [left_images[index] for index in valid_ids]
    valid_right_images = [right_images[index] for index in valid_ids]
    valid_left_paths = [left_paths[index] for index in valid_ids]
    valid_right_paths = [right_paths[index] for index in valid_ids]
    left_method_by_id = dict(zip(left_ids, left_methods))
    right_method_by_id = dict(zip(right_ids, right_methods))
    valid_left_methods = [left_method_by_id[index] for index in valid_ids]
    valid_right_methods = [right_method_by_id[index] for index in valid_ids]

    log("📥 步骤 4/7: 校验鱼眼覆盖")
    if model == 'fisheye':
        ids = list(range(len(valid_ids)))
        if not _validate_fisheye_dataset(valid_left_images, valid_left_corners, ids, log):
            return _fail(config, "左相机鱼眼数据覆盖不满足要求", log)
        if not _validate_fisheye_dataset(valid_right_images, valid_right_corners, ids, log):
            return _fail(config, "右相机鱼眼数据覆盖不满足要求", log)

    log("📥 步骤 5/7: 左右相机分别标定")
    left_calibrator = _build_mono_calibrator(
        config, valid_left_images, valid_left_paths, list(range(len(valid_left_images))),
        valid_left_corners, valid_left_methods, log
    )
    right_calibrator = _build_mono_calibrator(
        config, valid_right_images, valid_right_paths, list(range(len(valid_right_images))),
        valid_right_corners, valid_right_methods, log
    )
    if left_calibrator is None or right_calibrator is None:
        return _fail(config, "至少一侧单目标定失败", log)

    left_calibrator.failed_images = [
        left_paths[index].name for index in range(len(left_paths)) if index not in valid_ids
    ]
    right_calibrator.failed_images = [
        right_paths[index].name for index in range(len(right_paths)) if index not in valid_ids
    ]

    ensure_output_dir(config.output_dir)
    left_output = ensure_output_dir(os.path.join(config.output_dir, 'left'))
    right_output = ensure_output_dir(os.path.join(config.output_dir, 'right'))
    files = _save_mono_outputs(
        left_calibrator, valid_left_images, valid_left_paths, valid_left_corners,
        valid_left_methods, left_output, config, log
    )
    files += _save_mono_outputs(
        right_calibrator, valid_right_images, valid_right_paths, valid_right_corners,
        valid_right_methods, right_output, config, log
    )

    log("📥 步骤 6/7: 估计双目外参与极线校正")
    stereo = StereoCalibrator(left_calibrator, right_calibrator)
    if not stereo.calibrate():
        return _fail(config, "双目外参标定失败", log)

    suffix = model_suffix(model)
    result_path = os.path.join(config.output_dir, f'stereo_calibration_result{suffix}.json')
    report_path = os.path.join(config.output_dir, f'stereo_calibration_report{suffix}.txt')
    sample_path = os.path.join(config.output_dir, f'stereo_rectified_sample{suffix}.jpg')
    if not stereo.save_result(result_path) or not stereo.save_report(report_path):
        return _fail(config, "双目结果保存失败", log)
    files += [result_path, report_path]

    if not stereo.acceptance_passed():
        log(
            f"⚠️ 双目 RMS {stereo.reprojection_error:.4f}px 超过 "
            f"{stereo.max_rms_error:.1f}px，结果已保存供排查"
        )
    else:
        log(f"✅ 双目 RMS {stereo.reprojection_error:.4f}px，达到验收标准")

    sample_left = cv2.imread(_readable(valid_left_paths[0]), cv2.IMREAD_COLOR)
    sample_right = cv2.imread(_readable(valid_right_paths[0]), cv2.IMREAD_COLOR)
    if sample_left is None or sample_right is None:
        log("⚠️ 无法重新读取示例图片，跳过去畸变示例输出")
    else:
        rectified_left, rectified_right = stereo.rectify_pair(sample_left, sample_right)
        preview = cv2.hconcat((rectified_left, rectified_right))
        for y in range(0, preview.shape[0], 40):
            cv2.line(preview, (0, y), (preview.shape[1] - 1, y), (0, 255, 0), 1)
        if cv2.imwrite(sample_path, preview):
            log(f"🖼️ 双目校正示例已保存: {sample_path}")
            files.append(sample_path)
        else:
            log(f"⚠️ 保存校正示例失败: {sample_path}")

    log("📥 步骤 7/7: 完成")
    message = f"{config.label}标定完成，结果已保存到 {config.output_dir}"
    return CalibrationOutcome(
        True,
        message,
        config.output_dir,
        config,
        files=files,
        left=left_calibrator.get_calibration_result(),
        right=right_calibrator.get_calibration_result(),
        stereo=stereo.get_calibration_result(),
        calibrators={'left': left_calibrator, 'right': right_calibrator},
        stereo_calibrator=stereo,
        acceptance_passed=(
            stereo.acceptance_passed() and
            (model != 'fisheye' or (
                left_calibrator.acceptance_passed() and
                right_calibrator.acceptance_passed()
            ))
        ),
        metrics={
            'reprojection_error': stereo.reprojection_error,
            'left_reprojection_error': left_calibrator.reprojection_error,
            'right_reprojection_error': right_calibrator.reprojection_error,
            'left_edge_rms_error': getattr(left_calibrator, 'edge_rms_error', None),
            'right_edge_rms_error': getattr(right_calibrator, 'edge_rms_error', None),
            'num_images': len(valid_ids),
        }
    )


def run(config, log=print):
    """执行一次完整标定，返回 :class:`CalibrationOutcome`"""
    error = config.validate()
    if error:
        return _fail(config, error, log)

    log("=" * 60)
    log(f"🎥 开始{config.label}标定")
    log("=" * 60)
    log(f"📁 数据目录: {config.input_dir}")
    log(f"📁 输出目录: {config.output_dir}")
    log(f"📐 棋盘格: {config.pattern_size[0]}x{config.pattern_size[1]}")
    log(f"📏 格子尺寸: {config.square_size}")
    log(f"📌 最低要求: {min_images(config.model)} 张有效图片" +
        ("（双目为有效配对数）" if config.stereo else ""))

    if config.stereo:
        return _run_stereo(config, log)
    return _run_monocular(config, log)
