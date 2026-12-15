"""
相机标定主程序
使用棋盘格图像标定相机内参和畸变系数
"""

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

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


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='棋盘格相机标定')
    parser.add_argument(
        '--model',
        choices=['pinhole', 'fisheye'],
        default='pinhole',
        help='相机模型: pinhole (默认) 或 fisheye'
    )
    parser.add_argument(
        '--stereo',
        action='store_true',
        help='执行双目标定，输入目录需包含 left/ 和 right/ 子目录'
    )
    parser.add_argument(
        '--input',
        default=None,
        help='标定图片目录，默认使用 data/'
    )
    parser.add_argument(
        '--output',
        default=None,
        help='结果输出目录，默认使用 output/'
    )
    parser.add_argument(
        '--pattern',
        nargs=2,
        type=int,
        default=[11, 8],
        metavar=('W', 'H'),
        help='棋盘格内角点数量，默认 11 8'
    )
    parser.add_argument(
        '--square-size',
        type=float,
        default=4.0,
        help='棋盘格格子尺寸，默认 4.0'
    )

    return parser.parse_args()


def resolve_directories(input_dir, output_dir):
    """解析输入输出目录"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    resolved_input = input_dir if input_dir else os.path.join(base_dir, 'data')
    resolved_output = output_dir if output_dir else os.path.join(base_dir, 'output')
    return resolved_input, resolved_output


def file_suffix(model):
    """返回模型对应的输出文件名后缀"""
    return '' if model == 'pinhole' else '_fisheye'


def print_dataset_requirement(model, stereo=False):
    """打印当前模型的数据要求"""
    minimum = FisheyeCalibrator.min_images if model == 'fisheye' else 3
    if stereo:
        print(f"📌 {'鱼眼' if model == 'fisheye' else '针孔'}双目要求: 至少 {minimum} 对有效图片、左右分辨率一致" +
              ('、四象限均有覆盖' if model == 'fisheye' else ''))
    elif model == 'fisheye':
        print('📌 鱼眼模式要求: 至少 10 张有效图、分辨率一致、四象限均有覆盖')
    else:
        print('📌 针孔模式要求: 至少 3 张有效图片')


def failed_image_names(image_paths, valid_ids):
    """返回未成功检测的图片文件名"""
    valid_set = set(valid_ids)
    return [
        image_paths[index].name
        for index in range(len(image_paths))
        if index not in valid_set
    ]


def validate_fisheye_dataset(images, all_corners, all_ids):
    """校验鱼眼数据集的分辨率与四象限覆盖"""
    valid_shapes = [images[index].shape for index in all_ids]
    shapes_consistent, unique_shapes = check_image_shapes(valid_shapes)

    if not shapes_consistent:
        print("❌ 错误: 鱼眼标定要求所有有效图片分辨率一致")
        print(f"💡 当前分辨率: {unique_shapes}")
        return False

    coverage = check_quadrant_coverage(all_corners, valid_shapes[0])

    print("\n🧭 四象限覆盖检查:")
    for quadrant in coverage['quadrants']:
        status = '✓' if quadrant['passed'] else '✗'
        print(
            f"  {status} {quadrant['name']}: "
            f"{quadrant['points']} 个点 ({quadrant['ratio']:.1%}), "
            f"{quadrant['images']} 张图"
        )

    print(
        f"📌 门槛: 每象限至少 {coverage['min_ratio']:.0%} 角点、"
        f"至少 {coverage['min_images']} 张图"
    )

    if not coverage['passed']:
        print("❌ 错误: 四象限覆盖不足，请补拍缺失区域后重试")
        return False

    return True


def run_pinhole(images, image_paths, all_ids, all_corners, pattern_size, square_size, output_dir):
    """执行针孔模型标定"""
    if len(all_corners) < 3:
        print("❌ 错误: 检测到的有效图片太少")
        print(f"💡 有效图片数: {len(all_corners)}")
        return False

    calibrator = CameraCalibrator(pattern_size, square_size)

    for img_id, corners in zip(all_ids, all_corners):
        calibrator.add_corners(corners, images[img_id].shape)

    calibrator.failed_images = failed_image_names(image_paths, all_ids)

    print(f"✅ 准备了 {len(all_corners)} 张有效图片进行标定")

    if not calibrator.calibrate():
        print("❌ 标定失败，请检查图片质量")
        return False

    print("\n📥 步骤 5: 输出结果")
    print("-" * 60)
    calibrator.print_calibration_result()

    json_path = os.path.join(output_dir, 'calibration_result.json')
    calibrator.save_result(json_path)

    print("\n📥 步骤 6: 生成可视化")
    print("-" * 60)
    valid_images = [images[index] for index in all_ids]

    draw_chessboard_corners(
        valid_images,
        all_corners,
        output_dir,
        pattern_size=calibrator.pattern_size
    )
    visualize_calibration_result(
        calibrator,
        valid_images,
        all_corners,
        output_dir
    )
    create_calibration_report(
        calibrator,
        all_corners,
        output_dir
    )

    return True


def save_undistort_sample(calibrator, image_paths, all_ids, all_corners, output_dir):
    """保存一张最靠边缘的去畸变示例图"""
    selected_index = select_peripheral_image(all_corners, calibrator.image_shape)
    selected_image_id = all_ids[selected_index]

    color_image = cv2.imread(str(image_paths[selected_image_id]), cv2.IMREAD_COLOR)
    if color_image is None:
        print("⚠️ 无法读取彩色示例图，跳过去畸变示例输出")
        return False

    print(f"🖼️ 去畸变示例图: {image_paths[selected_image_id].name}")

    undistorted = calibrator.undistort_image(color_image)
    output_path = os.path.join(output_dir, 'undistort_sample_fisheye.jpg')
    if not cv2.imwrite(output_path, undistorted):
        print(f"⚠️ 保存失败: {output_path}")
        return False

    print(f"  ✓ 保存: {output_path}")
    return True


def run_fisheye(images, image_paths, all_ids, all_corners, methods, pattern_size, square_size, output_dir):
    """执行鱼眼模型标定"""
    if len(all_corners) < FisheyeCalibrator.min_images:
        print("❌ 错误: 鱼眼标定有效图片不足")
        print(f"💡 当前有效图片数: {len(all_corners)}，至少需要 {FisheyeCalibrator.min_images} 张")
        return False

    if not validate_fisheye_dataset(images, all_corners, all_ids):
        return False

    calibrator = FisheyeCalibrator(pattern_size, square_size)

    for img_id, corners in zip(all_ids, all_corners):
        calibrator.add_corners(corners, images[img_id].shape)

    calibrator.detection_methods = [
        {'image': image_paths[img_id].name, 'method': method}
        for img_id, method in zip(all_ids, methods)
    ]
    calibrator.failed_images = failed_image_names(image_paths, all_ids)

    print(f"✅ 准备了 {len(all_corners)} 张有效图片进行鱼眼标定")

    if not calibrator.calibrate():
        print("❌ 鱼眼标定失败，请检查图片质量和覆盖")
        return False

    calibrator.compute_undistort_matrix()

    print("\n📥 步骤 5: 输出结果")
    print("-" * 60)
    calibrator.print_calibration_result()

    json_path = os.path.join(output_dir, 'calibration_result_fisheye.json')
    calibrator.save_result(json_path)

    save_undistort_sample(
        calibrator,
        image_paths,
        all_ids,
        all_corners,
        output_dir
    )

    print("\n📥 步骤 6: 生成可视化")
    print("-" * 60)
    valid_images = [images[index] for index in all_ids]

    draw_chessboard_corners(
        valid_images,
        all_corners,
        output_dir,
        pattern_size=calibrator.pattern_size,
        file_suffix='_fisheye'
    )
    visualize_calibration_result(
        calibrator,
        valid_images,
        all_corners,
        output_dir,
        file_suffix='_fisheye'
    )
    create_calibration_report(
        calibrator,
        all_corners,
        output_dir,
        file_suffix='_fisheye'
    )

    return True


def _save_mono_outputs(calibrator, images, image_paths, corners, methods, output_dir, model):
    """输出双目流程中每侧完整的单目标定产物。"""
    suffix = file_suffix(model)
    if model == 'fisheye':
        calibrator.detection_methods = [
            {'image': path.name, 'method': method}
            for path, method in zip(image_paths, methods)
        ]
        calibrator.compute_undistort_matrix()
        save_undistort_sample(calibrator, image_paths, list(range(len(images))), corners, output_dir)

    calibrator.print_calibration_result()
    calibrator.save_result(os.path.join(output_dir, f'calibration_result{suffix}.json'))
    draw_chessboard_corners(images, corners, output_dir, calibrator.pattern_size, suffix)
    visualize_calibration_result(calibrator, images, corners, output_dir, suffix)
    create_calibration_report(calibrator, corners, output_dir, suffix)


def run_stereo(data_dir, output_dir, model, pattern_size, square_size):
    """执行左右单目标定、双目标定与样例校正。"""
    try:
        left_images, left_paths, right_images, right_paths = load_stereo_pairs(data_dir)
    except (OSError, ValueError) as error:
        print(f"❌ 双目图片配对失败: {error}")
        return False

    if not left_images:
        print("❌ 双目输入目录中没有可读取的配对图片")
        return False

    shapes_consistent, unique_shapes = check_image_shapes(
        [image.shape for image in left_images + right_images]
    )
    if not shapes_consistent:
        print(f"❌ 双目要求左右所有图片分辨率一致，当前分辨率: {unique_shapes}")
        return False

    detector_method = 'fisheye' if model == 'fisheye' else 'classic'
    left_corners, left_ids, left_methods = find_chessboard_corners(
        left_images, pattern_size, method=detector_method, return_meta=True
    )
    right_corners, right_ids, right_methods = find_chessboard_corners(
        right_images, pattern_size, method=detector_method, return_meta=True
    )
    left_corner_by_id = dict(zip(left_ids, left_corners))
    right_corner_by_id = dict(zip(right_ids, right_corners))
    valid_ids = sorted(left_corner_by_id.keys() & right_corner_by_id.keys())
    minimum = FisheyeCalibrator.min_images if model == 'fisheye' else 3
    if len(valid_ids) < minimum:
        print(f"❌ 双侧均检测到角点的配对不足: {len(valid_ids)}，至少需要 {minimum} 对")
        return False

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

    if model == 'fisheye':
        ids = list(range(len(valid_ids)))
        if not validate_fisheye_dataset(valid_left_images, valid_left_corners, ids):
            print("❌ 左相机鱼眼数据覆盖不满足要求")
            return False
        if not validate_fisheye_dataset(valid_right_images, valid_right_corners, ids):
            print("❌ 右相机鱼眼数据覆盖不满足要求")
            return False

    calibrator_class = FisheyeCalibrator if model == 'fisheye' else CameraCalibrator
    left_calibrator = calibrator_class(pattern_size, square_size)
    right_calibrator = calibrator_class(pattern_size, square_size)
    for image, left_corners_item, right_corners_item in zip(
            valid_left_images, valid_left_corners, valid_right_corners):
        left_calibrator.add_corners(left_corners_item, image.shape)
        right_calibrator.add_corners(right_corners_item, image.shape)

    left_calibrator.failed_images = [
        left_paths[index].name for index in range(len(left_paths)) if index not in valid_ids
    ]
    right_calibrator.failed_images = [
        right_paths[index].name for index in range(len(right_paths)) if index not in valid_ids
    ]
    if model == 'fisheye':
        left_calibrator.detection_methods = [
            {'image': path.name, 'method': method}
            for path, method in zip(valid_left_paths, valid_left_methods)
        ]
        right_calibrator.detection_methods = [
            {'image': path.name, 'method': method}
            for path, method in zip(valid_right_paths, valid_right_methods)
        ]

    if not left_calibrator.calibrate() or not right_calibrator.calibrate():
        print("❌ 至少一侧单目标定失败")
        return False

    ensure_output_dir(output_dir)
    left_output = ensure_output_dir(os.path.join(output_dir, 'left'))
    right_output = ensure_output_dir(os.path.join(output_dir, 'right'))
    _save_mono_outputs(
        left_calibrator, valid_left_images, valid_left_paths, valid_left_corners,
        valid_left_methods, left_output, model
    )
    _save_mono_outputs(
        right_calibrator, valid_right_images, valid_right_paths, valid_right_corners,
        valid_right_methods, right_output, model
    )

    stereo = StereoCalibrator(left_calibrator, right_calibrator)
    if not stereo.calibrate():
        return False

    suffix = file_suffix(model)
    result_path = os.path.join(output_dir, f'stereo_calibration_result{suffix}.json')
    report_path = os.path.join(output_dir, f'stereo_calibration_report{suffix}.txt')
    sample_path = os.path.join(output_dir, f'stereo_rectified_sample{suffix}.jpg')
    if not stereo.save_result(result_path) or not stereo.save_report(report_path):
        return False

    if not stereo.acceptance_passed():
        print(f"⚠️ 双目 RMS {stereo.reprojection_error:.4f}px 超过 {stereo.max_rms_error:.1f}px，结果已保存供排查")
    else:
        print(f"✅ 双目 RMS {stereo.reprojection_error:.4f}px，达到验收标准")

    sample_left = cv2.imread(str(valid_left_paths[0]), cv2.IMREAD_COLOR)
    sample_right = cv2.imread(str(valid_right_paths[0]), cv2.IMREAD_COLOR)
    if sample_left is None or sample_right is None:
        print("⚠️ 无法重新读取示例图片，跳过去畸变示例输出")
    else:
        rectified_left, rectified_right = stereo.rectify_pair(sample_left, sample_right)
        preview = cv2.hconcat((rectified_left, rectified_right))
        for y in range(0, preview.shape[0], 40):
            cv2.line(preview, (0, y), (preview.shape[1] - 1, y), (0, 255, 0), 1)
        if not cv2.imwrite(sample_path, preview):
            print(f"⚠️ 保存校正示例失败: {sample_path}")
        else:
            print(f"🖼️ 双目校正示例已保存: {sample_path}")
    return True


def main():
    """主函数"""
    args = parse_arguments()
    pattern_size = (args.pattern[0], args.pattern[1])
    square_size = args.square_size
    data_dir, output_dir = resolve_directories(args.input, args.output)

    print("=" * 60)
    print("🎥 相机标定系统")
    print("=" * 60)
    print()
    print(f"📌 相机模型: {args.model}")
    print(f"📁 数据目录: {data_dir}")
    print(f"📁 输出目录: {output_dir}")
    print(f"📐 棋盘格: {pattern_size[0]}x{pattern_size[1]}")
    print(f"📏 格子尺寸: {square_size}")
    print()
    print_dataset_requirement(args.model, args.stereo)

    if not os.path.exists(data_dir):
        print(f"❌ 错误: 数据目录不存在 {data_dir}")
        print("💡 请先在数据目录下放入棋盘格图片")
        return 1

    if args.stereo:
        print("\n📥 执行双目配对标定")
        print("-" * 60)
        if not run_stereo(data_dir, output_dir, args.model, pattern_size, square_size):
            return 1
        print("\n" + "=" * 60)
        print("✅ 双目标定完成！")
        print("=" * 60)
        print(f"📊 结果已保存到: {output_dir}")
        return 0

    print("\n📥 步骤 1: 加载标定图片")
    print("-" * 60)
    images, image_paths = load_images_with_paths(data_dir)

    if len(images) == 0:
        print("❌ 错误: 没有找到图片文件")
        print("💡 请将棋盘格图片放入数据目录")
        return 1

    minimum_images = FisheyeCalibrator.min_images if args.model == 'fisheye' else 3
    if len(images) < minimum_images:
        print(f"❌ 错误: 需要至少 {minimum_images} 张图片")
        print(f"💡 当前只有 {len(images)} 张图片")
        return 1

    print("\n📥 步骤 2: 检测棋盘格角点")
    print("-" * 60)

    if args.model == 'fisheye':
        all_corners, all_ids, methods = find_chessboard_corners(
            images,
            pattern_size,
            method='fisheye',
            return_meta=True
        )
    else:
        all_corners, all_ids = find_chessboard_corners(images, pattern_size)
        methods = []

    if len(all_corners) == 0:
        print("❌ 错误: 没有检测到任何棋盘格")
        return 1

    print("\n📥 步骤 3: 准备标定数据")
    print("-" * 60)
    ensure_output_dir(output_dir)

    print("\n📥 步骤 4: 执行标定计算")
    print("-" * 60)

    if args.model == 'fisheye':
        success = run_fisheye(
            images,
            image_paths,
            all_ids,
            all_corners,
            methods,
            pattern_size,
            square_size,
            output_dir
        )
    else:
        success = run_pinhole(
            images,
            image_paths,
            all_ids,
            all_corners,
            pattern_size,
            square_size,
            output_dir
        )

    if not success:
        return 1


    print("\n" + "=" * 60)
    print("✅ 标定完成！")
    print("=" * 60)
    print(f"📊 结果已保存到: {output_dir}")
    print()

    return 0


if __name__ == '__main__':
    sys.exit(main())