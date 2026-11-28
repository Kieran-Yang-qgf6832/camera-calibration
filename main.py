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
from utils import (
    load_images_with_paths,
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


def print_dataset_requirement(model):
    """打印当前模型的数据要求"""
    if model == 'fisheye':
        print('📌 鱼眼模式要求: 至少 10 张有效图、分辨率一致、四象限均有覆盖')
    else:
        print('📌 针孔模式要求: 至少 3 张有效图')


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
    print_dataset_requirement(args.model)

    if not os.path.exists(data_dir):
        print(f"❌ 错误: 数据目录不存在 {data_dir}")
        print("💡 请先在数据目录下放入棋盘格图片")
        return 1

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