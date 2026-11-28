"""
结果可视化模块
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os


rcParams['font.sans-serif'] = ['DejaVu Sans']


def _distortion_labels(calibrator):
    """根据标定模型返回畸变系数的名称"""
    coefficients = np.asarray(calibrator.dist_coeffs).flatten()

    if getattr(calibrator, 'model', 'pinhole') == 'fisheye' or len(coefficients) == 4:
        return [f'k{index + 1}' for index in range(len(coefficients))]

    if len(coefficients) >= 5:
        return ['k1', 'k2', 'p1', 'p2', 'k3'][:len(coefficients)]

    return [f'd{index + 1}' for index in range(len(coefficients))]


def _acceptance_label(calibrator):
    """返回验收状态文本"""
    method = getattr(calibrator, 'acceptance_passed', None)
    if method is None:
        return None
    return 'PASSED' if method() else 'FAILED'


def draw_chessboard_corners(images, all_corners, output_dir, pattern_size=(8, 6), file_suffix=""):
    """
    在图像上绘制检测到的角点

    Args:
        images: 原始图像列表
        all_corners: 检测到的角点列表
        output_dir: 输出目录
        pattern_size: 棋盘格大小
        file_suffix: 输出文件名后缀
    """
    print("\n🎨 绘制角点检测结果...")

    os.makedirs(output_dir, exist_ok=True)

    for idx, (image, corners) in enumerate(zip(images, all_corners)):
        image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        image_with_corners = cv2.drawChessboardCorners(
            image_color,
            pattern_size,
            corners,
            True
        )

        output_path = os.path.join(output_dir, f"corners{file_suffix}_{idx:02d}.jpg")
        cv2.imwrite(output_path, image_with_corners)
        print(f"  ✓ 保存: {output_path}")


def visualize_calibration_result(calibrator, images, all_corners, output_dir, file_suffix=""):
    """
    可视化标定结果

    Args:
        calibrator: 标定器对象
        images: 原始图像列表
        all_corners: 检测到的角点
        output_dir: 输出目录
        file_suffix: 输出文件名后缀
    """
    print("\n📊 生成标定结果可视化...")

    model_name = getattr(calibrator, 'model', 'pinhole')
    distortion_labels = _distortion_labels(calibrator)
    dist_coeffs = np.asarray(calibrator.dist_coeffs).flatten()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Camera Calibration Results ({model_name})', fontsize=16, fontweight='bold')

    ax = axes[0, 0]
    ax.text(
        0.5,
        0.5,
        'Camera Matrix\n' +
        f'fx={calibrator.camera_matrix[0, 0]:.1f}\n' +
        f'fy={calibrator.camera_matrix[1, 1]:.1f}\n' +
        f'cx={calibrator.camera_matrix[0, 2]:.1f}\n' +
        f'cy={calibrator.camera_matrix[1, 2]:.1f}',
        ha='center',
        va='center',
        fontsize=12,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5)
    )
    ax.set_title('Camera Intrinsic Parameters')
    ax.axis('off')

    ax = axes[0, 1]
    distortion_text = 'Distortion Coefficients\n'
    distortion_text += '\n'.join(
        f'{label}={value:.6f}' for label, value in zip(distortion_labels, dist_coeffs)
    )
    ax.text(
        0.5,
        0.5,
        distortion_text,
        ha='center',
        va='center',
        fontsize=12,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5)
    )
    ax.set_title('Distortion Coefficients')
    ax.axis('off')

    ax = axes[1, 0]
    quality_text = f'Reprojection Error (RMS)\n{calibrator.reprojection_error:.4f} pixels'
    edge_rms = getattr(calibrator, 'edge_rms_error', None)
    if edge_rms is not None:
        quality_text += f'\nEdge RMS: {edge_rms:.4f} pixels'
    acceptance = _acceptance_label(calibrator)
    if acceptance is not None:
        quality_text += f'\nAcceptance: {acceptance}'
    ax.text(
        0.5,
        0.5,
        quality_text,
        ha='center',
        va='center',
        fontsize=14,
        fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5)
    )
    ax.set_title('Calibration Quality')
    ax.axis('off')

    ax = axes[1, 1]
    statistics_text = (
        'Calibration Statistics\n'
        f'Model: {model_name}\n'
        f'Images used: {len(all_corners)}\n'
        f'Resolution: {calibrator.image_shape[1]}x{calibrator.image_shape[0]}\n'
        f'Pattern size: {calibrator.pattern_size[0]}x{calibrator.pattern_size[1]}\n'
        f'Square size: {calibrator.square_size} units'
    )
    ax.text(
        0.5,
        0.5,
        statistics_text,
        ha='center',
        va='center',
        fontsize=11,
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3)
    )
    ax.set_title('Statistics')
    ax.axis('off')

    plt.tight_layout()

    output_path = os.path.join(output_dir, f'calibration_summary{file_suffix}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ 保存: {output_path}")
    plt.close()


def create_calibration_report(calibrator, all_corners, output_dir, file_suffix=""):
    """
    创建文本格式的标定报告

    Args:
        calibrator: 标定器对象
        all_corners: 检测到的角点
        output_dir: 输出目录
        file_suffix: 输出文件名后缀
    """
    print("\n📝 生成标定报告...")

    model_name = getattr(calibrator, 'model', 'pinhole')
    distortion_model = getattr(calibrator, 'distortion_model', 'unknown')
    distortion_labels = _distortion_labels(calibrator)
    dist_coeffs = np.asarray(calibrator.dist_coeffs).flatten()
    per_image_errors = getattr(calibrator, 'per_image_errors', [])

    report = []
    report.append("=" * 60)
    report.append("CAMERA CALIBRATION REPORT")
    report.append("=" * 60)
    report.append("")

    report.append("CAMERA MODEL")
    report.append("-" * 60)
    report.append(f"  Model: {model_name}")
    report.append(f"  Distortion Model: {distortion_model}")
    report.append("")

    report.append("CAMERA INTRINSIC PARAMETERS")
    report.append("-" * 60)
    report.append("Camera Matrix (K):")
    for row in calibrator.camera_matrix:
        report.append("  " + "  ".join(f"{val:12.4f}" for val in row))
    report.append("")

    report.append("Focal lengths:")
    report.append(f"  fx = {calibrator.camera_matrix[0, 0]:.4f}")
    report.append(f"  fy = {calibrator.camera_matrix[1, 1]:.4f}")
    report.append("")

    report.append("Principal point:")
    report.append(f"  cx = {calibrator.camera_matrix[0, 2]:.4f}")
    report.append(f"  cy = {calibrator.camera_matrix[1, 2]:.4f}")
    report.append("")

    report.append("DISTORTION COEFFICIENTS")
    report.append("-" * 60)
    for label, value in zip(distortion_labels, dist_coeffs):
        report.append(f"  {label} = {value:12.8f}")
    report.append("")

    report.append("CALIBRATION QUALITY")
    report.append("-" * 60)
    report.append(f"  Reprojection Error (RMS): {calibrator.reprojection_error:.6f} pixels")
    if getattr(calibrator, 'edge_rms_error', None) is not None:
        report.append(f"  Edge Region RMS: {calibrator.edge_rms_error:.6f} pixels")
        report.append(f"  Edge Points: {calibrator.num_edge_points}")
    acceptance = _acceptance_label(calibrator)
    if acceptance is not None:
        report.append(f"  Acceptance: {acceptance}")
    report.append(f"  Total Points: {getattr(calibrator, 'num_points', 0)}")
    report.append(f"  Images Used: {len(all_corners)}")
    report.append(f"  Image Resolution: {calibrator.image_shape[1]} x {calibrator.image_shape[0]}")
    report.append("")

    if per_image_errors:
        report.append("PER-IMAGE REPROJECTION ERRORS (RMS)")
        report.append("-" * 60)
        for index, error in enumerate(per_image_errors):
            report.append(f"  Image {index:02d}: {error:.6f} pixels")
        report.append(f"  Mean: {float(np.mean(per_image_errors)):.6f} pixels")
        report.append(f"  Max:  {float(np.max(per_image_errors)):.6f} pixels")
        report.append("")

    report.append("CALIBRATION PATTERN")
    report.append("-" * 60)
    report.append(f"  Pattern Size: {calibrator.pattern_size[0]} x {calibrator.pattern_size[1]}")
    report.append(f"  Square Size: {calibrator.square_size}")
    report.append("")

    failed_images = getattr(calibrator, 'failed_images', [])
    if failed_images:
        report.append("FAILED IMAGES")
        report.append("-" * 60)
        for image_name in failed_images:
            report.append(f"  {image_name}")
        report.append("")

    report.append("=" * 60)

    report_text = "\n".join(report)
    report_path = os.path.join(output_dir, f'calibration_report{file_suffix}.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"  ✓ 保存: {report_path}")
    print("\n" + report_text)