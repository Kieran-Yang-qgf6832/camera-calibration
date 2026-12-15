"""
工具函数模块
"""
import cv2
import numpy as np
import os
from pathlib import Path


def load_images_with_paths(data_dir):
    """
    从目录加载所有标定图片，并返回对应路径

    Args:
        data_dir: 图片目录路径

    Returns:
        images, paths: 灰度图片列表与文件路径列表
    """
    images = []
    paths = []

    supported_formats = ('*.jpg', '*.jpeg', '*.png', '*.bmp')

    image_files = []
    for fmt in supported_formats:
        image_files.extend(Path(data_dir).glob(fmt))
        image_files.extend(Path(data_dir).glob(fmt.upper()))

    image_files.sort()

    print(f"🔍 找到 {len(image_files)} 张图片")

    for img_file in image_files:
        img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images.append(img)
            paths.append(img_file)
            print(f"  ✓ 加载: {img_file.name}")

    return images, paths


def load_images(data_dir):
    """
    从目录加载所有标定图片

    Args:
        data_dir: 图片目录路径

    Returns:
        图片数组列表
    """
    images, _ = load_images_with_paths(data_dir)
    return images


def load_stereo_pairs(data_dir):
    """读取 left/、right/ 子目录中按文件主名配对的图片。"""
    left_dir = Path(data_dir) / 'left'
    right_dir = Path(data_dir) / 'right'
    if not left_dir.is_dir() or not right_dir.is_dir():
        raise ValueError(f"双目输入目录必须同时包含 {left_dir} 和 {right_dir}")

    def index_images(directory):
        images, paths = load_images_with_paths(directory)
        indexed = {}
        for image, path in zip(images, paths):
            if path.stem in indexed:
                raise ValueError(f"图片主名重复，无法配对: {path.stem}")
            indexed[path.stem] = (image, path)
        return indexed

    left = index_images(left_dir)
    right = index_images(right_dir)
    if left.keys() != right.keys():
        left_only = sorted(left.keys() - right.keys())
        right_only = sorted(right.keys() - left.keys())
        raise ValueError(f"左右图片主名不匹配；仅左侧: {left_only}；仅右侧: {right_only}")

    names = sorted(left)
    return (
        [left[name][0] for name in names],
        [left[name][1] for name in names],
        [right[name][0] for name in names],
        [right[name][1] for name in names]
    )


def find_chessboard_corners(images, pattern_size=(8, 6), method="classic", return_meta=False):
    """
    在标定图片中查找棋盘格角点

    Args:
        images: 灰度图像列表
        pattern_size: 棋盘格大小 (宽, 高)
        method: classic 或 fisheye
        return_meta: 是否额外返回检测方式

    Returns:
        角点列表、有效图片索引，以及可选的检测方式列表
    """
    print(f"\n🔎 查找棋盘格角点 (模式: {pattern_size[0]}x{pattern_size[1]})...")

    all_corners = []
    all_ids = []
    methods = []

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for idx, gray in enumerate(images):
        corners = None
        detection_method = None

        if method == "fisheye":
            ret, sb_corners = cv2.findChessboardCornersSB(
                gray,
                pattern_size,
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if ret:
                corners = sb_corners[::-1].copy()
                detection_method = "sb"

        if corners is None:
            ret, classic_corners = cv2.findChessboardCorners(gray, pattern_size, None)
            if ret:
                corners = cv2.cornerSubPix(gray, classic_corners, (11, 11), (-1, -1), criteria)
                detection_method = "classic"

        if corners is not None:
            all_corners.append(corners)
            all_ids.append(idx)
            methods.append(detection_method)
            print(f"  ✓ 图片 {idx}: 找到 {len(corners)} 个角点 ({detection_method})")
        else:
            print(f"  ✗ 图片 {idx}: 未找到棋盘格")

    print(f"\n✅ 成功检测 {len(all_corners)} 张图片的角点")

    if return_meta:
        return all_corners, all_ids, methods
    return all_corners, all_ids


def create_object_points(pattern_size=(8, 6), square_size=1.0):
    """
    创建真实世界的棋盘格点坐标

    Args:
        pattern_size: 棋盘格大小
        square_size: 棋盘格单位 (如 1.0 表示 1cm)

    Returns:
        object_points 数组
    """
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size

    return objp


def check_image_shapes(image_shapes):
    """
    检查所有图片分辨率是否一致

    Args:
        image_shapes: 图像尺寸列表 (height, width)

    Returns:
        (是否一致, 去重后的尺寸列表)
    """
    unique_shapes = sorted(set((int(shape[0]), int(shape[1])) for shape in image_shapes))
    return len(unique_shapes) == 1, unique_shapes


def check_quadrant_coverage(all_corners, image_shape, min_ratio=0.10, min_images=2):
    """
    检查角点在四个象限中的覆盖情况

    Args:
        all_corners: 所有有效图片的角点
        image_shape: 图像尺寸 (height, width)
        min_ratio: 每个象限的最低角点占比
        min_images: 每个象限至少来自多少张图片

    Returns:
        覆盖统计结果
    """
    height, width = image_shape[:2]
    center_x = width / 2.0
    center_y = height / 2.0

    names = ('左上', '右上', '左下', '右下')
    counts = [0, 0, 0, 0]
    image_indices = [set(), set(), set(), set()]
    total_points = 0

    for image_index, corners in enumerate(all_corners):
        points = np.asarray(corners).reshape(-1, 2)
        for x, y in points:
            quadrant = (0 if x < center_x else 1) + (0 if y < center_y else 2)
            counts[quadrant] += 1
            image_indices[quadrant].add(image_index)
            total_points += 1

    quadrants = []
    passed = total_points > 0

    for index, name in enumerate(names):
        ratio = counts[index] / total_points if total_points else 0.0
        image_count = len(image_indices[index])
        quadrant_passed = ratio >= min_ratio and image_count >= min_images
        passed = passed and quadrant_passed
        quadrants.append({
            'name': name,
            'points': counts[index],
            'ratio': ratio,
            'images': image_count,
            'passed': quadrant_passed
        })

    return {
        'passed': passed,
        'total_points': total_points,
        'min_ratio': min_ratio,
        'min_images': min_images,
        'quadrants': quadrants
    }


def select_peripheral_image(all_corners, image_shape):
    """
    选择角点最靠近图像边缘的图片

    Args:
        all_corners: 所有有效图片的角点
        image_shape: 图像尺寸 (height, width)

    Returns:
        角点最大半径最大的图片索引
    """
    height, width = image_shape[:2]
    center = np.array([width / 2.0, height / 2.0])

    best_index = 0
    best_radius = -1.0

    for image_index, corners in enumerate(all_corners):
        points = np.asarray(corners).reshape(-1, 2)
        if len(points) == 0:
            continue
        radius = float(np.max(np.linalg.norm(points - center, axis=1)))
        if radius > best_radius:
            best_radius = radius
            best_index = image_index

    return best_index


def ensure_output_dir(output_dir):
    """确保输出目录存在"""
    os.makedirs(output_dir, exist_ok=True)
    return output_dir