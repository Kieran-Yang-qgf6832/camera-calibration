import cv2
import numpy as np

from utils import create_object_points


FISHEYE_IMAGE_SIZE = (640, 480)
FISHEYE_CAMERA_MATRIX = np.array(
    [[300.0, 0.0, 320.0], [0.0, 300.0, 240.0], [0.0, 0.0, 1.0]],
    dtype=np.float64
)
FISHEYE_DISTORTION = np.array([[-0.05], [0.01], [-0.001], [0.0001]], dtype=np.float64)

PINHOLE_IMAGE_SIZE = (640, 480)
PINHOLE_CAMERA_MATRIX = np.array(
    [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]],
    dtype=np.float64
)
PINHOLE_DISTORTION = np.array([[-0.08], [0.02], [0.0005], [0.0005], [0.0]], dtype=np.float64)

PATTERN_SIZE = (11, 8)
SQUARE_SIZE = 0.4
IMAGE_MARGIN = 4


def _board_center():
    return np.array(
        [
            (PATTERN_SIZE[0] - 1) * SQUARE_SIZE / 2.0,
            (PATTERN_SIZE[1] - 1) * SQUARE_SIZE / 2.0,
            0.0
        ],
        dtype=np.float64
    )


def _poses():
    return [
        ((0.00, 0.00, 0.00), (0.00, 0.00, 3.20)),
        ((0.10, 0.25, 0.05), (-1.10, 0.00, 3.20)),
        ((-0.10, -0.25, -0.05), (1.10, 0.00, 3.20)),
        ((-0.25, 0.10, 0.10), (0.00, -0.90, 3.20)),
        ((0.25, -0.10, -0.10), (0.00, 0.90, 3.20)),
        ((0.20, 0.20, 0.20), (-1.00, -0.80, 3.50)),
        ((-0.20, 0.20, -0.20), (1.00, -0.80, 3.50)),
        ((0.20, -0.20, -0.20), (-1.00, 0.80, 3.50)),
        ((-0.20, -0.20, 0.20), (1.00, 0.80, 3.50)),
        ((0.45, 0.00, 0.10), (-0.50, 0.00, 3.00)),
        ((-0.45, 0.00, -0.10), (0.50, 0.00, 3.00)),
        ((0.00, 0.45, 0.20), (0.00, -0.50, 3.00)),
        ((0.00, -0.45, -0.20), (0.00, 0.50, 3.00)),
        ((0.10, 0.10, 0.30), (-1.30, 0.60, 4.00)),
        ((-0.10, -0.10, -0.30), (1.30, -0.60, 2.80)),
        ((0.15, 0.15, 0.20), (-2.00, -1.40, 2.80)),
        ((-0.15, 0.15, -0.20), (2.00, -1.40, 2.80)),
        ((0.15, -0.15, 0.20), (-2.00, 1.40, 2.80))
    ]


def _is_inside(points, image_size):
    width, height = image_size
    return (
        np.all(points[:, 0] >= IMAGE_MARGIN) and
        np.all(points[:, 0] <= width - IMAGE_MARGIN) and
        np.all(points[:, 1] >= IMAGE_MARGIN) and
        np.all(points[:, 1] <= height - IMAGE_MARGIN)
    )


def build_fisheye_dataset():
    """返回合成鱼眼角点、内参与畸变真值"""
    objp = create_object_points(PATTERN_SIZE, SQUARE_SIZE)
    center = _board_center()
    image_points = []
    board_center = center

    for rvec, target in _poses():
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        translation = np.asarray(target, dtype=np.float64) - rotation @ board_center
        projected, _ = cv2.fisheye.projectPoints(
            np.asarray(objp, dtype=np.float64).reshape(-1, 1, 3),
            np.asarray(rvec, dtype=np.float64).reshape(3, 1),
            translation.reshape(3, 1),
            FISHEYE_CAMERA_MATRIX,
            FISHEYE_DISTORTION
        )
        points = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
        if _is_inside(points, FISHEYE_IMAGE_SIZE):
            image_points.append(points.reshape(-1, 1, 2))

    return objp, image_points


def build_pinhole_dataset():
    """返回合成针孔角点、内参与畸变真值"""
    objp = create_object_points(PATTERN_SIZE, SQUARE_SIZE)
    center = _board_center()
    image_points = []

    for rvec, target in _poses():
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        translation = np.asarray(target, dtype=np.float64) - rotation @ center
        projected, _ = cv2.projectPoints(
            objp,
            np.asarray(rvec, dtype=np.float64).reshape(3, 1),
            translation.reshape(3, 1),
            PINHOLE_CAMERA_MATRIX,
            PINHOLE_DISTORTION
        )
        points = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
        if _is_inside(points, PINHOLE_IMAGE_SIZE):
            image_points.append(points.reshape(-1, 1, 2))

    return objp, image_points


def build_stereo_dataset(model):
    """返回左右针孔/鱼眼角点以及已知的右相机外参。"""
    if model == 'fisheye':
        camera_matrix, distortion = FISHEYE_CAMERA_MATRIX, FISHEYE_DISTORTION
        image_size = FISHEYE_IMAGE_SIZE
        project = cv2.fisheye.projectPoints
    else:
        camera_matrix, distortion = PINHOLE_CAMERA_MATRIX, PINHOLE_DISTORTION
        image_size = PINHOLE_IMAGE_SIZE
        project = cv2.projectPoints

    stereo_rotation, _ = cv2.Rodrigues(np.array([0.001, -0.008, 0.002], dtype=np.float64))
    stereo_translation = np.array([[-0.20], [0.003], [0.001]], dtype=np.float64)
    objp = create_object_points(PATTERN_SIZE, SQUARE_SIZE)
    center = _board_center()
    left_points, right_points = [], []

    for rvec, target in _poses():
        board_rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        left_translation = np.asarray(target, dtype=np.float64).reshape(3, 1) - board_rotation @ center.reshape(3, 1)
        right_rotation = stereo_rotation @ board_rotation
        right_rvec, _ = cv2.Rodrigues(right_rotation)
        right_translation = stereo_rotation @ left_translation + stereo_translation
        if model == 'fisheye':
            left, _ = project(
                np.asarray(objp, dtype=np.float64).reshape(-1, 1, 3),
                np.asarray(rvec, dtype=np.float64).reshape(3, 1),
                left_translation,
                camera_matrix,
                distortion
            )
            right, _ = project(
                np.asarray(objp, dtype=np.float64).reshape(-1, 1, 3),
                right_rvec,
                right_translation,
                camera_matrix,
                distortion
            )
        else:
            left, _ = project(objp, np.asarray(rvec, dtype=np.float64).reshape(3, 1), left_translation,
                              camera_matrix, distortion)
            right, _ = project(objp, right_rvec, right_translation, camera_matrix, distortion)

        left = np.asarray(left, dtype=np.float64).reshape(-1, 2)
        right = np.asarray(right, dtype=np.float64).reshape(-1, 2)
        if _is_inside(left, image_size) and _is_inside(right, image_size):
            left_points.append(left.reshape(-1, 1, 2))
            right_points.append(right.reshape(-1, 1, 2))

    return objp, left_points, right_points, stereo_rotation, stereo_translation


def make_chessboard_image(cols=12, rows=9, square_pixels=50):
    """生成无畸变棋盘格图像"""
    image = np.full((rows * square_pixels, cols * square_pixels), 255, dtype=np.uint8)

    for row in range(rows):
        for col in range(cols):
            if (row + col) % 2 == 0:
                image[
                    row * square_pixels:(row + 1) * square_pixels,
                    col * square_pixels:(col + 1) * square_pixels
                ] = 0

    return image