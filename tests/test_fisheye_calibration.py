import numpy as np

from fisheye_calibration import FisheyeCalibrator
from utils import check_quadrant_coverage
from synthetic_data import (
    FISHEYE_CAMERA_MATRIX,
    FISHEYE_IMAGE_SIZE,
    PATTERN_SIZE,
    SQUARE_SIZE,
    build_fisheye_dataset
)


def _build_calibrator():
    _, image_points = build_fisheye_dataset()
    calibrator = FisheyeCalibrator(PATTERN_SIZE, SQUARE_SIZE)

    for points in image_points:
        calibrator.add_corners(points, (FISHEYE_IMAGE_SIZE[1], FISHEYE_IMAGE_SIZE[0]))

    return calibrator, image_points


def test_fisheye_dataset_covers_all_quadrants():
    _, image_points = build_fisheye_dataset()
    coverage = check_quadrant_coverage(
        image_points,
        (FISHEYE_IMAGE_SIZE[1], FISHEYE_IMAGE_SIZE[0])
    )

    assert len(image_points) >= FisheyeCalibrator.min_images
    assert coverage['passed'], coverage


def test_fisheye_calibration_recovers_intrinsics():
    calibrator, image_points = _build_calibrator()

    assert calibrator.calibrate()

    fx_error = abs(calibrator.camera_matrix[0, 0] - FISHEYE_CAMERA_MATRIX[0, 0])
    fy_error = abs(calibrator.camera_matrix[1, 1] - FISHEYE_CAMERA_MATRIX[1, 1])

    assert fx_error / FISHEYE_CAMERA_MATRIX[0, 0] < 0.001
    assert fy_error / FISHEYE_CAMERA_MATRIX[1, 1] < 0.001
    assert calibrator.reprojection_error < 0.01
    assert len(calibrator.per_image_errors) == len(image_points)
    assert calibrator.edge_rms_error is not None
    assert calibrator.edge_rms_error < 0.01

    result = calibrator.get_calibration_result()
    assert result['model'] == 'fisheye'
    assert result['distortion_model'] == 'kannala_brandt'
    assert len(result['distortion_coefficients']) == 4
    assert len(result['per_image_errors']) == len(image_points)
    assert result['acceptance_passed'] is True
    assert result['acceptance_criteria']['max_rms_error'] == 1.0
    assert result['acceptance_criteria']['max_edge_rms_error'] == 1.5


def test_fisheye_undistort_matrix_and_image():
    calibrator, _ = _build_calibrator()
    assert calibrator.calibrate()

    matrix = calibrator.compute_undistort_matrix()
    assert matrix is not None
    assert matrix.shape == (3, 3)

    image = np.zeros((FISHEYE_IMAGE_SIZE[1], FISHEYE_IMAGE_SIZE[0], 3), dtype=np.uint8)
    undistorted = calibrator.undistort_image(image)

    assert undistorted.shape == image.shape


def test_fisheye_rejects_too_few_images():
    _, image_points = build_fisheye_dataset()
    calibrator = FisheyeCalibrator(PATTERN_SIZE, SQUARE_SIZE)

    for points in image_points[:FisheyeCalibrator.min_images - 1]:
        calibrator.add_corners(points, (FISHEYE_IMAGE_SIZE[1], FISHEYE_IMAGE_SIZE[0]))

    assert not calibrator.calibrate()


def test_fisheye_rejects_mixed_resolutions():
    _, image_points = build_fisheye_dataset()
    calibrator = FisheyeCalibrator(PATTERN_SIZE, SQUARE_SIZE)

    for index, points in enumerate(image_points[:FisheyeCalibrator.min_images]):
        height = FISHEYE_IMAGE_SIZE[1] + (10 if index == 0 else 0)
        calibrator.add_corners(points, (height, FISHEYE_IMAGE_SIZE[0]))

    assert not calibrator.calibrate()