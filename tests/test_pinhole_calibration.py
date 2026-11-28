from calibration import CameraCalibrator
from synthetic_data import (
    PATTERN_SIZE,
    PINHOLE_CAMERA_MATRIX,
    PINHOLE_IMAGE_SIZE,
    SQUARE_SIZE,
    build_pinhole_dataset
)


def test_pinhole_calibration_flow_and_result_schema():
    _, image_points = build_pinhole_dataset()
    calibrator = CameraCalibrator(PATTERN_SIZE, SQUARE_SIZE)

    for points in image_points:
        calibrator.add_corners(points, (PINHOLE_IMAGE_SIZE[1], PINHOLE_IMAGE_SIZE[0]))

    assert calibrator.calibrate()

    assert calibrator.reprojection_error < 0.5
    assert len(calibrator.per_image_errors) == len(image_points)
    assert abs(calibrator.camera_matrix[0, 0] - PINHOLE_CAMERA_MATRIX[0, 0]) / PINHOLE_CAMERA_MATRIX[0, 0] < 0.01

    result = calibrator.get_calibration_result()
    assert result['model'] == 'pinhole'
    assert result['distortion_model'] == 'radial_tangential'
    assert len(result['distortion_coefficients']) == 5
    assert len(result['per_image_errors']) == len(image_points)
    assert result['failed_images'] == []