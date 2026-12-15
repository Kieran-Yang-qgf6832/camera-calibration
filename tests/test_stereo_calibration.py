import json

import cv2
import numpy as np
import pytest

from calibration import CameraCalibrator
from fisheye_calibration import FisheyeCalibrator
from utils import load_stereo_pairs
from stereo_calibration import StereoCalibrator
from synthetic_data import (
    FISHEYE_IMAGE_SIZE,
    PATTERN_SIZE,
    PINHOLE_IMAGE_SIZE,
    SQUARE_SIZE,
    build_stereo_dataset
)


@pytest.mark.parametrize(
    'model,image_size,calibrator_class',
    [
        ('pinhole', PINHOLE_IMAGE_SIZE, CameraCalibrator),
        ('fisheye', FISHEYE_IMAGE_SIZE, FisheyeCalibrator)
    ]
)
def test_stereo_calibration_and_rectification(model, image_size, calibrator_class, tmp_path):
    _, left_points, right_points, expected_rotation, expected_translation = build_stereo_dataset(model)
    minimum = calibrator_class.min_images if model == 'fisheye' else 3
    assert len(left_points) >= minimum

    left = calibrator_class(PATTERN_SIZE, SQUARE_SIZE)
    right = calibrator_class(PATTERN_SIZE, SQUARE_SIZE)
    shape = (image_size[1], image_size[0])
    for left_corners, right_corners in zip(left_points, right_points):
        left.add_corners(left_corners, shape)
        right.add_corners(right_corners, shape)

    assert left.calibrate()
    assert right.calibrate()
    stereo = StereoCalibrator(left, right)
    assert stereo.calibrate()
    assert np.allclose(stereo.rotation, expected_rotation, atol=0.02)
    assert np.allclose(stereo.translation, expected_translation, atol=0.02)
    assert stereo.reprojection_error < 0.1
    assert stereo.acceptance_passed()

    corrected_left, corrected_right = stereo.rectify_pair(
        np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
        np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    )
    assert corrected_left.shape == corrected_right.shape == (shape[0], shape[1], 3)

    result = stereo.get_calibration_result()
    assert result['model'] == 'stereo'
    assert result['camera_model'] == model
    assert result['num_pairs'] == len(left_points)
    assert {'R', 'T', 'E', 'F', 'R1', 'R2', 'P1', 'P2', 'Q'} <= result.keys()
    result_path = tmp_path / f'{model}.json'
    assert stereo.save_result(result_path)
    assert json.loads(result_path.read_text())['acceptance_passed'] is True


def test_stereo_requires_finished_monocular_calibrations():
    left = CameraCalibrator(PATTERN_SIZE, SQUARE_SIZE)
    right = CameraCalibrator(PATTERN_SIZE, SQUARE_SIZE)
    corners = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 1, 2), dtype=np.float32)
    for _ in range(3):
        left.add_corners(corners, (480, 640))
        right.add_corners(corners, (480, 640))

    assert not StereoCalibrator(left, right).calibrate()


def test_stereo_pair_loader_matches_same_stem(tmp_path):
    left_dir, right_dir = tmp_path / 'left', tmp_path / 'right'
    left_dir.mkdir()
    right_dir.mkdir()
    for name, value in [('b', 20), ('a', 10)]:
        image = np.full((8, 10), value, dtype=np.uint8)
        assert cv2.imwrite(str(left_dir / f'{name}.png'), image)
        assert cv2.imwrite(str(right_dir / f'{name}.png'), image + 1)

    left_images, left_paths, right_images, right_paths = load_stereo_pairs(tmp_path)
    assert [path.stem for path in left_paths] == ['a', 'b']
    assert [path.stem for path in right_paths] == ['a', 'b']
    assert [int(image[0, 0]) for image in left_images] == [10, 20]
    assert [int(image[0, 0]) for image in right_images] == [11, 21]

    (right_dir / 'b.png').unlink()
    with pytest.raises(ValueError, match='不匹配'):
        load_stereo_pairs(tmp_path)
