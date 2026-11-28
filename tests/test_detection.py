import numpy as np

from utils import find_chessboard_corners
from synthetic_data import PATTERN_SIZE, make_chessboard_image


def test_sb_corner_order_matches_classic_detection():
    image = make_chessboard_image()

    fisheye_corners, fisheye_ids, methods = find_chessboard_corners(
        [image],
        PATTERN_SIZE,
        method='fisheye',
        return_meta=True
    )
    classic_corners, classic_ids, classic_methods = find_chessboard_corners(
        [image],
        PATTERN_SIZE,
        method='classic',
        return_meta=True
    )

    assert fisheye_ids == classic_ids == [0]
    assert methods == ['sb']
    assert classic_methods == ['classic']
    assert len(fisheye_corners[0]) == len(classic_corners[0]) == PATTERN_SIZE[0] * PATTERN_SIZE[1]

    fisheye_points = np.asarray(fisheye_corners[0]).reshape(-1, 2)
    classic_points = np.asarray(classic_corners[0]).reshape(-1, 2)

    assert np.allclose(fisheye_points, classic_points, atol=2.0)