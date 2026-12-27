"""双目相机标定与极线校正。"""
import json

import cv2
import numpy as np


class StereoCalibrator:
    """固定左右单目标定内参，估计双目外参与校正参数。"""

    max_rms_error = 1.0

    def __init__(self, left_calibrator, right_calibrator):
        self.left_calibrator = left_calibrator
        self.right_calibrator = right_calibrator
        self.model = left_calibrator.model
        self.image_shape = left_calibrator.image_shape

        self.reprojection_error = None
        self.rotation = None
        self.translation = None
        self.essential_matrix = None
        self.fundamental_matrix = None
        self.rectification_left = None
        self.rectification_right = None
        self.projection_left = None
        self.projection_right = None
        self.disparity_to_depth = None
        self._maps = None

    def calibrate(self):
        """估计双目外参和校正矩阵；误差超标时仍保留结果供检查。"""
        if self.model not in ('pinhole', 'fisheye') or self.right_calibrator.model != self.model:
            print("❌ 左右相机模型不一致或不受支持")
            return False

        min_images = 10 if self.model == 'fisheye' else 3
        if len(self.left_calibrator.image_points) < min_images:
            print(f"❌ 双目标定至少需要 {min_images} 对有效图片")
            return False
        if (self.left_calibrator.pattern_size != self.right_calibrator.pattern_size or
                self.left_calibrator.square_size != self.right_calibrator.square_size):
            print("❌ 左右相机棋盘格规格不一致")
            return False
        if (self.left_calibrator.camera_matrix is None or self.right_calibrator.camera_matrix is None or
                self.left_calibrator.dist_coeffs is None or self.right_calibrator.dist_coeffs is None):
            print("❌ 请先完成左右相机单目标定")
            return False
        if (self.left_calibrator.image_shape != self.right_calibrator.image_shape or
                len(self.left_calibrator.image_points) != len(self.right_calibrator.image_points) or
                len(self.left_calibrator.object_points) != len(self.left_calibrator.image_points) or
                len(self.right_calibrator.object_points) != len(self.right_calibrator.image_points)):
            print("❌ 双目标定要求左右图片尺寸、有效图片数及角点数据一致")
            return False

        image_size = (int(self.image_shape[1]), int(self.image_shape[0]))
        left_matrix = self.left_calibrator.camera_matrix.copy()
        left_distortion = self.left_calibrator.dist_coeffs.copy()
        right_matrix = self.right_calibrator.camera_matrix.copy()
        right_distortion = self.right_calibrator.dist_coeffs.copy()
        object_points = self.left_calibrator.object_points
        left_points = self.left_calibrator.image_points
        right_points = self.right_calibrator.image_points
        criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6)

        try:
            if self.model == 'fisheye':
                result = cv2.fisheye.stereoCalibrate(
                    object_points,
                    left_points,
                    right_points,
                    left_matrix,
                    left_distortion,
                    right_matrix,
                    right_distortion,
                    image_size,
                    flags=cv2.fisheye.CALIB_FIX_INTRINSIC,
                    criteria=criteria
                )
                # fisheye.stereoCalibrate 返回 (rms, K1, D1, K2, D2, R, T, rvecs, tvecs)
                error, _, _, _, _, rotation, translation = result[:7]
                rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
                translation = np.asarray(translation, dtype=np.float64).reshape(3, 1)
                skew_translation = np.array([
                    [0.0, -translation[2, 0], translation[1, 0]],
                    [translation[2, 0], 0.0, -translation[0, 0]],
                    [-translation[1, 0], translation[0, 0], 0.0]
                ])
                essential = skew_translation @ rotation
                fundamental = np.linalg.inv(right_matrix).T @ essential @ np.linalg.inv(left_matrix)
            else:
                (error, _, _, _, _, rotation, translation,
                 essential, fundamental) = cv2.stereoCalibrate(
                    object_points,
                    left_points,
                    right_points,
                    left_matrix,
                    left_distortion,
                    right_matrix,
                    right_distortion,
                    image_size,
                    flags=cv2.CALIB_FIX_INTRINSIC,
                    criteria=criteria
                )

            if self.model == 'fisheye':
                rectification_left, rectification_right, projection_left, projection_right, disparity_to_depth = (
                    cv2.fisheye.stereoRectify(
                        left_matrix,
                        left_distortion,
                        right_matrix,
                        right_distortion,
                        image_size,
                        rotation,
                        translation,
                        flags=cv2.fisheye.CALIB_ZERO_DISPARITY,
                        newImageSize=image_size,
                        balance=0.0,
                        fov_scale=1.0
                    )
                )
            else:
                (rectification_left, rectification_right, projection_left,
                 projection_right, disparity_to_depth, _, _) = cv2.stereoRectify(
                    left_matrix,
                    left_distortion,
                    right_matrix,
                    right_distortion,
                    image_size,
                    rotation,
                    translation,
                    flags=cv2.CALIB_ZERO_DISPARITY,
                    alpha=0
                )
        except (cv2.error, ValueError, np.linalg.LinAlgError) as error:
            print(f"❌ 双目标定失败: {error}")
            return False

        if not np.isfinite(error):
            print("❌ 双目标定返回了无效的 RMS")
            return False

        self.reprojection_error = float(error)
        self.rotation = rotation
        self.translation = translation
        self.essential_matrix = essential
        self.fundamental_matrix = fundamental
        self.rectification_left = rectification_left
        self.rectification_right = rectification_right
        self.projection_left = projection_left
        self.projection_right = projection_right
        self.disparity_to_depth = disparity_to_depth
        return True

    def acceptance_passed(self):
        """判断双目 RMS 是否达到现有 1.0 像素验收线。"""
        return self.reprojection_error is not None and self.reprojection_error <= self.max_rms_error

    def rectify_pair(self, left_image, right_image):
        """对一对图像去畸变并执行极线校正。"""
        if self.rotation is None:
            raise RuntimeError("请先执行双目标定")
        if left_image.shape[:2] != self.image_shape or right_image.shape[:2] != self.image_shape:
            raise ValueError("待校正图片尺寸与标定图片不一致")

        if self._maps is None:
            image_size = (int(self.image_shape[1]), int(self.image_shape[0]))
            map_function = (
                cv2.fisheye.initUndistortRectifyMap
                if self.model == 'fisheye' else cv2.initUndistortRectifyMap
            )
            self._maps = (
                map_function(
                    self.left_calibrator.camera_matrix,
                    self.left_calibrator.dist_coeffs,
                    self.rectification_left,
                    self.projection_left,
                    image_size,
                    cv2.CV_16SC2
                ),
                map_function(
                    self.right_calibrator.camera_matrix,
                    self.right_calibrator.dist_coeffs,
                    self.rectification_right,
                    self.projection_right,
                    image_size,
                    cv2.CV_16SC2
                )
            )

        left_map, right_map = self._maps
        return (
            cv2.remap(left_image, *left_map, cv2.INTER_LINEAR),
            cv2.remap(right_image, *right_map, cv2.INTER_LINEAR)
        )

    def get_calibration_result(self):
        """返回可序列化的双目标定结果。"""
        if self.rotation is None:
            return None

        return {
            'model': 'stereo',
            'camera_model': self.model,
            'distortion_model': self.left_calibrator.distortion_model,
            'image_shape': list(self.image_shape),
            'pattern_size': list(self.left_calibrator.pattern_size),
            'square_size': self.left_calibrator.square_size,
            'num_pairs': len(self.left_calibrator.image_points),
            'left_camera': self.left_calibrator.get_calibration_result(),
            'right_camera': self.right_calibrator.get_calibration_result(),
            'R': self.rotation.tolist(),
            'T': self.translation.reshape(-1).tolist(),
            'E': self.essential_matrix.tolist(),
            'F': self.fundamental_matrix.tolist(),
            'F_coordinates': 'undistorted pixel coordinates',
            'R1': self.rectification_left.tolist(),
            'R2': self.rectification_right.tolist(),
            'P1': self.projection_left.tolist(),
            'P2': self.projection_right.tolist(),
            'Q': self.disparity_to_depth.tolist(),
            'baseline': float(np.linalg.norm(self.translation)),
            'reprojection_error': self.reprojection_error,
            'acceptance_passed': bool(self.acceptance_passed()),
            'acceptance_criteria': {'max_reprojection_error': self.max_rms_error}
        }

    def save_result(self, output_path):
        """保存 JSON 标定结果。"""
        result = self.get_calibration_result()
        if result is None:
            return False
        try:
            with open(output_path, 'w', encoding='utf-8') as file:
                json.dump(result, file, indent=2, ensure_ascii=False)
            print(f"💾 双目标定结果已保存: {output_path}")
            return True
        except (OSError, TypeError, ValueError) as error:
            print(f"❌ 保存双目标定结果失败: {error}")
            return False

    def save_report(self, output_path):
        """保存双目标定文本报告。"""
        result = self.get_calibration_result()
        if result is None:
            return False

        status = 'PASSED' if self.acceptance_passed() else 'FAILED (result saved for diagnosis)'
        report = [
            'STEREO CAMERA CALIBRATION REPORT',
            '=' * 60,
            f"Camera model: {self.model}",
            f"Image resolution: {self.image_shape[1]} x {self.image_shape[0]}",
            f"Valid image pairs: {len(self.left_calibrator.image_points)}",
            f"Pattern size: {self.left_calibrator.pattern_size[0]} x {self.left_calibrator.pattern_size[1]}",
            f"Square size: {self.left_calibrator.square_size}",
            '',
            f"Stereo reprojection RMS: {self.reprojection_error:.6f} pixels",
            f"Acceptance (<= {self.max_rms_error:.1f} px): {status}",
            f"Baseline: {result['baseline']:.6f} square-size units",
            f"Left mono RMS: {self.left_calibrator.reprojection_error:.6f} pixels",
            f"Right mono RMS: {self.right_calibrator.reprojection_error:.6f} pixels",
            '',
            'R (right camera rotation):',
            np.array2string(self.rotation, precision=8),
            'T (right camera translation):',
            np.array2string(self.translation.reshape(-1), precision=8),
            '',
            'Fundamental matrix F is for undistorted pixel coordinates.',
            'Rectification matrices and P1/P2/Q are included in the JSON file.'
        ]
        try:
            with open(output_path, 'w', encoding='utf-8') as file:
                file.write('\n'.join(report) + '\n')
            print(f"📝 双目标定报告已保存: {output_path}")
            return True
        except OSError as error:
            print(f"❌ 保存双目标定报告失败: {error}")
            return False
