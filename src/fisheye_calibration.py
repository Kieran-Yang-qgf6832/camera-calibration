"""
鱼眼相机标定核心模块
"""
import cv2
import numpy as np
import json

from utils import create_object_points, check_image_shapes


class FisheyeCalibrator:
    """基于 Kannala-Brandt 模型的鱼眼相机标定类"""

    model = "fisheye"
    distortion_model = "kannala_brandt"
    min_images = 10
    edge_radius_ratio = 0.7
    fov_scale = 1.0
    max_rms_error = 1.0
    max_edge_rms_error = 1.5

    def __init__(self, pattern_size=(8, 6), square_size=1.0):
        """
        初始化鱼眼标定器

        Args:
            pattern_size: 棋盘格大小 (宽, 高)
            square_size: 棋盘格单位尺寸
        """
        self.pattern_size = pattern_size
        self.square_size = square_size
        self.pattern_points = create_object_points(pattern_size, square_size)
        self.pattern_points = np.asarray(self.pattern_points, dtype=np.float64).reshape(-1, 1, 3)

        self.object_points = []
        self.image_points = []
        self.image_shapes = []
        self.image_shape = None

        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        self.reprojection_error = None
        self.per_image_errors = []
        self.edge_rms_error = None
        self.num_points = 0
        self.num_edge_points = 0

        self.undistort_camera_matrix = None

        self.detection_methods = []
        self.failed_images = []
        self.check_cond_disabled = False

    def add_corners(self, image_corners, image_shape):
        """
        添加检测到的角点

        Args:
            image_corners: 检测到的角点坐标
            image_shape: 图像尺寸 (height, width)
        """
        corners = np.asarray(image_corners, dtype=np.float64).reshape(-1, 1, 2)
        self.object_points.append(self.pattern_points)
        self.image_points.append(corners)
        self.image_shapes.append((int(image_shape[0]), int(image_shape[1])))
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))

    def calibrate(self):
        """
        执行鱼眼标定

        Returns:
            标定是否成功
        """
        print("\n📐 开始鱼眼相机标定...")

        if len(self.object_points) < self.min_images:
            print(f"❌ 错误: 鱼眼标定至少需要 {self.min_images} 张有效图片")
            print(f"💡 当前有效图片数: {len(self.object_points)}")
            return False

        shapes_consistent, unique_shapes = check_image_shapes(self.image_shapes)
        if not shapes_consistent:
            print("❌ 错误: 鱼眼标定要求所有有效图片分辨率一致")
            print(f"💡 当前分辨率: {unique_shapes}")
            return False

        image_size = (int(self.image_shape[1]), int(self.image_shape[0]))
        camera_matrix = np.eye(3, dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6)

        base_flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        strict_flags = base_flags | cv2.fisheye.CALIB_CHECK_COND

        calibration = None
        try:
            calibration = cv2.fisheye.calibrate(
                self.object_points,
                self.image_points,
                image_size,
                camera_matrix,
                dist_coeffs,
                flags=strict_flags,
                criteria=criteria
            )
        except cv2.error as error:
            print("⚠️ 严格模式标定失败，关闭 CHECK_COND 后重试")
            print(f"   原因: {str(error).splitlines()[-1]}")
            self.check_cond_disabled = True

        if calibration is None:
            try:
                calibration = cv2.fisheye.calibrate(
                    self.object_points,
                    self.image_points,
                    image_size,
                    camera_matrix,
                    dist_coeffs,
                    flags=base_flags,
                    criteria=criteria
                )
            except Exception as error:
                print(f"❌ 鱼眼标定失败: {error}")
                return False

        ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibration

        if ret is None:
            print("❌ 鱼眼标定失败")
            return False

        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.rvecs = rvecs
        self.tvecs = tvecs

        self._calculate_errors()
        self.reprojection_error = float(ret)

        print("✅ 鱼眼标定成功！")
        return True

    def _calculate_errors(self):
        """计算每图重投影误差与边缘区域误差"""
        height, width = self.image_shape
        center = np.array([width / 2.0, height / 2.0], dtype=np.float64)
        half_diagonal = 0.5 * float(np.hypot(width, height))
        edge_limit = self.edge_radius_ratio * half_diagonal

        self.per_image_errors = []
        total_squared_error = 0.0
        total_points = 0
        edge_squared_error = 0.0
        edge_points = 0

        for index in range(len(self.object_points)):
            projected, _ = cv2.fisheye.projectPoints(
                self.object_points[index],
                self.rvecs[index],
                self.tvecs[index],
                self.camera_matrix,
                self.dist_coeffs
            )

            observed = self.image_points[index].reshape(-1, 2)
            projected = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
            differences = observed - projected
            squared_errors = np.sum(differences ** 2, axis=1)

            image_rms = float(np.sqrt(np.mean(squared_errors)))
            self.per_image_errors.append(image_rms)

            total_squared_error += float(np.sum(squared_errors))
            total_points += len(squared_errors)

            radius = np.linalg.norm(observed - center, axis=1)
            edge_mask = radius > edge_limit
            edge_squared_error += float(np.sum(squared_errors[edge_mask]))
            edge_points += int(np.sum(edge_mask))

        self.num_points = total_points
        self.num_edge_points = edge_points

        if total_points > 0:
            self.reprojection_error = float(np.sqrt(total_squared_error / total_points))

        if edge_points > 0:
            self.edge_rms_error = float(np.sqrt(edge_squared_error / edge_points))
        else:
            self.edge_rms_error = None

        print(f"📊 平均重投影误差 (RMS): {self.reprojection_error:.4f} 像素")
        if self.edge_rms_error is not None:
            print(f"📊 边缘区域 RMS: {self.edge_rms_error:.4f} 像素 ({self.num_edge_points} 个点)")
        else:
            print("⚠️ 没有角点落在边缘区域，无法计算边缘 RMS")

    def acceptance_passed(self):
        """判断结果是否达到验收标准"""
        if self.reprojection_error is None or self.edge_rms_error is None:
            return False

        return (
            self.reprojection_error <= self.max_rms_error and
            self.edge_rms_error <= self.max_edge_rms_error
        )

    def compute_undistort_matrix(self):
        """
        计算去畸变使用的新相机矩阵

        Returns:
            新相机矩阵，失败时返回 None
        """
        if self.camera_matrix is None:
            print("❌ 没有标定结果，无法计算去畸变矩阵")
            return None

        image_size = (int(self.image_shape[1]), int(self.image_shape[0]))
        rotation = np.eye(3, dtype=np.float64)

        self.undistort_camera_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            self.camera_matrix,
            self.dist_coeffs,
            image_size,
            rotation,
            None,
            0.0,
            image_size,
            self.fov_scale
        )

        return self.undistort_camera_matrix

    def undistort_image(self, image):
        """
        对图像执行鱼眼去畸变

        Args:
            image: 输入图像

        Returns:
            去畸变后的图像
        """
        if self.undistort_camera_matrix is None:
            self.compute_undistort_matrix()

        image_size = (int(self.image_shape[1]), int(self.image_shape[0]))
        return cv2.fisheye.undistortImage(
            image,
            self.camera_matrix,
            self.dist_coeffs,
            Knew=self.undistort_camera_matrix,
            new_size=image_size
        )

    def get_calibration_result(self):
        """获取标定结果"""
        if self.camera_matrix is None:
            return None

        classic_fallback = any(
            item.get('method') == 'classic' for item in self.detection_methods
        )

        result = {
            'model': self.model,
            'distortion_model': self.distortion_model,
            'camera_matrix': self.camera_matrix.tolist(),
            'distortion_coefficients': self.dist_coeffs.flatten().tolist(),
            'reprojection_error': float(self.reprojection_error),
            'per_image_errors': [float(value) for value in self.per_image_errors],
            'edge_rms_error': None if self.edge_rms_error is None else float(self.edge_rms_error),
            'num_points': self.num_points,
            'num_edge_points': self.num_edge_points,
            'pattern_size': list(self.pattern_size),
            'square_size': self.square_size,
            'image_shape': list(self.image_shape),
            'fov_scale': self.fov_scale,
            'detection_methods': self.detection_methods,
            'failed_images': self.failed_images,
            'fallback_used': bool(classic_fallback or self.check_cond_disabled),
            'check_cond_disabled': self.check_cond_disabled,
            'acceptance_passed': bool(self.acceptance_passed()),
            'acceptance_criteria': {
                'max_rms_error': self.max_rms_error,
                'max_edge_rms_error': self.max_edge_rms_error,
                'edge_radius_ratio': self.edge_radius_ratio
            }
        }

        if self.undistort_camera_matrix is not None:
            result['undistort_camera_matrix'] = self.undistort_camera_matrix.tolist()

        return result

    def save_result(self, output_path):
        """
        保存标定结果到文件

        Args:
            output_path: 输出文件路径
        """
        result = self.get_calibration_result()

        if result is None:
            print("❌ 没有标定结果可保存")
            return False

        try:
            with open(output_path, 'w', encoding='utf-8') as file:
                json.dump(result, file, indent=2, ensure_ascii=False)
            print(f"💾 标定结果已保存: {output_path}")
            return True
        except Exception as error:
            print(f"❌ 保存结果失败: {error}")
            return False

    def print_calibration_result(self):
        """打印标定结果"""
        if self.camera_matrix is None:
            print("❌ 没有标定结果")
            return

        coefficients = self.dist_coeffs.flatten()

        print("\n" + "=" * 50)
        print("🎥 鱼眼相机标定结果")
        print("=" * 50)

        print("\n📷 相机内参矩阵:")
        print(self.camera_matrix)

        print("\n🔧 畸变系数 (Kannala-Brandt):")
        print(f"  k1 = {coefficients[0]:.8f}")
        print(f"  k2 = {coefficients[1]:.8f}")
        print(f"  k3 = {coefficients[2]:.8f}")
        print(f"  k4 = {coefficients[3]:.8f}")

        print(f"\n📊 重投影误差 (RMS): {self.reprojection_error:.4f} 像素")
        if self.edge_rms_error is not None:
            print(f"📊 边缘区域 RMS: {self.edge_rms_error:.4f} 像素")

        if self.acceptance_passed():
            print("✅ 达到验收标准")
        else:
            print(
                "⚠️ 未达到验收标准 "
                f"(全局 RMS ≤ {self.max_rms_error:.1f}, 边缘 RMS ≤ {self.max_edge_rms_error:.1f})"
            )
            print("⚠️ 本次结果仅供参考，请检查镜头、采集覆盖和数据质量")

        if self.check_cond_disabled:
            print("⚠️ 本次标定未启用条件数检查")

        print(f"\n📐 使用图片数: {len(self.object_points)}")
        print(f"📏 图像分辨率: {self.image_shape[1]}x{self.image_shape[0]}")

        print("\n" + "=" * 50)