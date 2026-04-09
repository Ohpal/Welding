"""
농도산출부 (특허 부품 번호: 30)
- 영상처리 결과에서 용접 흄 농도를 실시간 산출
- Beer-Lambert 법칙 + 그라디언트 기반 방법 + HSV 색상 채널 융합
- 스파크 마스킹: 불꽃 영역 제외 후 농도 계산
- ROI(관심 영역) 내 픽셀별 Z맵 → 대표 농도값 산출
"""

import numpy as np
from collections import deque
import config
from image_processor import ImageProcessor

# HSV 채널의 가중치 (밝은 배경 / 일반 배경)
HSV_WEIGHT_BRIGHT = 0.45   # 밝은 배경에서 HSV 채널 비중 ↑
HSV_WEIGHT_NORMAL = 0.15   # 일반 배경에서 HSV 채널 비중


class ConcentrationCalculator:
    """
    특허 청구항 2, 도면 2·3 구현 (개선판):

    알고리즘:
    1. 그레이스케일 영상의 픽셀 (X, Y) 좌표별 밝기값 분석
    2. Beer-Lambert: C ∝ -ln(I / I₀)  — 스파크 영역 마스킹
    3. 그라디언트 기준선: 인접 픽셀 밝기 기울기로 흄 경계 검출
    4. HSV 색상 채널: 저채도 연기 영역 감지 (흰색 배경 대응)
    5. 세 채널 적응형 가중 평균으로 최종 농도 산출
    """

    def __init__(self):
        self._image_processor = ImageProcessor()
        self._concentration_history: deque = deque(maxlen=300)  # 약 10초 이력
        self._frame_count: int = 0
        self._current_concentration: float = 0.0
        self._current_z_map: np.ndarray | None = None

    # ──────────────────────────────────────────────
    # 공개 인터페이스
    # ──────────────────────────────────────────────

    def update(self, frame: np.ndarray, roi_bbox: tuple | None = None) -> dict:
        """
        새 프레임으로 농도 산출.

        Args:
            frame    : BGR 또는 그레이 영상
            roi_bbox : YOLO 탐지 박스 (x1, y1, x2, y2). None이면 전체 영상.

        Returns:
            dict:
                concentration  : 현재 프레임 대표 농도 (상대값)
                z_map          : 픽셀별 농도 맵 (H×W float32)
                max_conc       : ROI 내 최대 농도
                mean_conc      : ROI 내 평균 농도
                baseline_ready : 기준선 수집 완료 여부
                processed      : ImageProcessor 중간 결과
        """
        self._frame_count += 1

        # 1. 영상처리부 처리 (스파크 마스킹 + HSV 포함)
        proc = self._image_processor.process(frame)

        if not proc["ready"]:
            return {
                "concentration": 0.0,
                "z_map": None,
                "max_conc": 0.0,
                "mean_conc": 0.0,
                "baseline_ready": False,
                "processed": proc,
            }

        spark_mask = proc["spark_mask"]
        hsv_fume   = proc["hsv_fume_mask"]

        # 2. 가우시안 블러로 노이즈 제거
        diff_smooth = self._image_processor.apply_gaussian_blur(
            proc["diff"], kernel_size=5
        )
        # 스파크 영역은 이미 diff에서 0으로 마스킹됨

        # 3. 픽셀별 Z맵 산출 (Beer-Lambert 기반)
        z_beer = ImageProcessor.pixel_to_xyz(diff_smooth)

        # 4. 그라디언트 기준선 방법
        z_gradient = self._gradient_baseline_method(
            proc["normalized"], proc["baseline"], spark_mask
        )

        # 5. HSV 색상 채널 → 농도값 변환
        z_hsv = np.zeros_like(z_beer)
        if hsv_fume is not None:
            z_hsv = hsv_fume * config.MAX_CONCENTRATION

        # 6. 적응형 3채널 융합
        #    밝은 배경 → HSV 가중치 높이고 Beer-Lambert 가중치 낮춤
        if self._image_processor.is_bright_background:
            w_hsv = HSV_WEIGHT_BRIGHT
        else:
            w_hsv = HSV_WEIGHT_NORMAL

        w_grad = config.GRADIENT_WEIGHT * (1.0 - w_hsv)
        w_beer = (1.0 - config.GRADIENT_WEIGHT) * (1.0 - w_hsv)

        z_map = w_grad * z_gradient + w_beer * z_beer + w_hsv * z_hsv
        z_map = np.clip(z_map, 0, config.MAX_CONCENTRATION)

        # 스파크 영역 최종 제거
        if spark_mask is not None:
            z_map[spark_mask] = 0.0

        self._current_z_map = z_map

        # 7. ROI 내 농도 통계 (스파크 제외 픽셀만)
        concentration, max_conc, mean_conc = self._compute_roi_stats(
            z_map, roi_bbox, spark_mask
        )

        self._current_concentration = concentration
        self._concentration_history.append(concentration)

        return {
            "concentration": concentration,
            "z_map": z_map,
            "max_conc": max_conc,
            "mean_conc": mean_conc,
            "baseline_ready": True,
            "processed": proc,
        }

    @staticmethod
    def _compute_roi_stats(
        z_map: np.ndarray,
        roi_bbox: tuple | None,
        spark_mask: np.ndarray | None,
    ) -> tuple:
        """ROI 내 스파크 제외 픽셀에서 농도 통계 산출."""
        if roi_bbox is not None:
            x1, y1, x2, y2 = roi_bbox
            h, w_img = z_map.shape
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w_img, int(x2)), min(h, int(y2))
            roi_z = z_map[y1:y2, x1:x2]
            roi_mask = spark_mask[y1:y2, x1:x2] if spark_mask is not None else None
        else:
            roi_z = z_map
            roi_mask = spark_mask

        # 스파크 영역 제외 후 통계
        if roi_mask is not None:
            valid = roi_z[~roi_mask]
        else:
            valid = roi_z.flatten()

        if valid.size == 0:
            return 0.0, 0.0, 0.0

        # 대표 농도: 상위 10% 픽셀 평균 (고농도 영역 강조)
        thresh = np.percentile(valid, 90)
        high_pixels = valid[valid >= thresh]
        concentration = float(high_pixels.mean()) if high_pixels.size > 0 else 0.0
        mean_conc = float(valid.mean())
        max_conc = float(valid.max())
        return concentration, max_conc, mean_conc

    def set_welding_active(self, active: bool):
        self._image_processor.set_welding_active(active)

    def reset_baseline(self):
        self._image_processor.reset_baseline()
        self._concentration_history.clear()
        self._current_concentration = 0.0

    # ──────────────────────────────────────────────
    # 프로퍼티
    # ──────────────────────────────────────────────

    @property
    def current_concentration(self) -> float:
        return self._current_concentration

    @property
    def concentration_history(self) -> list:
        return list(self._concentration_history)

    @property
    def image_processor(self) -> ImageProcessor:
        return self._image_processor

    @property
    def current_z_map(self) -> np.ndarray | None:
        return self._current_z_map

    # ──────────────────────────────────────────────
    # 그라디언트 기준선 방법 (특허 청구항 2)
    # ──────────────────────────────────────────────

    @staticmethod
    def _gradient_baseline_method(
        norm: np.ndarray, baseline: np.ndarray,
        spark_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        그라디언트 기준선(Gradient-Baseline) 방법:
        - 흄이 없는 참조 영역에서 기준 그라디언트를 계산
        - 현재 프레임의 그라디언트와 비교하여 흄에 의한 변화 추출
        - 그라디언트 변화가 큰 영역 = 흄 경계 = 높은 농도
        - 스파크 영역의 극단적 그라디언트는 제외

        Z(x,y) = |∇I(x,y)| 에서 기준선 ∇I₀(x,y)를 뺀 값의 누적
        """
        import cv2

        def sobel_mag(img: np.ndarray) -> np.ndarray:
            img8 = (img * 255).astype(np.uint8)
            gx = cv2.Sobel(img8, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(img8, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx ** 2 + gy ** 2) / 255.0
            return mag

        grad_curr = sobel_mag(norm)
        grad_base = sobel_mag(baseline)

        # 기준선 대비 그라디언트 감소 = 흄이 경계를 흐릿하게 만듦
        grad_diff = np.clip(grad_base - grad_curr, 0, 1)

        # 스파크 영역 제외 (불꽃 경계의 극단적 그라디언트 무시)
        if spark_mask is not None:
            grad_diff[spark_mask] = 0.0

        # 누적 방향 적분 (열 방향 누적합으로 레이어별 농도 근사)
        z_gradient = np.cumsum(grad_diff, axis=0)
        z_max = z_gradient.max()
        if z_max > 0:
            z_gradient = z_gradient / z_max * config.MAX_CONCENTRATION

        return z_gradient.astype(np.float32)

    # ──────────────────────────────────────────────
    # 통계 유틸리티
    # ──────────────────────────────────────────────

    def moving_average(self, window: int = 10) -> float:
        """최근 N 프레임의 이동 평균 농도."""
        hist = list(self._concentration_history)
        if not hist:
            return 0.0
        recent = hist[-window:]
        return float(np.mean(recent))

    def get_alert_level(self, concentration: float | None = None) -> str:
        """
        농도 기반 알림 수준 반환.
        Returns: 'safe' | 'warning' | 'danger'
        """
        c = concentration if concentration is not None else self._current_concentration
        if c >= config.ALERT_THRESHOLD_DANGER:
            return "danger"
        if c >= config.ALERT_THRESHOLD_WARN:
            return "warning"
        return "safe"
