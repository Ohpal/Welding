"""
영상처리부 (특허 부품 번호: 20)
- 입력 영상을 그레이스케일로 변환
- 픽셀값 정규화 및 거리 환산
- Beer-Lambert 법칙 적용을 위한 기준선(I₀) 관리
- 스파크 마스킹: 용접 불꽃 영역을 제외하고 농도 계산
- HSV 색상 분석: 흰색 배경에서도 흄의 색상 특성으로 감지
"""

import cv2
import numpy as np
from collections import deque
import config

# 스파크/불꽃 마스킹 임계값
SPARK_BRIGHTNESS_THRESH = 240   # 이 밝기 이상은 불꽃으로 간주
SPARK_DILATE_KERNEL     = 15    # 불꽃 주변 팽창 범위 (블룸 제거)

# HSV 기반 흄 감지 범위 (회색~갈색 연기)
# H: 0~180 (OpenCV), S: 0~255, V: 0~255
FUME_HSV_LOWER = np.array([0,   0,  60])   # 어두운 회색 연기
FUME_HSV_UPPER = np.array([180, 80, 200])  # 밝은 회색 연기 (채도 낮음)

# 흰색 배경 판단 기준
WHITE_BG_MEAN_THRESH = 0.75     # 기준선 평균 밝기 > 이 값이면 밝은 배경


class ImageProcessor:
    """
    특허 도면 2, 3 구현 (개선판):
    - 원본 영상 → 그레이스케일 → 픽셀 정규화
    - 기준선 프레임(I₀) 지수이동평균 유지
    - 스파크 마스킹: 불꽃 픽셀 + 주변 블룸 영역 제외
    - HSV 색상 채널: 흰색 배경에서 저채도 연기 감지
    - 픽셀 좌표계(X, Y, Z) 산출 (Z = 농도값)
    """

    def __init__(self):
        self._baseline: np.ndarray | None = None
        self._baseline_hsv: np.ndarray | None = None   # HSV 기준선 (H×W×3)
        self._baseline_count: int = 0
        self._frame_buffer: deque = deque(maxlen=config.BASELINE_FRAMES)
        self._frame_buffer_bgr: deque = deque(maxlen=config.BASELINE_FRAMES)
        self._welding_active: bool = False
        self._is_bright_background: bool = False

    # ──────────────────────────────────────────────
    # 공개 인터페이스
    # ──────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> dict:
        """
        한 프레임을 처리하여 필요한 모든 중간 결과 반환.

        Returns:
            dict with keys:
                gray         : 그레이스케일 영상 (H×W, uint8)
                normalized   : 정규화 영상 (H×W, float32, 0~1)
                baseline     : 현재 기준선 I₀ (H×W, float32)
                diff         : 기준선 대비 차이 영상 (H×W, float32)
                spark_mask   : 스파크/불꽃 마스크 (H×W, bool)
                hsv_fume_mask: HSV 기반 흄 마스크 (H×W, float32, 0~1)
                ready        : 기준선 수집 완료 여부
        """
        gray = self._to_gray(frame)
        norm = gray.astype(np.float32) / 255.0

        # 스파크 마스크 생성 (불꽃 + 주변 블룸 영역)
        spark_mask = self._create_spark_mask(gray)

        # 스파크 영역을 제외하고 기준선 업데이트
        self._update_baseline(norm, spark_mask, frame)

        if self._baseline is None:
            return {
                "gray": gray,
                "normalized": norm,
                "baseline": None,
                "diff": None,
                "spark_mask": spark_mask,
                "hsv_fume_mask": None,
                "ready": False,
            }

        # Beer-Lambert 차이: 스파크 영역은 0으로 마스킹
        diff = self._compute_diff(norm, spark_mask)

        # HSV 색상 기반 흄 감지 (밝은 배경 보완)
        hsv_fume = self._hsv_fume_detection(frame, spark_mask)

        return {
            "gray": gray,
            "normalized": norm,
            "baseline": self._baseline.copy(),
            "diff": diff,
            "spark_mask": spark_mask,
            "hsv_fume_mask": hsv_fume,
            "ready": True,
        }

    def set_welding_active(self, active: bool):
        """용접 시작/종료 상태 설정."""
        if self._welding_active and not active:
            self._welding_active = False
        elif not self._welding_active and active:
            self._welding_active = True

    def reset_baseline(self):
        """기준선 초기화 (새로운 용접 작업 시작 전 호출)."""
        self._baseline = None
        self._baseline_hsv = None
        self._baseline_count = 0
        self._frame_buffer.clear()
        self._frame_buffer_bgr.clear()
        self._is_bright_background = False

    @property
    def baseline_ready(self) -> bool:
        return self._baseline is not None

    @property
    def baseline(self) -> np.ndarray | None:
        return self._baseline

    @property
    def is_bright_background(self) -> bool:
        return self._is_bright_background

    # ──────────────────────────────────────────────
    # 스파크 마스킹
    # ──────────────────────────────────────────────

    @staticmethod
    def _create_spark_mask(gray: np.ndarray) -> np.ndarray:
        """
        용접 불꽃/스파크 영역 마스크 생성.
        - 극도로 밝은 픽셀(>240)을 스파크로 판정
        - 주변 블룸(빛번짐) 영역까지 팽창하여 제외

        Returns:
            bool mask (H×W) — True = 스파크 영역 (농도 계산 제외)
        """
        bright = gray > SPARK_BRIGHTNESS_THRESH

        if not np.any(bright):
            return np.zeros_like(gray, dtype=bool)

        # 모폴로지 팽창: 불꽃 주변 블룸까지 커버
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (SPARK_DILATE_KERNEL, SPARK_DILATE_KERNEL)
        )
        dilated = cv2.dilate(bright.astype(np.uint8), kernel, iterations=2)
        return dilated.astype(bool)

    # ──────────────────────────────────────────────
    # HSV 색상 기반 흄 감지
    # ──────────────────────────────────────────────

    def _hsv_fume_detection(self, frame: np.ndarray, spark_mask: np.ndarray) -> np.ndarray:
        """
        HSV 색공간에서 흄 특성 감지.

        흄의 색상 특성:
        - 낮은 채도(S): 회색~흰색 계열 연기
        - 중간 밝기(V): 배경보다 약간 어둡거나 비슷
        - 색상(H): 무채색이라 H 값은 불안정 → S로 판별

        흰색 배경에서의 핵심 차이:
        - 흰색 배경: S ≈ 0, V ≈ 255
        - 흄:        S ≈ 5~60, V ≈ 100~220 (배경보다 V가 약간 낮음)

        Returns:
            float32 mask (H×W, 0~1) — 흄 확률 맵
        """
        if frame.ndim != 3:
            return np.zeros(frame.shape[:2], dtype=np.float32)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 기본 HSV 범위 마스크: 저채도 중밝기 영역
        in_range = cv2.inRange(hsv, FUME_HSV_LOWER, FUME_HSV_UPPER)
        fume_prob = in_range.astype(np.float32) / 255.0

        # 기준선 HSV 대비 변화 감지 (채도 증가 = 흄 유입)
        if self._baseline_hsv is not None:
            hsv_f = hsv.astype(np.float32)
            base_f = self._baseline_hsv.astype(np.float32)

            # V 채널 감소량 (흄이 빛을 차단)
            v_drop = (base_f[:, :, 2] - hsv_f[:, :, 2]) / 255.0
            v_drop = np.clip(v_drop, 0, 1)

            # S 채널 변화 (흄은 약간의 채도를 가짐)
            s_change = np.abs(hsv_f[:, :, 1] - base_f[:, :, 1]) / 255.0

            # 밝은 배경에서는 V 감소에 더 높은 가중치
            if self._is_bright_background:
                hsv_score = 0.6 * v_drop + 0.3 * s_change + 0.1 * fume_prob
            else:
                hsv_score = 0.3 * v_drop + 0.2 * s_change + 0.5 * fume_prob

            fume_prob = np.clip(hsv_score, 0, 1)

        # 스파크 영역 제외
        fume_prob[spark_mask] = 0.0

        # 작은 노이즈 제거
        fume_uint8 = (fume_prob * 255).astype(np.uint8)
        fume_uint8 = cv2.morphologyEx(
            fume_uint8, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        return fume_uint8.astype(np.float32) / 255.0

    # ──────────────────────────────────────────────
    # 내부 메서드
    # ──────────────────────────────────────────────

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        """BGR 또는 그레이 입력을 그레이스케일로 변환."""
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame.copy()

    def _update_baseline(self, norm: np.ndarray, spark_mask: np.ndarray,
                         frame_bgr: np.ndarray):
        """
        기준선(I₀) 업데이트.
        - 스파크 프레임은 기준선 수집에서 제외
        - 용접 비활성 상태에서만 갱신
        """
        # 스파크가 너무 많은 프레임은 기준선 수집 스킵
        spark_ratio = np.mean(spark_mask) if spark_mask is not None else 0
        is_spark_frame = spark_ratio > 0.01  # 1% 이상 스파크

        if not self._welding_active and not is_spark_frame:
            self._frame_buffer.append(norm)
            if frame_bgr.ndim == 3:
                self._frame_buffer_bgr.append(frame_bgr.copy())

        if self._baseline is None:
            if len(self._frame_buffer) >= config.BASELINE_FRAMES:
                self._baseline = np.mean(list(self._frame_buffer), axis=0)
                self._baseline_count = len(self._frame_buffer)
                # 밝은 배경 판단
                self._is_bright_background = float(self._baseline.mean()) > WHITE_BG_MEAN_THRESH
                if self._is_bright_background:
                    print("[ImageProcessor] 밝은 배경 감지 → HSV 가중치 강화")
                # HSV 기준선 생성
                if self._frame_buffer_bgr:
                    bgr_stack = np.array(list(self._frame_buffer_bgr))
                    mean_bgr = np.mean(bgr_stack, axis=0).astype(np.uint8)
                    self._baseline_hsv = cv2.cvtColor(mean_bgr, cv2.COLOR_BGR2HSV)
        else:
            if not self._welding_active and not is_spark_frame:
                alpha = config.BASELINE_ALPHA
                self._baseline = (1 - alpha) * self._baseline + alpha * norm
                # HSV 기준선도 갱신
                if self._baseline_hsv is not None and frame_bgr.ndim == 3:
                    hsv_new = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
                    self._baseline_hsv = cv2.addWeighted(
                        self._baseline_hsv, 1 - alpha, hsv_new, alpha, 0
                    )

    def _compute_diff(self, norm: np.ndarray, spark_mask: np.ndarray) -> np.ndarray:
        """
        정규화 영상과 기준선의 차이 계산.
        - 스파크 영역은 0으로 마스킹 (불꽃 ≠ 흄)
        - 밝은 배경에서는 CLAHE 보정 후 차이 계산
        """
        if self._is_bright_background:
            # 밝은 배경: CLAHE로 대비 향상 후 차이 계산
            norm_enhanced = self._enhance_contrast(norm)
            base_enhanced = self._enhance_contrast(self._baseline)
            diff = base_enhanced - norm_enhanced
        else:
            diff = self._baseline - norm

        diff = np.clip(diff, 0, 1)

        # 스파크 영역 제로 마스킹
        if spark_mask is not None:
            diff[spark_mask] = 0.0

        return diff

    @staticmethod
    def _enhance_contrast(norm_img: np.ndarray) -> np.ndarray:
        """CLAHE를 float 영상에 적용하여 대비 향상."""
        uint8_img = (np.clip(norm_img, 0, 1) * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(uint8_img)
        return enhanced.astype(np.float32) / 255.0

    # ──────────────────────────────────────────────
    # 유틸리티
    # ──────────────────────────────────────────────

    @staticmethod
    def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """노이즈 제거용 가우시안 블러."""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    @staticmethod
    def apply_clahe(gray: np.ndarray) -> np.ndarray:
        """CLAHE로 명암 대비 향상."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    @staticmethod
    def crop_roi(image: np.ndarray, bbox: tuple) -> np.ndarray:
        """
        바운딩 박스 영역 추출.
        bbox: (x1, y1, x2, y2)
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        x1 = max(0, int(x1));  y1 = max(0, int(y1))
        x2 = min(w, int(x2));  y2 = min(h, int(y2))
        return image[y1:y2, x1:x2]

    @staticmethod
    def pixel_to_xyz(diff_image: np.ndarray, scale: float = config.CONCENTRATION_SCALE) -> np.ndarray:
        """
        특허 도면 3 구현: 픽셀(X, Y)별 농도값 Z 산출.
        diff_image: 차이 영상 (H×W, float32, 0~1)
        반환: Z 맵 (H×W, float32) — 각 픽셀의 상대 농도
        """
        eps = 1e-7
        z_map = -np.log(np.maximum(1.0 - diff_image, eps)) * scale
        return z_map
