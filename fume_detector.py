"""
영상촬영장치 / YOLO 감지부 (특허 부품 번호: 10, 11)
- YOLO 모델로 용접 흄/연기/스파크 영역 탐지
- 스파크 감지로 용접 시작/종료 자동 인식 (특허 청구항 4, 5)
- 탐지 박스를 농도산출부에 ROI로 전달
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import config


@dataclass
class Detection:
    """단일 탐지 결과."""
    bbox: tuple          # (x1, y1, x2, y2) 픽셀 좌표
    confidence: float    # 신뢰도 0~1
    class_id: int        # 클래스 인덱스
    class_name: str      # 클래스 이름
    is_fume: bool = True # 흄/연기 여부 (False면 스파크)


@dataclass
class DetectionResult:
    """프레임 전체 탐지 결과."""
    detections: list = field(default_factory=list)
    fume_bbox: Optional[tuple] = None   # 흄 영역 통합 박스
    spark_detected: bool = False        # 스파크 감지 여부
    welding_active: bool = False        # 용접 진행 중 여부
    frame_idx: int = 0


class FumeDetector:
    """
    특허 청구항 4, 5 구현:

    1. YOLO 모델로 흄/연기/스파크 탐지
    2. 스파크 감지 → 용접 시작 인식
    3. 흄 농도 0으로 돌아오면 용접 종료 인식 (특허 청구항 5)
    4. 커스텀 YOLO 모델 없을 때 Fallback: 밝기 기반 스파크 감지
    """

    def __init__(self):
        self._model = None
        self._model_loaded = False
        self._welding_active = False
        self._spark_frame_count = 0   # 연속 스파크 감지 프레임 수
        self._no_fume_count = 0       # 연속 흄 없음 프레임 수
        self._frame_idx = 0
        self._fume_class_ids: set = set()

        self._load_model()

    # ──────────────────────────────────────────────
    # 모델 로딩
    # ──────────────────────────────────────────────

    def _load_model(self):
        """YOLO 모델 로드. 실패하면 Fallback 모드로 동작."""
        try:
            from ultralytics import YOLO
            self._model = YOLO(config.YOLO_MODEL_PATH)
            self._model_loaded = True
            # 흄 관련 클래스 ID 수집
            names = self._model.names
            self._fume_class_ids = {
                cid for cid, name in names.items()
                if any(kw in name.lower() for kw in config.FUME_CLASS_NAMES)
            }
            print(f"[FumeDetector] YOLO 모델 로드 완료: {config.YOLO_MODEL_PATH}")
            print(f"[FumeDetector] 흄 관련 클래스: {[names[i] for i in self._fume_class_ids]}")
        except Exception as e:
            print(f"[FumeDetector] YOLO 로드 실패: {e}")
            print("[FumeDetector] Fallback 모드 (밝기 기반 스파크 감지) 사용")
            self._model_loaded = False

    # ──────────────────────────────────────────────
    # 탐지 메인
    # ──────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """
        프레임에서 흄/스파크 탐지.

        Args:
            frame: BGR 영상

        Returns:
            DetectionResult
        """
        self._frame_idx += 1
        result = DetectionResult(frame_idx=self._frame_idx)

        if self._model_loaded:
            result = self._yolo_detect(frame, result)
        else:
            result = self._fallback_detect(frame, result)

        # 용접 상태 갱신
        self._update_welding_state(result)
        result.welding_active = self._welding_active

        return result

    # ──────────────────────────────────────────────
    # YOLO 탐지
    # ──────────────────────────────────────────────

    def _yolo_detect(self, frame: np.ndarray, result: DetectionResult) -> DetectionResult:
        """YOLO 모델로 탐지 수행."""
        predictions = self._model(
            frame,
            conf=config.YOLO_CONF_THRESH,
            iou=config.YOLO_IOU_THRESH,
            verbose=False,
        )

        fume_boxes = []
        for pred in predictions:
            boxes = pred.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self._model.names.get(cls_id, str(cls_id))

                is_fume = cls_id in self._fume_class_ids
                is_spark = any(kw in cls_name.lower() for kw in ["spark", "fire", "flame"])

                det = Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                    is_fume=is_fume,
                )
                result.detections.append(det)

                if is_spark:
                    result.spark_detected = True
                if is_fume:
                    fume_boxes.append((x1, y1, x2, y2))

        if fume_boxes:
            result.fume_bbox = self._merge_boxes(fume_boxes)

        return result

    # ──────────────────────────────────────────────
    # Fallback: 밝기 기반 스파크 감지
    # ──────────────────────────────────────────────

    def _fallback_detect(self, frame: np.ndarray, result: DetectionResult) -> DetectionResult:
        """
        YOLO 모델 없을 때 사용하는 밝기 + HSV 기반 스파크/흄 감지.

        흰색 배경 대응:
        - 밝기만으로는 흰배경과 흄을 구분하기 어려움
        - HSV 색공간의 S(채도)+V(밝기) 조합으로 연기 감지
        - 스파크는 BGR 채널에서 R>G>B 패턴 + 극도로 밝은 픽셀
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if frame.ndim == 3 else None

        # ── 1. 스파크 감지: 밝기 + 색상 복합 판정 ──
        spark_mask = gray > 240
        if hsv is not None:
            # 스파크 추가 조건: 높은 V + 높은 S (주황~노란 불꽃)
            spark_color = (hsv[:, :, 2] > 230) & (hsv[:, :, 1] > 50)
            spark_mask = spark_mask | spark_color

        spark_pixels = np.sum(spark_mask)
        if spark_pixels > 50:
            result.spark_detected = True
            ys, xs = np.where(spark_mask)
            x1, y1 = int(xs.min()), int(ys.min())
            x2, y2 = int(xs.max()), int(ys.max())
            result.detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                confidence=min(float(spark_pixels) / gray.size, 1.0),
                class_id=-1,
                class_name="spark_fallback",
                is_fume=False,
            ))

        # ── 2. 흄 감지: HSV 기반 (흰색 배경에서도 동작) ──
        fume_boxes = []

        if hsv is not None:
            # 방법 A: HSV 저채도 + 중간 밝기 → 연기 (어두운/중간 배경)
            fume_mask_a = cv2.inRange(
                hsv,
                np.array([0,   0,  40]),    # 어두운 회색 연기
                np.array([180, 70, 200]),   # 밝은 회색 연기
            )

            # 방법 B: 밝은 배경(흰색)에서 V 채널 감소 영역 감지
            # 흰배경(V≈255)에서 흄이 있으면 V가 150~230 정도로 떨어짐
            mean_v = float(hsv[:, :, 2].mean())
            if mean_v > 180:  # 밝은 배경으로 판단
                v_drop = (hsv[:, :, 2] < (mean_v - 25)).astype(np.uint8) * 255
                # 채도가 매우 낮아야 함 (연기 = 무채색)
                low_sat = (hsv[:, :, 1] < 80).astype(np.uint8) * 255
                fume_mask_b = cv2.bitwise_and(v_drop, low_sat)
                # 두 마스크 합치기
                fume_combined = cv2.bitwise_or(fume_mask_a, fume_mask_b)
            else:
                fume_combined = fume_mask_a
        else:
            # BGR 없으면 밝기 기반 fallback
            _, fume_combined = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

        # 스파크 영역 제거
        if spark_mask is not None:
            # 스파크 + 주변 팽창 영역 제거
            dilated_spark = cv2.dilate(
                spark_mask.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20)),
                iterations=2,
            )
            fume_combined[dilated_spark > 0] = 0

        # 모폴로지로 노이즈 제거 + 영역 통합
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        fume_combined = cv2.morphologyEx(fume_combined, cv2.MORPH_CLOSE, kernel)
        fume_combined = cv2.morphologyEx(fume_combined, cv2.MORPH_OPEN,
                                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        # 윤곽선으로 흄 영역 추출
        contours, _ = cv2.findContours(
            fume_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1500:  # 최소 면적
                rx, ry, rw, rh = cv2.boundingRect(cnt)
                fume_boxes.append((rx, ry, rx + rw, ry + rh))
                result.detections.append(Detection(
                    bbox=(rx, ry, rx + rw, ry + rh),
                    confidence=min(area / gray.size * 10, 1.0),
                    class_id=-2,
                    class_name="fume_fallback",
                    is_fume=True,
                ))

        if fume_boxes:
            result.fume_bbox = self._merge_boxes(fume_boxes)

        return result

    # ──────────────────────────────────────────────
    # 용접 상태 관리 (특허 청구항 4, 5)
    # ──────────────────────────────────────────────

    def _update_welding_state(self, result: DetectionResult):
        """
        특허 청구항 4: 스파크 감지로 용접 시작 시각 자동 인식
        특허 청구항 5: 흄 농도 0으로 돌아오면 용접 종료, 다음 사이클 학습 데이터 활용
        """
        if result.spark_detected or result.fume_bbox is not None:
            self._spark_frame_count += 1
            self._no_fume_count = 0
            # 3 프레임 이상 연속 감지 시 용접 시작으로 확정
            if self._spark_frame_count >= 3:
                self._welding_active = True
        else:
            self._no_fume_count += 1
            self._spark_frame_count = 0
            # 30 프레임(약 1초) 연속 미감지 시 용접 종료
            if self._no_fume_count >= 30 and self._welding_active:
                self._welding_active = False
                print("[FumeDetector] 용접 종료 감지")

    # ──────────────────────────────────────────────
    # 유틸리티
    # ──────────────────────────────────────────────

    @staticmethod
    def _merge_boxes(boxes: list) -> tuple:
        """여러 탐지 박스를 하나의 큰 박스로 병합."""
        x1 = min(b[0] for b in boxes)
        y1 = min(b[1] for b in boxes)
        x2 = max(b[2] for b in boxes)
        y2 = max(b[3] for b in boxes)
        return (x1, y1, x2, y2)

    @property
    def welding_active(self) -> bool:
        return self._welding_active

    def draw_detections(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """탐지 결과를 프레임에 시각화."""
        out = frame.copy()
        for det in result.detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = (0, 165, 255) if det.is_fume else (0, 255, 255)  # 주황/노랑
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(out, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 통합 흄 박스 (두꺼운 선)
        if result.fume_bbox:
            x1, y1, x2, y2 = [int(v) for v in result.fume_bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)

        return out
