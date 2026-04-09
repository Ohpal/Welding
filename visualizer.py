"""
시각화 모듈
- 실시간 농도 히트맵 오버레이 (특허 도면 3)
- 농도 시계열 그래프 (특허 도면 4)
- 알림 표시 (경고/위험)
- 예측값 표시
"""

import cv2
import numpy as np
from collections import deque
import config


class Visualizer:
    """
    특허 도면 2, 3, 4에 해당하는 시각화 구현.

    - 도면 2: 픽셀 좌표계 상 농도 분포
    - 도면 3: X, Y → Z(농도) 3D 표면 (2D 히트맵으로 근사)
    - 도면 4: 시간 흐름에 따른 흄 농도 변화 그래프
    """

    # 알림 색상 (BGR)
    COLOR_SAFE    = (0, 200, 0)
    COLOR_WARN    = (0, 165, 255)
    COLOR_DANGER  = (0, 0, 255)
    COLOR_WHITE   = (255, 255, 255)
    COLOR_BLACK   = (0, 0, 0)
    COLOR_GRAY    = (180, 180, 180)

    def __init__(self, width: int = config.FRAME_WIDTH, height: int = config.FRAME_HEIGHT):
        self._w = width
        self._h = height
        self._history: deque = deque(maxlen=int(config.PLOT_HISTORY_SEC * config.FPS))
        self._pred_history: list = []
        self._graph_height = 140

    # ──────────────────────────────────────────────
    # 공개 인터페이스
    # ──────────────────────────────────────────────

    def update_history(self, concentration: float):
        """농도 이력 추가."""
        self._history.append(concentration)

    def render(
        self,
        frame: np.ndarray,
        z_map: np.ndarray | None,
        concentration: float,
        alert_level: str,
        predictions: list | None = None,
        welding_active: bool = False,
        detection_frame: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        모든 시각 요소를 합성한 출력 프레임 생성.

        Args:
            frame       : 원본 BGR 프레임
            z_map       : 픽셀별 농도 맵 (H×W float32)
            concentration: 현재 대표 농도값
            alert_level : 'safe' | 'warning' | 'danger'
            predictions : 미래 예측 농도 리스트
            welding_active: 용접 진행 중 여부
            detection_frame: YOLO 탐지 박스가 그려진 프레임

        Returns:
            합성된 BGR 출력 영상
        """
        base = detection_frame if detection_frame is not None else frame.copy()

        # 1. 흄 농도 히트맵 오버레이
        if z_map is not None and config.SHOW_HEATMAP:
            base = self._overlay_heatmap(base, z_map)

        # 2. 농도 수치 및 알림 HUD
        base = self._draw_hud(base, concentration, alert_level, welding_active)

        # 3. 시계열 그래프 패널
        if config.SHOW_GRAPH:
            graph = self._draw_graph(predictions)
            # 프레임 하단에 그래프 부착
            if base.shape[1] == graph.shape[1]:
                base = np.vstack([base, graph])

        return base

    # ──────────────────────────────────────────────
    # 히트맵 오버레이
    # ──────────────────────────────────────────────

    def _overlay_heatmap(self, frame: np.ndarray, z_map: np.ndarray) -> np.ndarray:
        """
        특허 도면 3 구현: 픽셀별 농도 Z를 컬러맵으로 오버레이.
        높은 농도 = 빨간색, 낮은 농도 = 파란색 (jet 컬러맵)
        """
        h, w = frame.shape[:2]

        # z_map 크기 맞춤
        if z_map.shape != (h, w):
            z_resized = cv2.resize(z_map, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            z_resized = z_map

        # 정규화 → uint8
        z_norm = np.clip(z_resized / config.MAX_CONCENTRATION, 0, 1)
        z_uint8 = (z_norm * 255).astype(np.uint8)

        # 컬러맵 적용
        heatmap = cv2.applyColorMap(z_uint8, cv2.COLORMAP_JET)

        # 알파 블렌딩
        alpha = config.VIZ_ALPHA
        result = cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
        return result

    # ──────────────────────────────────────────────
    # HUD (농도 수치, 상태 표시)
    # ──────────────────────────────────────────────

    def _draw_hud(
        self,
        frame: np.ndarray,
        concentration: float,
        alert_level: str,
        welding_active: bool,
    ) -> np.ndarray:
        """상단 좌측 정보 패널 그리기."""
        out = frame.copy()
        h, w = out.shape[:2]

        # 배경 반투명 박스
        overlay = out.copy()
        cv2.rectangle(overlay, (5, 5), (320, 120), (0, 0, 0), -1)
        out = cv2.addWeighted(out, 0.6, overlay, 0.4, 0)

        # 알림 색상 결정
        if alert_level == "danger":
            color = self.COLOR_DANGER
            status_text = "!! 위험 !!"
        elif alert_level == "warning":
            color = self.COLOR_WARN
            status_text = "! 경고 !"
        else:
            color = self.COLOR_SAFE
            status_text = "안전"

        # 농도 수치
        cv2.putText(out, f"흄 농도: {concentration:.3f}",
                    (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_WHITE, 2)

        # 알림 상태
        cv2.putText(out, status_text,
                    (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # 용접 상태
        weld_color = (0, 255, 255) if welding_active else self.COLOR_GRAY
        weld_text = "● 용접 진행 중" if welding_active else "○ 대기"
        cv2.putText(out, weld_text,
                    (12, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, weld_color, 2)

        # 위험 시 전체 테두리 빨간색
        if alert_level == "danger" and config.SHOW_ALERT:
            thickness = 8
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), self.COLOR_DANGER, thickness)
        elif alert_level == "warning" and config.SHOW_ALERT:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), self.COLOR_WARN, 4)

        return out

    # ──────────────────────────────────────────────
    # 시계열 그래프 (특허 도면 4)
    # ──────────────────────────────────────────────

    def _draw_graph(self, predictions: list | None = None) -> np.ndarray:
        """
        특허 도면 4: 시간 흐름에 따른 농도 변화 그래프.
        - 파란 선: 측정값 이력
        - 주황 선: 예측값
        - 빨간 수평선: 위험 임계값
        - 노란 수평선: 경고 임계값
        """
        panel = np.zeros((self._graph_height, self._w, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)  # 어두운 배경

        hist = list(self._history)
        if not hist:
            cv2.putText(panel, "데이터 수집 중...", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_GRAY, 1)
            return panel

        max_val = config.MAX_CONCENTRATION
        pad = 8
        graph_w = self._w - 2 * pad
        graph_h = self._graph_height - 2 * pad

        def to_y(val):
            return int(pad + graph_h - (val / max_val) * graph_h)

        def to_x(idx, total):
            return int(pad + (idx / max(total - 1, 1)) * graph_w)

        # 임계선
        warn_y   = to_y(config.ALERT_THRESHOLD_WARN)
        danger_y = to_y(config.ALERT_THRESHOLD_DANGER)
        cv2.line(panel, (pad, warn_y),   (self._w - pad, warn_y),   (0, 165, 255), 1)
        cv2.line(panel, (pad, danger_y), (self._w - pad, danger_y), (0, 0, 255),   1)
        cv2.putText(panel, "경고", (self._w - pad - 40, warn_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 165, 255), 1)
        cv2.putText(panel, "위험", (self._w - pad - 40, danger_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)

        # 측정값 이력 (파란 선)
        n = len(hist)
        points = [(to_x(i, n), to_y(v)) for i, v in enumerate(hist)]
        for i in range(1, len(points)):
            cv2.line(panel, points[i-1], points[i], (255, 150, 50), 2)

        # 예측값 (주황 점선)
        if predictions:
            total_pred = n + len(predictions)
            pred_points = [
                (to_x(n + i, total_pred), to_y(v))
                for i, v in enumerate(predictions)
            ]
            if points:
                start = (to_x(n - 1, total_pred), to_y(hist[-1]))
                all_pred = [start] + pred_points
                for i in range(1, len(all_pred)):
                    if i % 2 == 0:  # 점선 효과
                        cv2.line(panel, all_pred[i-1], all_pred[i], (0, 200, 255), 1)

        # 축 레이블
        cv2.putText(panel, "농도", (2, pad + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, self.COLOR_GRAY, 1)
        cv2.putText(panel, "시간 →", (self._w // 2 - 20, self._graph_height - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, self.COLOR_GRAY, 1)

        return panel

    # ──────────────────────────────────────────────
    # 컬러바 범례
    # ──────────────────────────────────────────────

    @staticmethod
    def draw_colorbar(frame: np.ndarray) -> np.ndarray:
        """우측에 농도-컬러 범례 그리기."""
        h, w = frame.shape[:2]
        bar_w = 20
        bar_h = h // 2
        x0 = w - bar_w - 5
        y0 = h // 4

        gradient = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(-1, 1)
        gradient = np.repeat(gradient, bar_w, axis=1)
        colorbar = cv2.applyColorMap(gradient, cv2.COLORMAP_JET)

        out = frame.copy()
        out[y0:y0 + bar_h, x0:x0 + bar_w] = colorbar

        cv2.putText(out, "High", (x0, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(out, "Low", (x0, y0 + bar_h + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        return out
