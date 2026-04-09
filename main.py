"""
용접 흄 농도 실시간 측정 시스템 - 메인 진입점
특허 KR 10-2023-0055051 기반 구현

시스템 구성 (특허 도면 1):
    영상촬영장치(10) → 영상처리부(20) → 농도산출부(30)
                                          ↓
    데이터베이스(40) ← 학습부(50) → 농도예측부(60)

사용법:
    python main.py                      # 기본 웹캠
    python main.py --source video.mp4   # 영상 파일
    python main.py --source 1           # 카메라 인덱스 1
    python main.py --train              # 저장된 DB로 모델 재학습
    python main.py --no-display         # 디스플레이 없이 측정만
"""

import argparse
import cv2
import time
import threading
import sys
import os

import config
from fume_detector     import FumeDetector
from concentration_calc import ConcentrationCalculator
from database          import FumeDatabase
from predictor         import FumeTrainer, ConcentrationPredictor
from visualizer        import Visualizer


# ──────────────────────────────────────────────────────
# 메인 시스템 클래스
# ──────────────────────────────────────────────────────

class WeldingFumeMeasurementSystem:
    """
    특허 도면 4의 전체 플로우를 구현하는 통합 시스템.

    플로우 (특허 청구항 6~9):
    S100 작업 환경 정보 입력
    S200 영상 촬영
    S300 영상 처리
    S400 흄 농도 산출
    S500 데이터베이스 저장
    S600 예측 모델 학습 → 농도 변화 예측
    """

    def __init__(self, source, show_display: bool = True, work_env: dict | None = None):
        self._source       = source
        self._show_display = show_display
        self._work_env     = work_env or config.DEFAULT_WORK_ENV
        self._running      = False

        # 컴포넌트 초기화
        self._detector    = FumeDetector()
        self._calc        = ConcentrationCalculator()
        self._db          = FumeDatabase()
        self._trainer     = FumeTrainer()
        self._predictor   = ConcentrationPredictor()
        self._visualizer  = Visualizer()

        # 상태
        self._frame_idx    = 0
        self._predictions: list = []
        self._train_thread: threading.Thread | None = None

    # ──────────────────────────────────────────────
    # 시작 / 중지
    # ──────────────────────────────────────────────

    def run(self):
        """메인 루프 실행."""
        cap = self._open_source()
        if cap is None:
            return

        # S100: 작업 환경 정보 저장 및 세션 시작
        self._db.start_session(self._work_env)
        print(f"\n[시스템] 용접 흄 농도 측정 시작")
        print(f"[시스템] 소스: {self._source}")
        print(f"[시스템] 기준선 수집: {config.BASELINE_FRAMES} 프레임")
        print(f"[시스템] 종료: 'q' 키 또는 Ctrl+C\n")

        self._running = True
        prev_time = time.time()

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    print("[시스템] 영상 끝 또는 카메라 오류")
                    break

                self._frame_idx += 1
                frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

                # S200: 영상 촬영 완료 → 처리 파이프라인
                output = self._process_frame(frame)

                # FPS 계산
                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                # 화면 표시
                if self._show_display:
                    cv2.putText(output, f"FPS: {fps:.1f}",
                                (config.FRAME_WIDTH - 100, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                    cv2.imshow("용접 흄 농도 측정 시스템", output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:
                        break
                    elif key == ord('r'):
                        print("[시스템] 기준선 초기화")
                        self._calc.reset_baseline()
                    elif key == ord('t'):
                        self._trigger_training()

        except KeyboardInterrupt:
            print("\n[시스템] 사용자 중단")
        finally:
            self._shutdown(cap)

    def _process_frame(self, frame) -> "np.ndarray":
        """
        단일 프레임 전체 처리 파이프라인.
        S200 → S300 → S400 → S500 → S600
        """
        import numpy as np

        # S200: YOLO 탐지 (영상촬영장치 11 → 농도산출부 ROI 전달)
        det_result = self._detector.detect(frame)

        # 용접 상태를 농도산출부에 동기화
        self._calc.set_welding_active(det_result.welding_active)

        # S300: 영상처리부 → S400: 농도산출부
        conc_result = self._calc.update(frame, roi_bbox=det_result.fume_bbox)

        concentration = conc_result["concentration"]
        z_map         = conc_result["z_map"]
        max_conc      = conc_result["max_conc"]
        mean_conc     = conc_result["mean_conc"]

        # 알림 레벨
        alert_level = self._calc.get_alert_level(concentration)

        # 콘솔 출력 (1초마다)
        if self._frame_idx % config.FPS == 0:
            status = "●용접중" if det_result.welding_active else "○대기"
            print(
                f"[{self._frame_idx:6d}] 농도={concentration:.4f}  "
                f"최대={max_conc:.4f}  평균={mean_conc:.4f}  "
                f"알림={alert_level}  {status}"
            )

        # S500: DB 저장
        if conc_result["baseline_ready"]:
            self._db.insert_measurement(
                concentration  = concentration,
                max_conc       = max_conc,
                mean_conc      = mean_conc,
                welding_active = det_result.welding_active,
                fume_detected  = det_result.fume_bbox is not None,
                frame_idx      = self._frame_idx,
            )

        # S600: 예측 업데이트 (학습 데이터 누적 후 자동 학습)
        self._predictions = self._predictor.update(concentration)
        self._auto_train_check()

        # 시각화
        self._visualizer.update_history(concentration)
        det_frame = self._detector.draw_detections(frame, det_result)
        output = self._visualizer.render(
            frame          = frame,
            z_map          = z_map,
            concentration  = concentration,
            alert_level    = alert_level,
            predictions    = self._predictions,
            welding_active = det_result.welding_active,
            detection_frame = det_frame,
        )
        output = self._visualizer.draw_colorbar(output)

        # 기준선 수집 중 안내
        if not conc_result["baseline_ready"]:
            n = len(self._calc.image_processor._frame_buffer)
            total = config.BASELINE_FRAMES
            cv2.putText(output, f"기준선 수집 중... ({n}/{total})",
                        (10, config.FRAME_HEIGHT - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

        return output

    # ──────────────────────────────────────────────
    # 자동 학습 트리거 (특허 청구항 5)
    # ──────────────────────────────────────────────

    def _auto_train_check(self):
        """
        특허 청구항 5: 한 사이클(용접 완료) 후 학습 데이터 누적,
        충분한 데이터가 쌓이면 백그라운드에서 자동 학습.
        """
        total = self._db.total_measurements()
        if (total > 0 and total % 500 == 0
                and not self._predictor.model_ready
                and (self._train_thread is None or not self._train_thread.is_alive())):
            self._trigger_training()

    def _trigger_training(self):
        """백그라운드 스레드로 모델 학습."""
        def train_worker():
            print(f"\n[학습] 학습 시작 (총 {self._db.total_measurements()}개 데이터)")
            data = self._db.get_training_data()
            if self._trainer.train(data):
                self._predictor.load_from_trainer(self._trainer)
                print("[학습] 완료 → 예측 모델 업데이트")
            else:
                print("[학습] 실패 또는 데이터 부족")

        self._train_thread = threading.Thread(target=train_worker, daemon=True)
        self._train_thread.start()

    # ──────────────────────────────────────────────
    # 유틸리티
    # ──────────────────────────────────────────────

    def _open_source(self):
        """영상 소스 열기."""
        try:
            src = int(self._source)
        except (ValueError, TypeError):
            src = str(self._source)

        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[오류] 영상 소스 열기 실패: {self._source}")
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.FPS)
        return cap

    def _shutdown(self, cap):
        """종료 처리."""
        print("\n[시스템] 종료 중...")
        self._running = False
        self._db.flush()
        self._db.end_session()

        summary = self._db.get_session_summary()
        if summary:
            print(f"\n[세션 요약]")
            print(f"  총 프레임:    {summary.get('n_frames', 0)}")
            print(f"  평균 농도:    {summary.get('avg_conc', 0):.4f}")
            print(f"  최고 농도:    {summary.get('peak_conc', 0):.4f}")
            print(f"  용접 프레임:  {summary.get('welding_frames', 0)}")

        self._db.close()
        cap.release()
        if self._show_display:
            cv2.destroyAllWindows()
        print("[시스템] 종료 완료")


# ──────────────────────────────────────────────────────
# 독립 학습 모드
# ──────────────────────────────────────────────────────

def run_training_only():
    """저장된 DB 데이터로 모델만 학습."""
    db = FumeDatabase()
    total = db.total_measurements()
    print(f"[학습 모드] DB 측정 데이터: {total}개")

    if total < config.MIN_TRAIN_SAMPLES:
        print(f"[학습 모드] 데이터 부족 (최소 {config.MIN_TRAIN_SAMPLES}개 필요)")
        db.close()
        return

    data = db.get_training_data()
    trainer = FumeTrainer()
    success = trainer.train(data)
    db.close()

    if success:
        print(f"[학습 모드] 완료. 모델 저장: {config.MODEL_SAVE_PATH}")
    else:
        print("[학습 모드] 학습 실패")


# ──────────────────────────────────────────────────────
# CLI 진입점
# ──────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="용접 흄 농도 실시간 측정 시스템 (특허 KR 10-2023-0055051)"
    )
    parser.add_argument(
        "--source", default=str(config.CAMERA_INDEX),
        help="영상 소스 (카메라 인덱스 또는 파일 경로, 기본: 0)"
    )
    parser.add_argument(
        "--train", action="store_true",
        help="저장된 DB 데이터로 예측 모델 학습 후 종료"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="화면 표시 없이 측정만 수행"
    )
    parser.add_argument(
        "--material",  default=config.DEFAULT_WORK_ENV["material_type"],
        help="용접 재료 종류"
    )
    parser.add_argument(
        "--electrode", default=config.DEFAULT_WORK_ENV["electrode_type"],
        help="용접봉 종류"
    )
    parser.add_argument(
        "--ampere", type=float, default=config.DEFAULT_WORK_ENV["current_ampere"],
        help="용접 전류 (A)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.train:
        run_training_only()
        return

    work_env = {
        **config.DEFAULT_WORK_ENV,
        "material_type":  args.material,
        "electrode_type": args.electrode,
        "current_ampere": args.ampere,
    }

    system = WeldingFumeMeasurementSystem(
        source       = args.source,
        show_display = not args.no_display,
        work_env     = work_env,
    )
    system.run()


if __name__ == "__main__":
    main()
