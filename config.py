"""
용접 흄 농도 측정 시스템 - 설정 파일
특허 KR 10-2023-0055051 기반
"""

# ─────────────────────────────────────────
# 카메라 / 영상 설정
# ─────────────────────────────────────────
CAMERA_INDEX = 0          # 카메라 인덱스 (0=기본 웹캠, 또는 영상 파일 경로)
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
FPS          = 30

# ─────────────────────────────────────────
# YOLO 설정
# ─────────────────────────────────────────
YOLO_MODEL_PATH  = "yolov8n.pt"   # 사전학습 모델 (fume 학습 모델로 교체 가능)
YOLO_CONF_THRESH = 0.3            # 탐지 신뢰도 임계값
YOLO_IOU_THRESH  = 0.45           # NMS IoU 임계값

# 탐지할 클래스명 (커스텀 YOLO 모델 학습 시 변경)
# 현재는 smoke/fire 감지용 일반 모델 또는 커스텀 모델 사용 가정
FUME_CLASS_NAMES = ["smoke", "fume", "fire", "spark", "welding_fume"]

# ─────────────────────────────────────────
# 농도 계산 설정 (Beer-Lambert 법칙 기반)
# ─────────────────────────────────────────
BASELINE_FRAMES     = 30        # 기준선(baseline) 계산에 사용할 프레임 수
BASELINE_ALPHA      = 0.05      # 지수이동평균 업데이트 계수 (I₀ 갱신)
CONCENTRATION_SCALE = 1000.0    # 농도 단위 스케일 (mg/m³ 상대값)
MAX_CONCENTRATION   = 10.0      # 최대 농도 클리핑 값 (상대 단위)

# 그라디언트 기준선 방법 가중치
GRADIENT_WEIGHT = 0.7           # Beer-Lambert : Gradient 비율

# ─────────────────────────────────────────
# 데이터베이스 설정
# ─────────────────────────────────────────
DB_PATH = "welding_fume.db"

# ─────────────────────────────────────────
# 학습 / 예측 설정
# ─────────────────────────────────────────
MODEL_SAVE_PATH      = "fume_predictor.pth"
SEQ_LENGTH           = 30       # LSTM 입력 시계열 길이 (프레임 수)
PREDICT_HORIZON      = 10       # 예측 미래 프레임 수
TRAIN_BATCH_SIZE     = 32
TRAIN_EPOCHS         = 50
LEARNING_RATE        = 1e-3
MIN_TRAIN_SAMPLES    = 200      # 최소 학습 데이터 수

# ─────────────────────────────────────────
# 알림 임계값
# ─────────────────────────────────────────
ALERT_THRESHOLD_WARN  = 3.0     # 경고 농도 (상대 단위)
ALERT_THRESHOLD_DANGER = 6.0    # 위험 농도 (상대 단위)

# ─────────────────────────────────────────
# 작업 환경 정보 (영상촬영장치 → 데이터베이스)
# ─────────────────────────────────────────
DEFAULT_WORK_ENV = {
    "material_type":    "LNG탱크 강재",   # 용접 재료 종류
    "electrode_type":   "E7016",           # 용접봉 종류
    "current_ampere":   150,               # 용접 전류 (A)
    "work_area_m2":     20.0,              # 작업 구역 크기 (m²)
    "ventilation":      "자연 환기",       # 환기 방식
    "location":         "LNG화물선 내부",  # 작업 위치
    "vent_position":    "상단",            # 환기구 위치
}

# ─────────────────────────────────────────
# 시각화 설정
# ─────────────────────────────────────────
VIZ_COLORMAP       = "jet"        # 농도 히트맵 컬러맵
VIZ_ALPHA          = 0.4          # 오버레이 투명도
PLOT_HISTORY_SEC   = 60           # 그래프에 표시할 이력 (초)
SHOW_HEATMAP       = True
SHOW_GRAPH         = True
SHOW_ALERT         = True
