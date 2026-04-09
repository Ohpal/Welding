"""
학습부(50) + 농도예측부(60) (특허 부품 번호: 50, 60)
- 학습부: 데이터베이스의 작업 환경 조건 + 흄 농도 데이터로 LSTM 학습
- 농도예측부: 학습된 모델로 현재 상태에서 미래 농도 변화 예측
"""

import os
import numpy as np
from collections import deque
from typing import Optional
import config


# ──────────────────────────────────────────────────────
# PyTorch 의존성 처리 (없으면 더미 예측기 사용)
# ──────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[Predictor] PyTorch 없음 → 이동평균 기반 더미 예측기 사용")


# ──────────────────────────────────────────────────────
# LSTM 모델 정의
# ──────────────────────────────────────────────────────

if TORCH_AVAILABLE:
    class FumeLSTM(nn.Module):
        """
        특허 청구항 3 (학습부) 구현:
        - 입력: 시계열 농도값 + 작업 환경 특성
        - 출력: 미래 N 스텝 농도 예측
        """

        def __init__(self, input_size: int, hidden_size: int = 64,
                     num_layers: int = 2, output_size: int = 1):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.2,
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Linear(32, output_size),
            )

        def forward(self, x):
            # x: (batch, seq_len, input_size)
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])  # 마지막 타임스텝 출력


# ──────────────────────────────────────────────────────
# 학습부 (특허 50번)
# ──────────────────────────────────────────────────────

class FumeTrainer:
    """
    작업 환경 정보(DB)를 학습 데이터로 LSTM 학습.
    특허 청구항 3, 5: 한 사이클 완료 후 학습 데이터로 활용.
    """

    def __init__(self):
        self._model: Optional[object] = None
        self._trained = False
        self._input_size = 1    # 기본: 농도만 입력 (환경 특성 추가 시 확장)
        self._scaler_mean = 0.0
        self._scaler_std  = 1.0

    def train(self, data: list) -> bool:
        """
        DB에서 가져온 측정 데이터로 모델 학습.

        Args:
            data: database.get_training_data() 반환값

        Returns:
            True if training succeeded
        """
        if not TORCH_AVAILABLE:
            print("[Trainer] PyTorch 없음, 학습 건너뜀")
            return False

        if len(data) < config.MIN_TRAIN_SAMPLES:
            print(f"[Trainer] 데이터 부족: {len(data)} < {config.MIN_TRAIN_SAMPLES}")
            return False

        # 농도 시계열 추출 및 정규화
        conc = np.array([d["concentration"] for d in data], dtype=np.float32)
        self._scaler_mean = float(conc.mean())
        self._scaler_std  = float(conc.std()) + 1e-8
        conc_norm = (conc - self._scaler_mean) / self._scaler_std

        # 시퀀스 데이터 생성
        X, y = self._make_sequences(conc_norm)
        if len(X) == 0:
            return False

        X_t = torch.tensor(X).unsqueeze(-1)   # (N, seq_len, 1)
        y_t = torch.tensor(y).unsqueeze(-1)   # (N, 1)

        dataset = TensorDataset(X_t, y_t)
        loader  = DataLoader(dataset, batch_size=config.TRAIN_BATCH_SIZE, shuffle=True)

        self._model = FumeLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=1)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=config.LEARNING_RATE)
        criterion = nn.MSELoss()

        self._model.train()
        for epoch in range(config.TRAIN_EPOCHS):
            total_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = self._model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                avg = total_loss / len(loader)
                print(f"[Trainer] Epoch {epoch+1}/{config.TRAIN_EPOCHS}  loss={avg:.4f}")

        # 모델 저장
        torch.save({
            "model_state": self._model.state_dict(),
            "scaler_mean": self._scaler_mean,
            "scaler_std":  self._scaler_std,
        }, config.MODEL_SAVE_PATH)
        print(f"[Trainer] 모델 저장: {config.MODEL_SAVE_PATH}")
        self._trained = True
        return True

    def _make_sequences(self, series: np.ndarray):
        """슬라이딩 윈도우 시퀀스 생성."""
        seq_len = config.SEQ_LENGTH
        X, y = [], []
        for i in range(len(series) - seq_len):
            X.append(series[i:i + seq_len])
            y.append(series[i + seq_len])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    @property
    def model(self):
        return self._model

    @property
    def trained(self) -> bool:
        return self._trained

    @property
    def scaler(self) -> tuple:
        return self._scaler_mean, self._scaler_std


# ──────────────────────────────────────────────────────
# 농도예측부 (특허 60번)
# ──────────────────────────────────────────────────────

class ConcentrationPredictor:
    """
    특허 청구항 3 (농도예측부) 구현:
    - 실시간으로 들어오는 농도 시계열 + 현재 작업 환경 →
      미래 농도 변화 예측
    - LSTM 모델 또는 더미(이동평균) 사용
    """

    def __init__(self):
        self._model = None
        self._scaler_mean = 0.0
        self._scaler_std  = 1.0
        self._history: deque = deque(maxlen=config.SEQ_LENGTH)
        self._last_prediction: list = []
        self._load_model()

    # ──────────────────────────────────────────────
    # 모델 로드
    # ──────────────────────────────────────────────

    def _load_model(self):
        """저장된 모델 로드."""
        if not TORCH_AVAILABLE:
            return
        if not os.path.exists(config.MODEL_SAVE_PATH):
            return
        try:
            ckpt = torch.load(config.MODEL_SAVE_PATH, map_location="cpu", weights_only=False)
            self._model = FumeLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=1)
            self._model.load_state_dict(ckpt["model_state"])
            self._model.eval()
            self._scaler_mean = ckpt["scaler_mean"]
            self._scaler_std  = ckpt["scaler_std"]
            print(f"[Predictor] 모델 로드: {config.MODEL_SAVE_PATH}")
        except Exception as e:
            print(f"[Predictor] 모델 로드 실패: {e}")

    def load_from_trainer(self, trainer: FumeTrainer):
        """학습 완료된 트레이너에서 모델 즉시 가져옴."""
        if trainer.trained and trainer.model is not None:
            self._model = trainer.model
            self._model.eval()
            self._scaler_mean, self._scaler_std = trainer.scaler
            print("[Predictor] 학습 완료 모델 적용")

    # ──────────────────────────────────────────────
    # 예측
    # ──────────────────────────────────────────────

    def update(self, concentration: float) -> list:
        """
        새 농도값 추가 후 미래 농도 예측.

        Returns:
            list of predicted concentration values (길이 = PREDICT_HORIZON)
        """
        self._history.append(concentration)

        if len(self._history) < config.SEQ_LENGTH:
            # 시퀀스 미달 → 현재값 반복
            return [concentration] * config.PREDICT_HORIZON

        if self._model is not None and TORCH_AVAILABLE:
            pred = self._lstm_predict()
        else:
            pred = self._dummy_predict()

        self._last_prediction = pred
        return pred

    def _lstm_predict(self) -> list:
        """LSTM 모델로 다음 N스텝 예측 (자동회귀)."""
        import torch
        hist = list(self._history)
        hist_norm = [(c - self._scaler_mean) / self._scaler_std for c in hist]
        seq = torch.tensor(hist_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
        # (1, seq_len, 1)

        preds = []
        self._model.eval()
        with torch.no_grad():
            current_seq = seq.clone()
            for _ in range(config.PREDICT_HORIZON):
                out = self._model(current_seq)   # (1, 1)
                pred_norm = float(out[0, 0])
                pred_val = pred_norm * self._scaler_std + self._scaler_mean
                pred_val = max(0.0, pred_val)
                preds.append(pred_val)
                # 시퀀스 슬라이드
                new_val = torch.tensor([[[pred_norm]]])
                current_seq = torch.cat([current_seq[:, 1:, :], new_val], dim=1)

        return preds

    def _dummy_predict(self) -> list:
        """
        PyTorch 없거나 모델 미학습 시: 지수평활 기반 더미 예측.
        최근 이력의 추세를 선형 외삽.
        """
        hist = list(self._history)
        if len(hist) < 2:
            return [hist[-1]] * config.PREDICT_HORIZON

        # 선형 회귀로 추세 추정
        n = min(10, len(hist))
        recent = np.array(hist[-n:])
        t = np.arange(n, dtype=float)
        slope = np.polyfit(t, recent, 1)[0]

        last = hist[-1]
        preds = [max(0.0, last + slope * (i + 1)) for i in range(config.PREDICT_HORIZON)]
        return preds

    @property
    def last_prediction(self) -> list:
        return self._last_prediction

    @property
    def model_ready(self) -> bool:
        return self._model is not None
