"""
데이터베이스 (특허 부품 번호: 40)
- 작업 환경 정보 + 흄 농도 데이터 저장
- 학습부(50)에 학습 데이터 제공
- 농도예측부(60)에 이력 데이터 제공
"""

import sqlite3
import json
import time
from datetime import datetime
from typing import Optional
import config


class FumeDatabase:
    """
    특허 청구항 3 구현:
    - 작업 환경 정보(재료, 전류, 구역 크기, 환기 방식 등) 저장
    - 시계열 농도 데이터 저장
    - 용접 세션 단위로 데이터 관리
    """

    def __init__(self, db_path: str = config.DB_PATH):
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._session_id: Optional[int] = None
        self._connect()
        self._create_tables()

    # ──────────────────────────────────────────────
    # 연결 및 스키마
    # ──────────────────────────────────────────────

    def _connect(self):
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

    def _create_tables(self):
        """테이블 생성 (없으면)."""
        self._conn.executescript("""
            -- 용접 세션 (1회 용접 작업)
            CREATE TABLE IF NOT EXISTS sessions (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time    TEXT NOT NULL,
                end_time      TEXT,
                material_type TEXT,
                electrode_type TEXT,
                current_ampere REAL,
                work_area_m2  REAL,
                ventilation   TEXT,
                location      TEXT,
                vent_position TEXT,
                extra_info    TEXT    -- JSON 형태의 추가 정보
            );

            -- 프레임별 농도 측정값
            CREATE TABLE IF NOT EXISTS measurements (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id    INTEGER NOT NULL,
                timestamp     REAL NOT NULL,    -- Unix timestamp
                frame_idx     INTEGER,
                concentration REAL,             -- 대표 농도 (상대값)
                max_conc      REAL,
                mean_conc     REAL,
                welding_active INTEGER,         -- 0 or 1
                fume_detected  INTEGER,         -- 0 or 1
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );

            -- 인덱스
            CREATE INDEX IF NOT EXISTS idx_meas_session ON measurements(session_id);
            CREATE INDEX IF NOT EXISTS idx_meas_time    ON measurements(timestamp);
        """)
        self._conn.commit()

    # ──────────────────────────────────────────────
    # 세션 관리
    # ──────────────────────────────────────────────

    def start_session(self, work_env: dict | None = None) -> int:
        """
        새 용접 세션 시작.
        Returns: session_id
        """
        env = work_env or config.DEFAULT_WORK_ENV
        now = datetime.now().isoformat()
        cursor = self._conn.execute(
            """
            INSERT INTO sessions
                (start_time, material_type, electrode_type, current_ampere,
                 work_area_m2, ventilation, location, vent_position, extra_info)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                env.get("material_type", ""),
                env.get("electrode_type", ""),
                env.get("current_ampere", 0),
                env.get("work_area_m2", 0),
                env.get("ventilation", ""),
                env.get("location", ""),
                env.get("vent_position", ""),
                json.dumps({k: v for k, v in env.items()
                            if k not in ("material_type", "electrode_type",
                                         "current_ampere", "work_area_m2",
                                         "ventilation", "location", "vent_position")}),
            ),
        )
        self._conn.commit()
        self._session_id = cursor.lastrowid
        print(f"[DB] 새 세션 시작: id={self._session_id}, 시작={now}")
        return self._session_id

    def end_session(self):
        """현재 세션 종료."""
        if self._session_id is None:
            return
        now = datetime.now().isoformat()
        self._conn.execute(
            "UPDATE sessions SET end_time = ? WHERE id = ?",
            (now, self._session_id),
        )
        self._conn.commit()
        print(f"[DB] 세션 종료: id={self._session_id}, 종료={now}")
        self._session_id = None

    # ──────────────────────────────────────────────
    # 측정값 저장
    # ──────────────────────────────────────────────

    def insert_measurement(
        self,
        concentration: float,
        max_conc: float,
        mean_conc: float,
        welding_active: bool,
        fume_detected: bool,
        frame_idx: int = 0,
        session_id: int | None = None,
    ):
        """단일 프레임 측정값 저장."""
        sid = session_id or self._session_id
        if sid is None:
            return  # 세션 없으면 저장 안함

        self._conn.execute(
            """
            INSERT INTO measurements
                (session_id, timestamp, frame_idx, concentration,
                 max_conc, mean_conc, welding_active, fume_detected)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid,
                time.time(),
                frame_idx,
                concentration,
                max_conc,
                mean_conc,
                int(welding_active),
                int(fume_detected),
            ),
        )
        # 매번 commit은 느리므로 배치 처리 (100개마다)
        if frame_idx % 100 == 0:
            self._conn.commit()

    def flush(self):
        """미커밋 데이터 즉시 커밋."""
        self._conn.commit()

    # ──────────────────────────────────────────────
    # 학습 데이터 조회
    # ──────────────────────────────────────────────

    def get_training_data(self, min_samples: int = config.MIN_TRAIN_SAMPLES) -> list:
        """
        학습부(50)에 제공할 학습 데이터 조회.
        Returns: list of dict with keys:
            material_type, electrode_type, current_ampere,
            work_area_m2, ventilation, concentration, welding_active
        """
        rows = self._conn.execute(
            """
            SELECT
                s.material_type, s.electrode_type, s.current_ampere,
                s.work_area_m2,  s.ventilation,
                m.concentration, m.max_conc, m.mean_conc,
                m.welding_active, m.timestamp, m.frame_idx
            FROM measurements m
            JOIN sessions s ON m.session_id = s.id
            ORDER BY m.timestamp
            """
        ).fetchall()

        if len(rows) < min_samples:
            return []

        return [dict(r) for r in rows]

    def get_concentration_series(
        self,
        session_id: int | None = None,
        limit: int = 1000,
    ) -> list:
        """
        농도 시계열 조회 (예측부, 시각화용).
        """
        if session_id is not None:
            rows = self._conn.execute(
                "SELECT timestamp, concentration, welding_active "
                "FROM measurements WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT timestamp, concentration, welding_active "
                "FROM measurements ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_session_summary(self, session_id: int | None = None) -> dict:
        """세션 요약 통계."""
        sid = session_id or self._session_id
        if sid is None:
            return {}
        row = self._conn.execute(
            """
            SELECT
                COUNT(*) as n_frames,
                AVG(concentration) as avg_conc,
                MAX(concentration) as peak_conc,
                SUM(welding_active) as welding_frames
            FROM measurements WHERE session_id = ?
            """,
            (sid,),
        ).fetchone()
        return dict(row) if row else {}

    def total_measurements(self) -> int:
        """전체 저장된 측정값 수."""
        r = self._conn.execute("SELECT COUNT(*) FROM measurements").fetchone()
        return r[0] if r else 0

    @property
    def session_id(self) -> Optional[int]:
        return self._session_id

    def close(self):
        self.flush()
        if self._conn:
            self._conn.close()
