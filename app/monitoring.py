import os
import threading
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

from app.schemas import (
    MonitorStatusResponse,
    MonitoringAlert,
    PredictionRecord,
)


WINDOW_SIZE = 100
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_probability_setting(name, default):
    raw_value = os.getenv(name)
    try:
        value = float(default if raw_value is None else raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number between 0 and 1.") from exc
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1.")
    return value


class PredictionMonitor:
    def __init__(
        self,
        log_path,
        low_confidence_threshold=0.6,
        low_confidence_rate_threshold=0.2,
        dominance_threshold=0.8,
    ):
        for name, value in (
            ("low_confidence_threshold", low_confidence_threshold),
            ("low_confidence_rate_threshold", low_confidence_rate_threshold),
            ("dominance_threshold", dominance_threshold),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")

        self.log_path = Path(log_path).expanduser()
        self.low_confidence_threshold = low_confidence_threshold
        self.low_confidence_rate_threshold = low_confidence_rate_threshold
        self.dominance_threshold = dominance_threshold
        self._history = deque(maxlen=WINDOW_SIZE)
        self._lock = threading.Lock()
        self._load_recent_history()

    @classmethod
    def from_environment(cls):
        log_path = os.getenv(
            "EUROSAT_MS_PREDICTION_LOG_PATH",
            str(PROJECT_ROOT / "outputs" / "predictions.jsonl"),
        )
        return cls(
            log_path=log_path,
            low_confidence_threshold=_read_probability_setting(
                "EUROSAT_MS_LOW_CONFIDENCE_THRESHOLD", 0.6
            ),
            low_confidence_rate_threshold=_read_probability_setting(
                "EUROSAT_MS_LOW_CONFIDENCE_RATE_THRESHOLD", 0.2
            ),
            dominance_threshold=_read_probability_setting(
                "EUROSAT_MS_DOMINANCE_THRESHOLD", 0.8
            ),
        )

    def _load_recent_history(self):
        if not self.log_path.is_file():
            return

        with self.log_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = PredictionRecord.model_validate_json(line)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid prediction log record at "
                        f"{self.log_path}:{line_number}."
                    ) from exc
                self._history.append(record)

    def record(self, predicted_class, confidence):
        record = PredictionRecord(
            timestamp=datetime.now(timezone.utc),
            predicted_class=predicted_class,
            confidence=confidence,
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(record.model_dump_json() + "\n")
            self._history.append(record)
        return record

    def status(self):
        with self._lock:
            history = list(self._history)

        count = len(history)
        low_confidence_count = sum(
            record.confidence < self.low_confidence_threshold
            for record in history
        )
        low_confidence_rate = (
            low_confidence_count / count if count else 0.0
        )

        class_counts = Counter(
            record.predicted_class for record in history
        )
        if class_counts:
            dominant_class, dominant_count = class_counts.most_common(1)[0]
            dominant_class_rate = dominant_count / count
        else:
            dominant_class = None
            dominant_class_rate = 0.0

        alerts = []
        if (
            low_confidence_count
            and low_confidence_rate >= self.low_confidence_rate_threshold
        ):
            alerts.append(
                MonitoringAlert(
                    code="low_confidence_rate",
                    message=(
                        f"{low_confidence_rate:.1%} of recent predictions "
                        f"are below confidence {self.low_confidence_threshold:.2f}."
                    ),
                )
            )
        if (
            dominant_class is not None
            and dominant_class_rate >= self.dominance_threshold
        ):
            alerts.append(
                MonitoringAlert(
                    code="class_dominance",
                    message=(
                        f"{dominant_class!r} accounts for "
                        f"{dominant_class_rate:.1%} of recent predictions."
                    ),
                )
            )

        return MonitorStatusResponse(
            window_size=WINDOW_SIZE,
            predictions_in_window=count,
            low_confidence_threshold=self.low_confidence_threshold,
            low_confidence_rate_threshold=self.low_confidence_rate_threshold,
            low_confidence_count=low_confidence_count,
            low_confidence_rate=low_confidence_rate,
            dominance_threshold=self.dominance_threshold,
            dominant_class=dominant_class,
            dominant_class_rate=dominant_class_rate,
            latest_predictions=history,
            alerts=alerts,
        )
