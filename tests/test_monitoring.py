import json

from app.monitoring import PredictionMonitor


def test_monitor_keeps_latest_100_and_appends_jsonl(tmp_path):
    log_path = tmp_path / "nested" / "predictions.jsonl"
    monitor = PredictionMonitor(
        log_path,
        low_confidence_threshold=0.6,
        low_confidence_rate_threshold=0.2,
        dominance_threshold=0.8,
    )

    for index in range(101):
        monitor.record(
            predicted_class="Forest" if index else "River",
            confidence=0.4 if index < 25 else 0.9,
        )

    status = monitor.status()
    assert status.window_size == 100
    assert status.predictions_in_window == 100
    assert status.latest_predictions[0].predicted_class == "Forest"
    assert status.low_confidence_count == 24
    assert status.dominant_class == "Forest"
    assert {alert.code for alert in status.alerts} == {
        "low_confidence_rate",
        "class_dominance",
    }

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 101
    first_record = json.loads(lines[0])
    assert set(first_record) == {
        "timestamp",
        "predicted_class",
        "confidence",
    }


def test_monitor_restores_recent_history_from_jsonl(tmp_path):
    log_path = tmp_path / "predictions.jsonl"
    writer = PredictionMonitor(log_path)
    writer.record("Forest", 0.9)
    writer.record("River", 0.5)

    restored = PredictionMonitor(log_path)
    status = restored.status()

    assert status.predictions_in_window == 2
    assert status.low_confidence_count == 1
    assert status.latest_predictions[-1].predicted_class == "River"


def test_monitor_excludes_confidence_equal_to_low_threshold(tmp_path):
    monitor = PredictionMonitor(tmp_path / "predictions.jsonl")
    monitor.record("Forest", 0.6)
    monitor.record("River", 0.59)

    assert monitor.status().low_confidence_count == 1


def test_monitor_raises_low_confidence_share_alert(tmp_path):
    monitor = PredictionMonitor(
        tmp_path / "predictions.jsonl",
        low_confidence_threshold=0.6,
        low_confidence_rate_threshold=0.5,
        dominance_threshold=1.0,
    )
    monitor.record("Forest", 0.59)
    monitor.record("River", 0.8)

    status = monitor.status()

    assert status.low_confidence_rate == 0.5
    assert [alert.code for alert in status.alerts] == ["low_confidence_rate"]


def test_monitor_raises_dominant_class_alert(tmp_path):
    monitor = PredictionMonitor(
        tmp_path / "predictions.jsonl",
        low_confidence_threshold=0.0,
        low_confidence_rate_threshold=0.5,
        dominance_threshold=0.75,
    )
    for predicted_class in ("Forest", "Forest", "Forest", "River"):
        monitor.record(predicted_class, 0.8)

    status = monitor.status()

    assert status.dominant_class == "Forest"
    assert status.dominant_class_rate == 0.75
    assert [alert.code for alert in status.alerts] == ["class_dominance"]
