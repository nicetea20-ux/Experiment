import json

from experiment_workbench.core.event_log import EventLog


def test_event_log_appends_and_reads_records(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog(path)

    log.write("model_inspected", {"valid": True})
    log.write("pilot_completed", {"scenario_count": 16})

    rows = log.read_recent()

    assert len(rows) == 2
    assert rows[0]["event"] == "model_inspected"
    assert rows[1]["details"]["scenario_count"] == 16
    assert all("timestamp" in row for row in rows)
    assert all(isinstance(json.loads(line), dict) for line in path.read_text().splitlines())
