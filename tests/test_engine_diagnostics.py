from experiment_workbench.core.engine_manager import EngineManager


def test_engine_diagnostic_reports_missing_runtime(monkeypatch, tmp_path):
    manager = EngineManager()
    monkeypatch.setattr(manager, "python_path", tmp_path / "python.exe")
    monkeypatch.setattr(manager, "ready_marker", tmp_path / "engine-ready.json")

    report = manager.diagnose()

    assert report["ready"] is False
    assert report["cuda_available"] is False
    assert "не подготовлен" in str(report["message"]).lower()
