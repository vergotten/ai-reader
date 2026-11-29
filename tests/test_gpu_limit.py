"""The load limit chosen in the menu reaches every process, also one that is already running."""

from ai_reader import gpu_limit


def test_choice_reaches_running_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_READER_HOME", str(tmp_path))
    monkeypatch.delenv(gpu_limit.ENV, raising=False)
    monkeypatch.setattr(gpu_limit, "_cache", {"value": None, "read": 0.0})
    assert gpu_limit.limit() == gpu_limit.DEFAULT == 60

    gpu_limit.set_limit(40)  # the window
    assert gpu_limit.limit() == 40
    assert (tmp_path / "gpu_load.txt").read_text() == "40"

    monkeypatch.setattr(gpu_limit, "REREAD", 0.0)  # a training process re-reading the file a moment later
    (tmp_path / "gpu_load.txt").write_text("70")
    assert gpu_limit.limit() == 70


def test_power_target_respects_card_minimum():
    assert gpu_limit.power_target(60, 300, 150) == 180
    assert gpu_limit.power_target(40, 300, 150) == 150  # the card allows no less
    assert gpu_limit.power_target(100, 300, 150) == 300
