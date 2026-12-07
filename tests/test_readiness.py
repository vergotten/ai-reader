"""The voice readiness scale: minutes of recordings, training status, the speaker's pace."""

from types import SimpleNamespace

from ai_reader.voices.readiness import readiness


def _voice(minutes, trained_minutes=None, syllables_per_second=5.0):
    n = max(1, int(minutes * 6))  # 10 s clips
    text = "ба" * int(syllables_per_second * 10)
    clips = [SimpleNamespace(duration=minutes * 60 / n, text=text) for _ in range(n)]
    return SimpleNamespace(
        enabled_clips=lambda: clips,
        is_trained=trained_minutes is not None,
        trained_seconds=(trained_minutes or 0) * 60,
    )


def test_levels_follow_the_minutes():
    assert readiness(_voice(2)).level == "few"
    assert readiness(_voice(12)).level == "minimum"
    assert readiness(_voice(40)).level == "good"
    assert readiness(_voice(70)).level == "great"


def test_recordings_added_after_training_are_reported():
    r = readiness(_voice(20, trained_minutes=12))
    assert 7.5 < r.untrained_minutes < 8.5
    assert readiness(_voice(12, trained_minutes=12)).untrained_minutes == 0


def test_fast_speaker_is_flagged():
    assert "быстро" in readiness(_voice(12, syllables_per_second=6.5)).pace_note
    assert "нормальный" in readiness(_voice(12, syllables_per_second=5.0)).pace_note
