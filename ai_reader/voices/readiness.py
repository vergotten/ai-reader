"""How far a voice is: enough recordings? trained on all of them? does the speaker read too fast for F5?

The thresholds are experience with F5-TTS fine-tuning, not guarantees: about 5 minutes of clean speech gives a
recognizable voice, 20–30 minutes a stable one that swallows fewer words, an hour and more the best result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MINIMUM, GOOD, GREAT = 5.0, 30.0, 60.0  # minutes of speech
FAST_PACE, SLOW_PACE = 6.0, 4.0  # syllables a second, pauses included
_VOWELS = re.compile("[аеёиоуыэюя]", re.IGNORECASE)


@dataclass
class Readiness:
    minutes: float
    level: str  # "few" | "minimum" | "good" | "great"
    advice: str
    pace: float | None  # median syllables per second of the clips
    pace_note: str
    trained_minutes: float  # speech the current model was trained on (0: not trained)
    untrained_minutes: float  # recordings added after the last training


def readiness(voice) -> Readiness:
    clips = voice.enabled_clips()
    minutes = sum(c.duration for c in clips) / 60
    if minutes < MINIMUM:
        level, advice = "few", (f"Мало записей для дообучения: нужно хотя бы {MINIMUM:.0f} мин, "
                                f"добавьте ещё ~{MINIMUM - minutes:.0f} мин. Пока голос работает как клон по образцу.")
    elif minutes < GOOD:
        level, advice = "minimum", (f"Хватает для дообучения, но голос может глотать слова. "
                                    f"Для стабильного звучания добавьте ещё ~{GOOD - minutes:.0f} мин записей.")
    elif minutes < GREAT:
        level, advice = "good", (f"Хорошо. До лучшего результата — ещё ~{GREAT - minutes:.0f} мин записей.")
    else:
        level, advice = "great", "Отлично: записей достаточно для лучшего результата."

    rates = sorted(len(_VOWELS.findall(c.text)) / c.duration for c in clips if c.duration > 0)
    pace = rates[len(rates) // 2] if rates else None
    if pace is None:
        pace_note = ""
    elif pace > FAST_PACE:
        pace_note = (f"Темп записей {pace:.1f} слога/с — быстро: голос будет тараторить. "
                     "Для книг лучше записи, где читают спокойно (4,5–5,5 слога/с), или скорость чтения 0,8–0,9.")
    elif pace < SLOW_PACE:
        pace_note = f"Темп записей {pace:.1f} слога/с — медленно; можно поднять скорость чтения до 1,1."
    else:
        pace_note = f"Темп записей {pace:.1f} слога/с — нормальный."

    pace_note = re.sub(r"(\d)\.(\d)", r"\1,\2", pace_note)  # 6,0 слога/с
    trained = (voice.trained_seconds or 0) / 60 if voice.is_trained else 0.0
    untrained = max(0.0, minutes - trained) if voice.is_trained else 0.0
    return Readiness(minutes, level, advice, pace, pace_note, trained, untrained if untrained >= 0.5 else 0.0)
