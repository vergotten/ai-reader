"""Text preparation and export features added after listening feedback."""

from __future__ import annotations

import numpy as np

from ai_reader.audio import chapter_melody, trim_silence
from ai_reader.books.model import Book, Chapter
from ai_reader.dialogue import NARRATOR, SPEECH, segment
from ai_reader.latin import transliterate
from ai_reader.pipeline import ExportJob, SynthSettings, make_chunks, run_export
from ai_reader.text import chunk_text, normalize
from ai_reader.tts.base import TTSEngine


def test_latin_acronyms_and_words_are_spoken():
    assert "эн эф эл" in normalize("бывший рефери NFL", "ru")
    assert normalize("Rich Dad Poor Dad", "ru") == "Рич Дэд Пур Дэд"
    assert transliterate("Mike Smith") == "Майк Смит"
    assert not any("a" <= c.lower() <= "z" for c in normalize("основатель компании Fitness Club", "ru"))


def test_roman_numerals_still_become_numbers():
    assert "двадцат" in normalize("XX век", "ru")


def test_english_text_is_left_alone():
    assert normalize("Hello world", "en") == "Hello world"


def test_every_sentence_gets_its_own_pause():
    chunks = chunk_text("Раз. Два? Три…\nЧетыре.", 400, 0.4, 1.0)
    assert [c.text for c in chunks] == ["Раз.", "Два?", "Три…", "Четыре."]
    assert chunks[0].pause == 0.4
    assert chunks[1].pause > chunks[0].pause  # longer after a question
    assert chunks[2].pause == 1.0  # end of paragraph
    assert chunks[3].pause == 1.0


def test_short_sentences_joined_for_cloning_engines():
    chunks = chunk_text("Да. Конечно, я приду завтра утром.", 400, 0.3, 0.8, min_chars=10)
    assert len(chunks) == 1


def test_dialogue_gender_from_author_words():
    text = "— Привет, — сказала Маша. — Как дела?\n— Хорошо, — ответил Петя.\n— Правда?\nОн подумал: — Странно."
    segs = segment(text)
    speech = [(text[s.start:s.end], s.gender) for s in segs if s.role == SPEECH]
    assert speech[0] == ("Привет,", "f")
    assert speech[1] == ("Как дела?", "f")
    assert speech[2] == ("Хорошо,", "m")
    assert speech[3] == ("Правда?", "f")  # unattributed: the conversation alternates
    assert speech[4] == ("Странно.", "m")
    assert any(s.role == NARRATOR and text[s.start:s.end] == "сказала Маша." for s in segs)


def test_narration_with_dash_inside_is_not_dialogue():
    segs = segment("Это было — давно.")
    assert len(segs) == 1 and segs[0].role == NARRATOR


class FakeEngine(TTSEngine):
    id = "fake"
    max_chars = 400

    def voices(self, language):
        return [("m", "Он (муж.)"), ("f", "Она (жен.)")]

    def _load(self, device, log):
        pass

    def _synthesize(self, text, voice, speed, language, speaker_wav, speaker_text, style):
        self.calls.append((voice, text))
        tone = np.sin(np.arange(2400) / 3).astype(np.float32) * 0.3
        return np.concatenate([np.zeros(7200, np.float32), tone, np.zeros(7200, np.float32)])


def _engine():
    e = FakeEngine()
    e.calls = []
    e.sample_rate = 24000
    return e


def test_dialogue_lines_use_their_voices():
    e = _engine()
    s = SynthSettings(voice="narrator", dialogue_voices=True, male_voice="m", female_voice="f")
    chunks = make_chunks(e, "Вечер.\n— Привет, — сказала она.", s)
    assert [(c.text, c.voice) for c in chunks] == [("Вечер.", None), ("Привет,", "f"), ("сказала она.", None)]


def test_trim_removes_engine_silence():
    e = _engine()
    audio = e._synthesize("x", "m", 1, "ru", None, None, None)
    assert len(trim_silence(audio, 24000)) < len(audio)


def test_single_file_export_with_chapter_marks(tmp_path):
    import mutagen

    book = Book(title="Книга", author="Автор", chapters=[Chapter("Глава 1", "Раз. Два."), Chapter("Глава 2", "Три.")])
    job = ExportJob(book, [0, 1], tmp_path, fmt="mp3", single_file=True, melody=True)
    logs = []
    settings = SynthSettings(voice="m", music=True)
    files = run_export(job, _engine(), settings, lambda *a: None, logs.append, lambda: False)
    assert len(files) == 1 and files[0].stat().st_size > 0
    tags = mutagen.File(files[0])
    assert any(k.startswith("CHAP") for k in tags.tags)
    melody = chapter_melody(24000)
    assert 3 * 24000 < len(melody) < 7 * 24000 and abs(melody).max() <= 0.31
    assert (chapter_melody(24000) == melody).all()  # the same tune before every chapter
    assert any(line.startswith("Настроение текста") for line in logs)


def test_music_switched_off_after_an_interrupted_export_is_not_mixed_in(tmp_path, monkeypatch):
    import ai_reader.pipeline as pipeline

    book = _resume_book()
    job = ExportJob(book, [0], tmp_path, fmt="wav", single_file=True, melody=False)
    first = _engine()
    real = first._synthesize
    first._synthesize = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt) if len(first.calls) == 3 else real(*a)
    try:
        run_export(job, first, SynthSettings(voice="m", music=True), lambda *a: None, lambda m: None, lambda: False)
    except KeyboardInterrupt:
        pass

    def no_music(*_a, **_k):
        raise AssertionError("background music was mixed in although it is switched off")

    monkeypatch.setattr(pipeline, "AmbientMixer", no_music)
    run_export(job, _engine(), SynthSettings(voice="m", music=False), lambda *a: None, lambda m: None, lambda: False)


def _resume_book():
    paragraphs = [f"Абзац номер {i}. Здесь идёт обычный текст главы." for i in range(1, 7)]
    return Book(title="Книга", chapters=[Chapter(f"Глава {n}", "\n\n".join(paragraphs)) for n in (1, 2, 3)])


def test_interrupted_single_file_export_continues_where_it_stopped(tmp_path):
    import pytest

    import ai_reader.pipeline as pipeline

    book = _resume_book()
    s = SynthSettings(voice="narrator")
    job = ExportJob(book, [0, 1, 2], tmp_path, fmt="wav", single_file=True, melody=False)

    crashing = _engine()
    real = crashing._synthesize

    def crash_after_ten(*args):
        if len(crashing.calls) == 10:
            raise KeyboardInterrupt  # like the PC switching off: nothing is cleaned up by the app's own code
        return real(*args)

    crashing._synthesize = crash_after_ten
    with pytest.raises(KeyboardInterrupt):
        run_export(job, crashing, s, lambda *a: None, lambda m: None, lambda: False)
    assert not list((tmp_path / "Книга").glob("*.wav"))
    assert (tmp_path / "Книга" / pipeline.CACHE_DIR).is_dir()

    resumed = _engine()
    files = run_export(job, resumed, s, lambda *a: None, lambda m: None, lambda: False)
    fresh = _engine()
    run_export(ExportJob(book, [0, 1, 2], tmp_path / "fresh", fmt="wav", single_file=True, melody=False),
               fresh, s, lambda *a: None, lambda m: None, lambda: False)

    assert len(resumed.calls) == len(fresh.calls) - 10  # the ten finished chunks were not synthesized again
    assert files[0].stat().st_size == next((tmp_path / "fresh" / "Книга").glob("*.wav")).stat().st_size
    assert not (tmp_path / "Книга" / pipeline.CACHE_DIR).exists()


def test_changed_voice_does_not_reuse_saved_speech(tmp_path):
    book = _resume_book()
    job = ExportJob(book, [0], tmp_path, fmt="wav", single_file=True, melody=False)
    first = _engine()
    first._synthesize = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt) if len(first.calls) else (
        first.calls.append(a) or np.zeros(2400, np.float32)
    )
    try:
        run_export(job, first, SynthSettings(voice="narrator"), lambda *a: None, lambda m: None, lambda: False)
    except KeyboardInterrupt:
        pass
    other = _engine()
    run_export(job, other, SynthSettings(voice="m"), lambda *a: None, lambda m: None, lambda: False)
    fresh = _engine()
    run_export(ExportJob(book, [0], tmp_path / "x", fmt="wav", single_file=True, melody=False),
               fresh, SynthSettings(voice="m"), lambda *a: None, lambda m: None, lambda: False)
    assert len(other.calls) == len(fresh.calls)
