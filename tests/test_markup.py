"""Reading marks: pauses, {slower}, [faster], ^louder^."""

from ai_reader.markup import LONG_PAUSE, SHORT_PAUSE, apply_marks, strip_marks
from ai_reader.text import chunk_text


def _chunks(text):
    return apply_marks(text, chunk_text(text, 400, 0.3, 1.0))


def test_text_without_marks_is_unchanged():
    text = "Обычный текст. Второе предложение."
    assert _chunks(text) == chunk_text(text, 400, 0.3, 1.0)


def test_pause_marks_add_silence_and_are_not_spoken():
    chunks = _chunks("Он открыл дверь. ## Там никого не было. # Тишина. #3 Конец.")
    assert [c.text for c in chunks] == ["Он открыл дверь.", "Там никого не было.", "Тишина.", "Конец."]
    assert chunks[0].pause == 0.3 + LONG_PAUSE
    assert chunks[1].pause == 0.3 + SHORT_PAUSE
    assert chunks[2].pause == 0.3 + 3.0


def test_pause_inside_a_sentence_splits_it():
    chunks = _chunks("Я подумал # и ушёл.")
    assert [c.text for c in chunks] == ["Я подумал", "и ушёл."]
    assert chunks[0].pause == SHORT_PAUSE


def test_slow_fast_and_loud_phrases():
    text = "Начало, {очень медленно}, [быстро-быстро] и ^громко^."
    chunks = _chunks(text)
    by_text = {c.text: c for c in chunks}
    assert by_text["очень медленно"].speed < 1
    assert by_text["быстро-быстро"].speed > 1
    assert by_text["громко"].gain > 1
    assert by_text["Начало,"].speed == 1 and by_text["Начало,"].gain == 1
    for c in chunks:  # offsets still point at the text, so highlighting works
        assert text[c.start:c.end].strip() == c.text
        assert not any(ch in c.text for ch in "{}[]^#")


def test_footnote_numbers_in_brackets_are_not_marks():
    text = "Как сказал автор [1], всё сложно."
    assert len(_chunks(text)) == 1


def test_slow_phrase_over_two_sentences():
    chunks = _chunks("{Первое. Второе.} Обычное.")
    assert [(c.text, c.speed < 1) for c in chunks] == [("Первое.", True), ("Второе.", True), ("Обычное.", False)]


def test_stray_marks_are_never_read():
    assert strip_marks("слово #2 ^ { [ ] }") .split() == ["слово"]
