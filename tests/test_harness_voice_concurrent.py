# tests/test_harness_voice_concurrent.py
# The concurrent sentence speaker: order, isolation of failures, and the
# filtering of text that must not be spoken.

from __future__ import annotations

import time

from aicf.harness.voice.concurrent import (
    ConcurrentSentenceSpeaker,
    SpeechSegment,
    default_split,
)


class FakeTts:
    """Synthesizes a sentence, with a per-sentence delay."""

    def __init__(self, delays=None, fail_on=()):
        self.delays = delays or {}
        self.fail_on = set(fail_on)
        self.calls: list[str] = []

    def synthesize(self, text: str, **params) -> bytes:
        return text.encode()

    def synthesize_stream(self, text: str, **params):
        self.calls.append(text)
        if text in self.fail_on:
            raise RuntimeError(f'cannot synthesize {text}')
        delay = self.delays.get(text, 0.0)
        if delay:
            time.sleep(delay)
        yield text.encode()


def _split(buffer, *, force=False, first=False):
    """Split on a period and keep the period with the sentence."""
    parts = buffer.split('. ')
    complete = parts[:-1]
    tail = parts[-1]
    if force and tail:
        return [part + '.' for part in complete] + [tail], ''
    return [part + '.' for part in complete], tail


def test_segments_are_yielded_in_order():
    tts = FakeTts(delays={'first.': 0.20, 'second.': 0.01})
    speaker = ConcurrentSentenceSpeaker(tts, split=_split, max_workers=2)
    segments = list(speaker.run(iter(['first. ', 'second. '])))
    assert [segment.text for segment in segments] == ['first.', 'second.']
    assert [segment.index for segment in segments] == [0, 1]
    assert all(segment.audio for segment in segments)


def test_one_failed_sentence_does_not_stop_the_turn():
    tts = FakeTts(fail_on={'bad.'})
    speaker = ConcurrentSentenceSpeaker(tts, split=_split)
    segments = list(speaker.run(iter(['good. ', 'bad. ', 'also good. '])))
    assert [segment.text for segment in segments] == ['good.', 'bad.', 'also good.']
    assert segments[1].error
    assert not segments[1].audio
    assert segments[0].audio and segments[2].audio


def test_text_that_may_not_be_spoken_is_skipped():
    tts = FakeTts()
    speaker = ConcurrentSentenceSpeaker(tts, split=_split,
                                       should_speak=lambda text: '|' not in text)
    segments = list(speaker.run(iter(['keep. ', '| drop. '])))
    assert [segment.text for segment in segments] == ['keep.']
    assert tts.calls == ['keep.']


def test_the_tail_is_flushed_at_the_end():
    tts = FakeTts()
    speaker = ConcurrentSentenceSpeaker(tts, split=_split)
    segments = list(speaker.run(iter(['no end here'])))
    assert [segment.text for segment in segments] == ['no end here']


def test_a_silent_source_does_not_hold_back_finished_audio():
    tts = FakeTts()
    speaker = ConcurrentSentenceSpeaker(tts, split=_split, poll_secs=0.01)

    def _slow_chunks():
        yield 'done. '
        time.sleep(0.5)
        yield 'later. '

    segments = speaker.run(_slow_chunks())
    started = time.perf_counter()
    first = next(segments)
    elapsed = time.perf_counter() - started
    assert first.text == 'done.'
    assert elapsed < 0.45


def test_without_a_tts_client_the_text_is_still_split():
    speaker = ConcurrentSentenceSpeaker(None, split=_split)
    segments = list(speaker.run(iter(['one. ', 'two. '])))
    assert [segment.text for segment in segments] == ['one.', 'two.']
    assert all(segment.error for segment in segments)


def test_default_split_keeps_the_partial_tail():
    ready, tail = default_split('first sentence. second one')
    assert ready == ['first sentence.']
    assert tail == 'second one'
    ready, tail = default_split('first sentence. second one', force=True)
    assert ready == ['first sentence.', 'second one']
    assert tail == ''


def test_segment_carries_the_timing():
    tts = FakeTts(delays={'one.': 0.005})
    speaker = ConcurrentSentenceSpeaker(tts, split=_split)
    segment = next(iter(speaker.run(iter(['one. ']))))
    assert isinstance(segment, SpeechSegment)
    assert segment.synth_ms > 0
    assert segment.ready_at > 0
