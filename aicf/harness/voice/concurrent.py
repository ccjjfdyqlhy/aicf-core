# harness/voice/concurrent.py
# Concurrent, ordered sentence synthesis.
#
# SentenceStreamSpeaker (streaming.py) synthesizes one sentence and plays it
# before it starts the next one. That is simple, but it leaves the synthesizer
# idle for the whole playback time. On a voice assistant that matters: the
# sentence after the one being spoken is usually ready to play long before
# the playback ends.
#
# This module keeps the same job and adds three things:
#   * the sentences are synthesized concurrently, a few at a time
#   * the results are yielded in the order the sentences were written, so the
#     listener never hears a sentence out of order
#   * one failed sentence does not take the rest of the turn down
#
# The caller decides what a sentence is and what may be spoken at all: both
# are injected as callables. That keeps this module free of application
# rules and makes it usable with any text source, including a token stream
# that is still being produced.

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Optional

from .streaming import SentenceSplitter, TTSClientPort

logger = logging.getLogger(__name__)

#: How long the drain waits for a new text chunk before it checks the
#: finished sentences again. The text source can be silent for seconds while
#: a tool runs, and the audio that is already finished should not wait for it.
DRAIN_POLL_SECS = 0.05

#: How many sentences are synthesized at the same time.
DEFAULT_WORKERS = 2


@dataclass
class SpeechSegment:
    """One synthesized sentence.

    index     the position of the sentence in the turn
    text      the sentence that was handed to the synthesizer
    audio     the audio bytes, empty when the synthesis failed
    error     why the synthesis failed, empty on success
    synth_ms  how long the synthesis took
    ready_at  when the synthesis finished, for the delay measurement
    """

    index: int
    text: str = ''
    audio: bytes = b''
    error: str = ''
    synth_ms: float = 0.0
    ready_at: float = 0.0


#: Sentence end characters. The CJK ones are written as escapes so this
#: file stays pure ASCII.
_TERMINALS = ('.', '!', '?', ';', '\n', '\u3002', '\uff01', '\uff1f',
               '\uff1b', '\u2026')

#: Splits an incremental buffer into complete sentences and a tail.
SplitFn = Callable[..., tuple[list[str], str]]

#: Decides whether a sentence may be spoken at all.
ShouldSpeakFn = Callable[[str], bool]


def default_split(buffer: str, *, force: bool = False,
                  first: bool = False) -> tuple[list[str], str]:
    """Split a text buffer into complete sentences and a partial tail.

    Args:
        buffer: the text received so far.
        force: flush the tail as a sentence.
        first: unused, kept so callers can pass one splitter for every call.

    Returns:
        The complete sentences and the text that has to wait for more.
    """
    if not buffer:
        return [], ''
    splitter = SentenceSplitter()
    pieces = splitter.split(buffer)
    if not pieces:
        return [], ''
    tail = ''
    if not force and not pieces[-1].rstrip().endswith(_TERMINALS):
        tail = pieces.pop()
    return pieces, tail


class ConcurrentSentenceSpeaker:
    """Synthesizes sentences concurrently and yields them in order.

    Args:
        tts: a TTS client with a ``synthesize_stream`` method.
        split: turns an incremental text buffer into complete sentences and a
            tail. The default splits on sentence punctuation.
        should_speak: filters out text that must not be spoken. Everything
            that passes is synthesized.
        max_workers: how many sentences are synthesized at the same time.
        poll_secs: how long the drain waits before it checks again.

    The class does not play anything. It yields the audio, and the caller
    decides where it goes: a sound card, a websocket to a remote device, a
    file.
    """

    def __init__(self, tts: Optional[TTSClientPort], *,
                 split: Optional[SplitFn] = None,
                 should_speak: Optional[ShouldSpeakFn] = None,
                 max_workers: int = DEFAULT_WORKERS,
                 poll_secs: float = DRAIN_POLL_SECS) -> None:
        self._tts = tts
        self._split = split or default_split
        self._should_speak = should_speak
        self._max_workers = max(1, int(max_workers))
        self._poll_secs = float(poll_secs)
        self._executor: Optional[ThreadPoolExecutor] = None
        self._lock = threading.Lock()

    # -- lifecycle -------------------------------------------------

    def _ensure_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix='tts-concurrent')
            return self._executor

    def close(self) -> None:
        """Stop the worker pool. Pending sentences are dropped."""
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> 'ConcurrentSentenceSpeaker':
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False

    # -- synthesis -------------------------------------------------

    def _submit(self, segment: SpeechSegment) -> Future:
        executor = self._ensure_executor()

        def _work() -> SpeechSegment:
            started = time.perf_counter()
            try:
                chunks = list(self._tts.synthesize_stream(segment.text))
                if not chunks:
                    segment.error = 'the tts client returned no audio'
                else:
                    segment.audio = b''.join(chunks)
            except Exception as exc:   # noqa: BLE001 - one sentence must not kill the turn
                segment.error = str(exc)
                logger.warning(f'sentence synthesis failed: {exc}')
            finally:
                segment.synth_ms = round((time.perf_counter() - started) * 1000, 1)
                segment.ready_at = time.perf_counter()
            return segment

        return executor.submit(_work)

    def _speakable(self, text: str) -> bool:
        if self._should_speak is None:
            return True
        return bool(self._should_speak(text))

    # -- main loop -------------------------------------------------

    def run(self, chunks: Iterable[str]) -> Iterator[SpeechSegment]:
        """Consume a text stream and yield the audio in sentence order.

        Args:
            chunks: the text as it arrives. It may be silent for a long time.

        Yields:
            One segment per spoken sentence, in the order the sentences were
            written. A failed sentence carries the error and no audio.
        """
        if self._tts is None:
            yield from self._split_only(chunks)
            return

        buffer = ''
        index = 0
        pending: dict[int, Future] = {}
        next_to_yield = 0

        def _drain(block: bool) -> Iterator[SpeechSegment]:
            nonlocal next_to_yield
            while next_to_yield in pending:
                future = pending[next_to_yield]
                if not block and not future.done():
                    return
                try:
                    segment = future.result()
                except Exception as exc:   # noqa: BLE001 - a worker died, keep the turn alive
                    segment = SpeechSegment(index=next_to_yield, error=str(exc))
                pending.pop(next_to_yield, None)
                next_to_yield += 1
                yield segment
                block = False   # the rest is yielded as it is ready

        # The text source can block for a long time. A pump thread turns it
        # into a queue that can be polled with a timeout, so finished audio
        # is not held back until the next chunk arrives.
        chunk_queue: 'queue.Queue[Any]' = queue.Queue()
        done = object()

        def _pump() -> None:
            try:
                for chunk in chunks:
                    chunk_queue.put(chunk or '')
            except Exception as exc:   # noqa: BLE001 - a broken source ends the stream
                logger.warning(f'the text stream failed: {exc}')
            finally:
                chunk_queue.put(done)

        threading.Thread(target=_pump, daemon=True,
                         name='tts-chunk-pump').start()

        while True:
            try:
                chunk = chunk_queue.get(timeout=self._poll_secs)
            except queue.Empty:
                yield from _drain(block=False)
                continue
            if chunk is done:
                break
            buffer += chunk
            ready, buffer = self._split(buffer, first=(index == 0))
            for text in ready:
                if not self._speakable(text):
                    continue
                segment = SpeechSegment(index=index, text=text)
                pending[index] = self._submit(segment)
                index += 1
            yield from _drain(block=False)

        ready, buffer = self._split(buffer, force=True, first=(index == 0))
        for text in ready:
            if not self._speakable(text):
                continue
            segment = SpeechSegment(index=index, text=text)
            pending[index] = self._submit(segment)
            index += 1

        while next_to_yield < index:
            yield from _drain(block=True)

    def _split_only(self, chunks: Iterable[str]) -> Iterator[SpeechSegment]:
        """Split without synthesizing, for when there is no tts client."""
        buffer = ''
        index = 0
        for chunk in chunks:
            buffer += chunk or ''
            ready, buffer = self._split(buffer, first=(index == 0))
            for text in ready:
                if not self._speakable(text):
                    continue
                yield SpeechSegment(index=index, text=text,
                                    error='no tts client')
                index += 1
        ready, buffer = self._split(buffer, force=True, first=(index == 0))
        for text in ready:
            if not self._speakable(text):
                continue
            yield SpeechSegment(index=index, text=text, error='no tts client')
            index += 1

    def run_text(self, text: str) -> Iterator[SpeechSegment]:
        """Synthesize a whole text in one go."""
        return self.run(iter([text]))


__all__ = [
    'ConcurrentSentenceSpeaker',
    'SpeechSegment',
    'default_split',
    'DRAIN_POLL_SECS',
    'DEFAULT_WORKERS',
]
