"""Built-in tiny language model.

A deterministic word-level bigram Markov chain over an embedded corpus.
It needs no external weights or network access, which keeps the Docker
image self-contained.  The prompt selects the starting context and the
random seed, so generation is fully deterministic for a given prompt.
"""

from __future__ import annotations

import hashlib
import random
import string

_CORPUS = """
the quick brown fox jumps over the lazy dog while the sun rises above the
quiet hills and the river carries the morning light toward the sea where
small boats drift slowly across the calm water and gulls circle the harbor
a careful engineer measures twice and cuts once because precision compounds
over time and small errors grow into large failures when nobody watches the
system keeps a journal of every change so that recovery after an
interruption can resume from the last confirmed position instead of
starting over from the beginning again and again
every token travels in order and the client confirms what it received so
the server can pause when too many tokens remain unconfirmed and continue
once the backlog drains and space opens up in the window again
knowledge is a garden that rewards patient cultivation and steady practice
the model dreams in probabilities and wakes in tokens one word at a time
while the stream flows onward through the network toward the waiting reader
""".split()

_PUNCT = string.punctuation


class TinyMarkov:
    """Word-level bigram model with a deterministic per-prompt stream."""

    def __init__(self) -> None:
        transitions: dict[str, list[str]] = {}
        for current, nxt in zip(_CORPUS, _CORPUS[1:]):
            transitions.setdefault(current, []).append(nxt)
        self._transitions = transitions
        self._vocab = sorted(transitions)

    def stream(self, prompt: str) -> "TokenStream":
        return TokenStream(self, prompt)


class TokenStream:
    """Generates one token at a time, deterministically for a given prompt."""

    def __init__(self, model: TinyMarkov, prompt: str) -> None:
        self._model = model
        seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:8], "big")
        self._rng = random.Random(seed)
        words = prompt.split()
        self._last = words[-1].strip(_PUNCT).lower() if words else ""

    def next_token(self) -> str:
        candidates = self._model._transitions.get(self._last)
        if not candidates:
            candidates = self._model._vocab
        token = self._rng.choice(candidates)
        self._last = token
        return token
