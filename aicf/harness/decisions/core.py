# harness/decisions/core.py
"""Decision semantics - turning "the vocabulary distribution of one forward
pass" into "a typed answer".
#
# ## Why there is a separate layer
#
# A System-1 answer is not text, it is a distribution: the model puts
# probability mass on a few option tokens at the first position. Reading it
# therefore has two halves:
#
#   1. **Fetch the distribution** (transport) - send the request, read the
#      logprobs. That is infra/decision/client.py.
#   2. **Read the distribution** (semantics) - which tokens count as "yes",
#      which as "A", how to normalize, how to compute confidence and the
#      expected value. That is this module.
#
# Writing both in one place produces code like this: the same "merge yes and no"
# logic once in one endpoint and once in another feature, until the two
# probabilities quietly disagree. This module keeps the semantics in one place.
#
# ## The two channels
#
# A decision arrives over one of two channels, and this module owns the
# semantics of both:
#
#   1. **The logprobs channel** (infra/decision/client.py): the model
#      generates one token and the vocabulary distribution at that position
#      is the answer. The work is reading the tokens: merging the spellings
#      of an option, normalising, computing the confidence.
#   2. **The native typed-decision channel**: the model answers a typed
#      question itself (llama.cpp >= 11773, ``POST /v1/systemone``) and
#      returns the answer distribution directly. The work is naming: the
#      native "noul" is the dsn_ui yes/no, the native option key is the
#      dsn_ui label, and the native score is the weighted mean of the
#      levels.
#
# The two produce the same shape of answer, so the callers (the UI, the use
# cases) do not have to know which channel answered.
#
# ## The three decision types
#
#   * ``yes_no`` - a binary judgement, the answer is a bool and the
#     probability is P(yes).
#   * ``choice`` - pick one of a closed option set, the answer is the label.
#   * ``score``  - rate from 0 to N, the answer is the expected value
#     sum(i * p_i).
#
# ## The detail that matters: token variants have to be merged
#
# The llama.cpp tokenizer treats ``Y``, `` Y``, ``Yes`` and ``yes`` as
# different tokens. Taking only the exactly equal one loses part of the
# probability mass and skews the normalized distribution (measured on the same
# sentence: skipping the merge drops P(Y) from 0.968 to about 0.94). So every
# option merges the probability over its spelling variants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

#: The supported decision types.
DECISION_TYPES = ("yes_no", "choice", "score")

#: Spelling variants of the yes and no options. The Chinese forms are there
#: because a Chinese-tuned model sometimes answers with them.
YES_VARIANTS = ("Y", "Yes", "YES", "是")
NO_VARIANTS = ("N", "No", "NO", "否")

#: The id of the single question of a native typed-decision request. The
#: native endpoint answers several questions at once, the dsn_ui contract
#: asks one.
SYSTEMONE_QUESTION_ID = "q1"

#: The instruction used when a request carries no question. The logprobs
#: channel has the question in its prompt template, the native channel has
#: none: the question is the instruction.
DEFAULT_INSTRUCTIONS = {
    "yes_no": "Answer the question with yes or no.",
    "choice": "Pick the option that answers the question best.",
    "score": "Give the score that answers the question best.",
}


class DecisionError(ValueError):
    """The decision request itself is invalid (bad type, missing options)."""


@dataclass
class DecisionRequest:
    """One decision request.

    :param type: ``yes_no``, ``choice`` or ``score``.
    :param state: the state the decision is based on (an email, a ticket, a
        conversation).
    :param question: the question to ask the model.
    :param options: the option set for a choice. Either ``{"A": "text"}`` or
        ``["option one", "option two"]``, which is numbered A, B, C.
    :param max_score: the top of the score range (1 to 10, default 5).
    :param image_url: optional image as a data URL for an image decision.
    :param instruction: an extra hard constraint appended to the prompt.
    :param messages: OpenAI style messages passed straight through, for callers
        that build the multi turn context themselves. When given, the state and
        question are not used to build a prompt.
    """

    type: str = "yes_no"
    state: str = ""
    question: str = ""
    options: Union[dict[str, str], list[str], None] = None
    max_score: int = 5
    model: str = ""
    image_url: str = ""
    instruction: str = ""
    messages: Optional[list[dict]] = None

    def normalized_type(self) -> str:
        t = str(self.type or "yes_no").strip().lower()
        if t not in DECISION_TYPES:
            raise DecisionError(
                f"unsupported decision type: {t} (pick one of {' / '.join(DECISION_TYPES)})")
        return t

    def normalized_options(self) -> dict[str, str]:
        """Normalise the option set into ``{label: description}``.

        A list is numbered A, B, C. Labels past Z use two letters (AA, AB), so
        every label stays a single token and the probability can be read
        straight from the logprobs.
        """
        if self.options is None:
            return {}
        if isinstance(self.options, dict):
            return {str(k): ("" if v is None else str(v)) for k, v in self.options.items()}
        if isinstance(self.options, (list, tuple)):
            items = [str(o) for o in self.options]
            return {letter_labels(i): desc for i, desc in enumerate(items)}
        raise DecisionError("options must be a dict or a list")

    def normalized_max_score(self) -> int:
        try:
            v = int(self.max_score)
        except (TypeError, ValueError):
            v = 5
        return max(1, min(v, 10))

    def validate(self) -> None:
        """Check that the request hangs together. Raises :class:`DecisionError`."""
        t = self.normalized_type()
        if t == "choice":
            opts = self.normalized_options()
            if not opts:
                raise DecisionError(
                    'a choice request needs options (a dict like {"A": "text"} or a list)')
            if len(opts) < 2:
                raise DecisionError("a choice request needs at least two options")
        if t == "score":
            if self.normalized_max_score() < 1:
                raise DecisionError("max_score has to be at least 1")


@dataclass
class DecisionResult:
    """The outcome of one decision.

    The type of ``answer`` follows ``type``: a bool for yes_no, the option
    label for choice, the highest number for score. ``probability`` is the
    normalized probability of that answer.
    """

    type: str
    answer: Any
    probability: float
    distribution: dict[str, float] = field(default_factory=dict)
    label: Optional[str] = None
    expectation: Optional[float] = None
    confidence: float = 0.0
    raw_candidates: dict[str, float] = field(default_factory=dict)
    model: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        """Turn the result into a JSON serialisable dict (the dsn_ui contract)."""
        out = {
            "type": self.type,
            "answer": self.answer,
            "probability": round(float(self.probability), 6),
            "distribution": {k: round(float(v), 6) for k, v in self.distribution.items()},
            "model": self.model,
            "latency_ms": round(float(self.latency_ms), 1),
        }
        if self.label is not None:
            out["label"] = self.label
        if self.expectation is not None:
            out["expectation"] = round(float(self.expectation), 6)
        if self.raw_candidates:
            out["raw_candidates"] = dict(
                sorted(self.raw_candidates.items(), key=lambda kv: -kv[1])[:8])
        return out


# -- probability helpers --

def letter_labels(count: int) -> str:
    """The label of option number ``count`` (zero based).

    A to Z, then AA, AB and so on. Every label is a single token, otherwise
    the probability read from the logprobs is a fragment of a subword and
    cannot be merged.
    """
    if count < 0:
        raise ValueError("count cannot be negative")
    i = count + 1
    out = ""
    while i > 0:
        i, rem = divmod(i - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def label_variants(label: str) -> list[str]:
    """The usual token spellings of an option label (case, leading space)."""
    base = [label, label.lower(), label.upper(), " " + label, " " + label.lower()]
    return list(dict.fromkeys(base))


def token_probability(candidates: dict[str, float], variants) -> float:
    """Sum the probability of one option over all of its spellings.

    This has to be done: in the llama.cpp tokenizer ``Y``, `` Y`` and ``Yes``
    are different tokens, and taking only the exactly equal one loses part of
    the probability mass and skews the normalized distribution.
    """
    wanted = {str(v).strip().lower() for v in variants}
    total = 0.0
    for token, prob in candidates.items():
        if str(token).strip().lower() in wanted:
            total += float(prob)
    return total


def normalize(raw: dict[str, float]) -> dict[str, float]:
    """Normalise the option probabilities to sum to one (empty when all zero)."""
    total = sum(float(v) for v in raw.values())
    if total <= 0:
        return {}
    return {k: float(v) / total for k, v in raw.items()}


def choice_confidence(distribution: dict[str, float]) -> float:
    """Confidence of a choice: ``(p_max - 1/n) / (1 - 1/n)``.

    A uniform guess scores 0 and certainty scores 1, so "0.9 out of three" and
    "0.9 out of two" can be compared. Looking at p_max alone would overstate
    how sure a multi option question is.
    """
    n = len(distribution)
    if n <= 1:
        return 1.0 if n == 1 else 0.0
    p_max = max(distribution.values())
    return max(0.0, min(1.0, (p_max - 1.0 / n) / (1.0 - 1.0 / n)))


# -- prompt construction --

def build_prompt(req: DecisionRequest) -> str:
    """Build the prompt for the decision type.

    The prompt stays deliberately minimal: question, state, options and one
    hard constraint. System 1 wants the distribution of the very first token,
    and any extra instruction moves probability mass onto another token (a
    model that thinks first is useless here).
    """
    parts: list[str] = []
    question = (req.question or "").strip()
    state = (req.state or "").strip()

    if req.normalized_type() == "yes_no":
        if question:
            parts.append(question)
        if state:
            parts.append("State:\n" + state)
        parts.append("Answer with a single letter: Y for yes, N for no.")
    elif req.normalized_type() == "choice":
        options = req.normalized_options()
        if question:
            parts.append(question)
        if state:
            parts.append("State:\n" + state)
        lines = "\n".join(f"  {k}: {v}" for k, v in options.items())
        parts.append(
            "Options (pick exactly one; the one-line description disambiguates):\n" + lines)
        parts.append("Answer with the option label only.")
    else:
        max_score = req.normalized_max_score()
        if question:
            parts.append(question)
        if state:
            parts.append("State:\n" + state)
        parts.append(
            f"Rate from 0 to {max_score}, where 0 is the lowest and {max_score} the highest. "
            "Answer with a single digit only.")

    if req.instruction:
        parts.append(req.instruction.strip())
    return "\n\n".join(p for p in parts if p)


def build_messages(req: DecisionRequest) -> list[dict]:
    """Build the messages sent to the model.

    When the caller supplies OpenAI messages they are used as is, which is how
    a caller that built a multi turn context gets it through.
    """
    if req.messages:
        messages = [m for m in req.messages if isinstance(m, dict)]
        if req.instruction:
            messages = list(messages) + [{"role": "user", "content": req.instruction}]
        return messages
    return [{"role": "user", "content": build_prompt(req)}]


# -- the native typed-decision channel --

def score_level_keys(req: DecisionRequest) -> list[str]:
    """The level keys of a score question, lowest first.

    A score question carries one level per point of the scale **plus the
    zero**, so ``max_score=5`` gives the levels "0".."5" - six of them.
    The keys are the ones the native endpoint gives back: the levels of a
    score question are numbered from 0, in the order of the criteria.

    The scale is ``0..max_score``, exactly the scale of the logprobs
    channel (which reads the digit tokens 0..N out of the vocabulary) and
    the scale the prompt of that channel announces ("Rate from 0 to
    N"). The two channels have to mean the same thing: the same question
    must not answer "3" on one channel and "2" on the other just because
    one of them has one level less.
    """
    return [str(i) for i in range(req.normalized_max_score() + 1)]


def build_systemone_request(req: DecisionRequest) -> dict:
    """Build the body of a native typed-decision request.

    This is the mapping from the dsn_ui decision contract to the native
    one:

      * ``yes_no`` -> ``noul``: the native noul is a binary judgement whose
        probability is P(true), which is exactly the dsn_ui yes/no.
      * ``choice`` -> ``choice``: the options become the criteria and the
        labels are the keys, so the answer comes back under the same label
        the caller sent.
      * ``score`` -> ``score``: the levels become the criteria, lowest
        first, and the native answer carries the per level distribution.

    The state is the record the decision is made on and the question is
    the instruction of the native request. The image (when there is one)
    travels in the "files" list, as a data URL.

    :param req: the decision request.
    :return: the native request body.
    """
    req.validate()
    dtype = req.normalized_type()

    if req.messages:
        # The caller built the context itself: the messages are the record.
        # The native endpoint reads the images out of the message parts.
        state: Any = {"messages": [m for m in req.messages if isinstance(m, dict)]}
    else:
        state = req.state or ""

    question = (req.question or "").strip()
    instruction = (req.instruction or "").strip()
    instructions = "\n".join(part for part in (question, instruction) if part)
    if not instructions:
        instructions = DEFAULT_INSTRUCTIONS[dtype]

    if dtype == "yes_no":
        native_question = {
            "type": "noul",
            "instructions": instructions,
            # The descriptions of the two outcomes. The native endpoint
            # reads them as "the statement holds" and "it does not" when
            # they are missing, but naming them keeps the prompt clear.
            "criteria": {"true": "yes", "false": "no"},
        }
    elif dtype == "choice":
        options = req.normalized_options()
        native_question = {
            "type": "choice",
            "instructions": instructions,
            # An empty description becomes null: the native endpoint then
            # shows the key itself instead of an empty line.
            "criteria": {k: (v if v else None) for k, v in options.items()},
        }
    else:
        native_question = {
            "type": "score",
            "instructions": instructions,
            "criteria": score_level_keys(req),
        }

    body: dict[str, Any] = {
        "state": state,
        "questions": {SYSTEMONE_QUESTION_ID: native_question},
    }
    if req.image_url:
        body["files"] = [req.image_url]
    return body


def _native_probabilities(answer: dict) -> dict[str, float]:
    """The probability map of a native answer (the keys are the option keys)."""
    probs = answer.get("probabilities")
    if not isinstance(probs, dict):
        return {}
    out: dict[str, float] = {}
    for key, value in probs.items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def interpret_systemone(
    answer: dict,
    req: DecisionRequest,
    *,
    model: str = "",
    latency_ms: float = 0.0,
) -> DecisionResult:
    """Read a native typed-decision answer as a dsn_ui decision.

    The native answer already carries the answer distribution, so there is
    no vocabulary to read: the work is the naming. The native "noul" is
    the dsn_ui yes/no (its probability is P(true)), the native option key
    is the dsn_ui label, and the native score is the weighted mean of the
    levels, which is the dsn_ui expectation.

    :param answer: the answer of one question, as the native endpoint
        returns it.
    :param req: the request the answer belongs to.
    :raises DecisionError: the answer carries no usable probability.
    """
    req.validate()
    dtype = req.normalized_type()

    if dtype == "yes_no":
        try:
            p_yes = float(answer.get("noul", 0.0))
        except (TypeError, ValueError):
            p_yes = 0.0
        p_yes = min(max(p_yes, 0.0), 1.0)
        dist = {"Y": p_yes, "N": 1.0 - p_yes}
        return DecisionResult(
            type="yes_no",
            answer=p_yes >= 0.5,
            probability=p_yes,
            distribution={k: round(v, 6) for k, v in dist.items()},
            # For a binary question the confidence is |p - 0.5| doubled:
            # 0.5 scores 0 and 1.0 scores 1.
            confidence=round(abs(p_yes - 0.5) * 2.0, 6),
            raw_candidates=dict(dist),
            model=model,
            latency_ms=latency_ms,
        )

    if dtype == "choice":
        options = req.normalized_options()
        probs = _native_probabilities(answer)
        raw = {label: probs.get(label, 0.0) for label in options}
        dist = normalize(raw)
        if not dist:
            raise DecisionError(
                "the native answer carries no probability for the options: "
                f"{sorted(probs)[:8]}")
        best = max(dist, key=dist.get)
        return DecisionResult(
            type="choice",
            answer=best,
            label=options.get(best),
            probability=dist[best],
            distribution={k: round(v, 6) for k, v in dist.items()},
            confidence=round(choice_confidence(dist), 6),
            raw_candidates=dict(dist),
            model=model,
            latency_ms=latency_ms,
        )

    levels = score_level_keys(req)
    probs = _native_probabilities(answer)
    raw = {level: probs.get(level, 0.0) for level in levels}
    dist = normalize(raw)
    if not dist:
        raise DecisionError(
            "the native answer carries no probability for the levels: "
            f"{sorted(probs)[:8]}")
    scores = {int(k): round(v, 6) for k, v in dist.items()}
    best = max(scores, key=scores.get)
    # The native answer carries the weighted mean of the levels in its
    # "score" field; computing it from the per level distribution gives the
    # same number and keeps the two channels comparable.
    expectation = sum(int(k) * v for k, v in dist.items())
    return DecisionResult(
        type="score",
        answer=best,
        probability=scores[best],
        expectation=round(expectation, 6),
        distribution={k: v for k, v in scores.items()},
        confidence=round(choice_confidence({str(k): v for k, v in scores.items()}), 6),
        raw_candidates=dict(dist),
        model=model,
        latency_ms=latency_ms,
    )


# -- reading the distribution --

def interpret(
    candidates: dict[str, float],
    req: DecisionRequest,
    *,
    model: str = "",
    latency_ms: float = 0.0,
) -> DecisionResult:
    """Read the vocabulary distribution as a typed decision.

    :raises DecisionError: the request is invalid, or no option can be
        recognised in the vocabulary.
    """
    req.validate()
    dtype = req.normalized_type()

    if dtype == "yes_no":
        p_yes = token_probability(candidates, YES_VARIANTS)
        p_no = token_probability(candidates, NO_VARIANTS)
        dist = normalize({"Y": p_yes, "N": p_no})
        if not dist:
            raise DecisionError(f"no Y or N in the vocabulary, candidates: {sorted(candidates)[:8]}")
        answer = dist.get("Y", 0.0) >= 0.5
        return DecisionResult(
            type="yes_no",
            answer=answer,
            probability=dist.get("Y", 0.0),
            distribution={k: round(v, 6) for k, v in dist.items()},
            # For a binary question the confidence is |p - 0.5| doubled: 0.5
            # scores 0 and 1.0 scores 1.
            confidence=round(abs(dist.get("Y", 0.0) - 0.5) * 2.0, 6),
            raw_candidates=dict(candidates),
            model=model,
            latency_ms=latency_ms,
        )

    if dtype == "choice":
        options = req.normalized_options()
        raw = {label: token_probability(candidates, label_variants(label))
               for label in options}
        dist = normalize(raw)
        if not dist:
            raise DecisionError(
                f"no option label in the vocabulary, candidates: {sorted(candidates)[:8]}")
        best = max(dist, key=dist.get)
        return DecisionResult(
            type="choice",
            answer=best,
            label=options.get(best),
            probability=dist[best],
            distribution={k: round(v, 6) for k, v in dist.items()},
            confidence=round(choice_confidence(dist), 6),
            raw_candidates=dict(candidates),
            model=model,
            latency_ms=latency_ms,
        )

    max_score = req.normalized_max_score()
    raw = {str(i): token_probability(candidates, [str(i), " " + str(i)])
           for i in range(max_score + 1)}
    dist = normalize(raw)
    if not dist:
        raise DecisionError(f"no digit in the vocabulary, candidates: {sorted(candidates)[:8]}")
    scores = {int(k): round(v, 6) for k, v in dist.items()}
    best = max(scores, key=scores.get)
    # The distribution keys are strings ("0" to "5"), so they have to become
    # ints before the expected value is computed. Otherwise "5" * 0.3 raises
    # TypeError: can't multiply sequence by non-int.
    expectation = sum(int(k) * v for k, v in dist.items())
    return DecisionResult(
        type="score",
        answer=best,
        probability=scores[best],
        expectation=round(expectation, 6),
        distribution={k: v for k, v in scores.items()},
        confidence=round(choice_confidence({str(k): v for k, v in scores.items()}), 6),
        raw_candidates=dict(candidates),
        model=model,
        latency_ms=latency_ms,
    )
