"""The guard against transcribed requests (ADR 0030, section 2).

Extraction's model sometimes stores what was said in the conversation instead of
what it says about the user: a question ("Can you check up our recipe app for
me?" as a preference), a command copied word for word ("Switch to Hindi." as an
instruction), or Lucy's own reply. `transcribed_request` is applied in code to every
candidate statement after the model returns and before reconciliation, and its
answer overrides the model's. The rules are mechanical and conservative; each
returns a reason, None means the candidate passes:

1. **A question.** The text, without a trailing parenthetical ("(referring to
   the IPO.)"), ends with "?". A statement written as the prompt asks (one
   sentence in the third person) never does.
2. **A copy of the user's request.** The text is a near word-for-word copy (word
   sequence similarity at least `COPY_SIMILARITY`, filler words such as "uh"
   ignored; also compared without leading openers and "please") of one of the
   user's messages in the turn, or of one sentence of one, and that message or
   sentence is a question or a request to Lucy: it ends with "?", or starts
   (after openers such as "okay", "so", "Lucy") with
   "please", an auxiliary followed by a pronoun ("can you", "do I", "is there"), a
   question word not followed by "I" or "we" ("what are", not "what I love"), a
   request phrase ("tell me", "I want you to", "I wanted to know") or a verb from
   `_COMMAND_VERBS` ("switch", "check", "speak"). A copied declaration ("I live
   in Bengaluru", "Asha is my sister") is left to the other rules: it is not a
   request.
3. **A copy of Lucy's reply.** The text has at least `REPLY_MIN_WORDS` words, at
   least `REPLY_CONTAINED` of them appear in order in one of Lucy's replies in the
   turn, and it is written in the first or second person ("I", "me", "you",
   "your"...). A statement in the third person is never caught, so "Yogesh lives in
   Bengaluru" passes even when Lucy just said it back.
4. **A narration of the conversation.** The text starts with the user's name or
   "The user" followed by "asks", "asked", "is asking" or "was asking" (asking is
   something done in the conversation, not a belief), or by "says", "said",
   "tells" or "told" (optionally "Lucy" and "that") and then a first or second
   person pronoun ("Yogesh says I'm doing well"). "Yogesh says he is moving to
   Pune" passes.

A standing instruction written in the third person ("Lucy should answer in
English") passes every rule. A standing instruction copied word for word from a
command ("Always answer in English.") is caught by rule 2; the prompt asks for the
third person, so the model rarely writes one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from typing import Final

#: Word-sequence similarity at or above which a text copies a user's message (rule 2).
COPY_SIMILARITY: Final = 0.85
#: Share of a candidate's words found in order in a reply that makes it a copy (rule 3).
REPLY_CONTAINED: Final = 0.8
#: Fewest words a candidate needs for rule 3.
REPLY_MIN_WORDS: Final = 5

_WORD: Final = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
_TRAILING_PARENS: Final = re.compile(r"\s*\([^()]*\)\s*$")
_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+")

_FILLERS: Final = frozenset({"uh", "uhh", "um", "umm", "er", "erm", "hmm", "ah"})
#: Words skipped at the start of a message before deciding whether it is a request.
_OPENERS: Final = frozenset(
    {
        *_FILLERS,
        *("okay", "ok", "so", "well", "oh", "and", "hey", "hi", "hello", "lucy"),
        *("now", "alright", "also", "actually", "just", "then", "yeah", "yes", "no"),
    }
)
_PRONOUNS_AFTER_AUX: Final = frozenset(
    {"you", "i", "we", "it", "there", "this", "that", "they", "he", "she"}
)
_AUXILIARIES: Final = frozenset(
    {
        *("can", "could", "would", "will", "do", "does", "did", "is", "are", "am"),
        *("was", "were", "have", "has", "should", "shall"),
    }
)
_QUESTION_WORDS: Final = frozenset({"what", "what's", "who", "where", "why", "how", "which"})
_FIRST_PERSON_SUBJECT: Final = frozenset({"i", "i'm", "i've", "i'd", "we", "we're"})
#: Imperative verbs that start a command to Lucy. Verbs often followed by a fact
#: about the user ("remember that I...", "note that...") are left out.
_COMMAND_VERBS: Final = frozenset(
    {
        *("switch", "change", "set", "turn", "check", "find", "search", "look", "tell"),
        *("show", "give", "play", "stop", "start", "open", "read", "send", "remind"),
        *("add", "delete", "remove", "cancel", "speak", "talk", "answer", "reply"),
        *("respond", "say", "translate", "explain", "describe", "summarise", "summarize"),
        *("list", "book", "schedule", "get", "make", "use", "keep", "go", "continue"),
        *("repeat", "let's", "lets", "help", "don't", "dont", "try", "write", "mute"),
        *("pause", "resume", "skip", "please"),
    }
)
_REQUEST_PHRASES: Final = (
    ("let", "me", "know"),
    ("i", "want", "you", "to"),
    ("i", "need", "you", "to"),
    ("i'd", "like", "you", "to"),
    ("i", "want", "to", "know"),
    ("i", "wanted", "to", "know"),
    ("i'd", "like", "to", "know"),
    ("i", "was", "wondering"),
)
_PERSONAL: Final = frozenset(
    {
        *("i", "i'm", "i've", "i'd", "i'll", "me", "my", "mine", "myself"),
        *("you", "you're", "you've", "you'd", "you'll", "your", "yours", "yourself"),
        *("we", "we're", "we've", "we'd", "we'll", "us", "our", "ours"),
    }
)
_ASKS: Final = frozenset({"asks", "asked"})
_ASKING: Final = frozenset({"is", "was"})
_SAYS: Final = frozenset({"says", "said", "tells", "told"})


def words(text: str) -> list[str]:
    """`text` as lower-case words, apostrophes kept inside words, fillers dropped."""
    found = _WORD.findall(text.lower().replace("’", "'"))
    return [w for w in found if w not in _FILLERS]


def without_trailing_parens(text: str) -> str:
    """`text` without any trailing parenthetical remarks, stripped."""
    text = text.strip()
    while (shorter := _TRAILING_PARENS.sub("", text)) != text:
        text = shorter.strip()
    return text


def is_question(text: str) -> bool:
    """Whether `text` ends with "?", ignoring a trailing parenthetical."""
    return without_trailing_parens(text).endswith("?")


def is_request(text: str) -> bool:
    """Whether a user's `text` is a question or a request to Lucy (see rule 2)."""
    if is_question(text):
        return True
    found = words(text)
    while found and found[0] in _OPENERS:
        found = found[1:]
    if not found:
        return False
    first = found[0]
    second = found[1] if len(found) > 1 else ""
    if first in _AUXILIARIES and second in _PRONOUNS_AFTER_AUX:
        return True
    if first in _QUESTION_WORDS and second not in _FIRST_PERSON_SUBJECT:
        return True
    if first in _COMMAND_VERBS:
        return True
    plain = [w for w in found if w != "just"]
    return any(tuple(plain[: len(p)]) == p for p in _REQUEST_PHRASES)


def _units(message: str) -> list[str]:
    """A message and, when it has more than one, each of its sentences."""
    message = message.strip()
    sentences = [s for s in _SENTENCE_END.split(message) if s.strip()]
    return [message, *sentences] if len(sentences) > 1 else [message]


def _core(found: Sequence[str]) -> list[str]:
    """Words without leading openers ("okay", "Lucy") and without "please"."""
    found = list(found)
    while found and found[0] in _OPENERS:
        found = found[1:]
    return [w for w in found if w != "please"]


def _copies(found: Sequence[str], unit: str) -> bool:
    """Whether words `found` are a near word-for-word copy of the text `unit`."""
    theirs = words(unit)
    return any(
        SequenceMatcher(None, a, b, autojunk=False).ratio() >= COPY_SIMILARITY
        for a, b in ((found, theirs), (_core(found), _core(theirs)))
        if a and b
    )


def _contained(part: Sequence[str], whole: Sequence[str]) -> float:
    """Share of `part`'s words found, in order, in `whole`."""
    if not part:
        return 0.0
    blocks = SequenceMatcher(None, part, whole, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(part)


def _narrates(found: Sequence[str], names: Iterable[str]) -> str | None:
    subjects = [words(n) for n in names if words(n)]
    subjects.append(["the", "user"])
    for subject in subjects:
        if list(found[: len(subject)]) != subject:
            continue
        rest = list(found[len(subject) :])
        if rest[:1] and rest[0] in _ASKS:
            return "narrates the conversation (a question the user asked)"
        if rest[:2] and rest[0] in _ASKING and rest[1:2] == ["asking"]:
            return "narrates the conversation (a question the user asked)"
        if rest[:1] and rest[0] in _SAYS:
            rest = rest[1:]
            if rest[:1] == ["lucy"]:
                rest = rest[1:]
            if rest[:1] == ["that"]:
                rest = rest[1:]
            if rest[:1] and rest[0] in _PERSONAL:
                return "narrates the conversation (reported speech in the first or second person)"
    return None


def transcribed_request(
    text: str,
    *,
    user_messages: Sequence[str],
    replies: Sequence[str],
    user_names: Iterable[str] = (),
) -> str | None:
    """Why a candidate statement with `text` is a transcribed request and must be
    rejected (the rules in the module docstring), or None if it passes.

    `user_messages` and `replies` are the texts of the user's messages and of Lucy's
    replies in the turn; `user_names` are the user's name and aliases, if known.
    """
    if is_question(text):
        return "a question, not a statement"
    found = words(without_trailing_parens(text))
    if not found:
        return None
    for message in user_messages:
        for unit in _units(message):
            if _copies(found, unit) and is_request(unit):
                return "copies the user's request word for word"
    if len(found) >= REPLY_MIN_WORDS and _PERSONAL.intersection(found):
        for reply in replies:
            if _contained(found, words(reply)) >= REPLY_CONTAINED:
                return "copies Lucy's reply"
    return _narrates(found, user_names)
