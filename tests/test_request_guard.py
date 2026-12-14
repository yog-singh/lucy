"""The guard against transcribed requests (memory/request_guard.py, ADR 0030)."""

from __future__ import annotations

import pytest

from lucy.memory.request_guard import is_request, transcribed_request

REPLY = (
    "Sure, I can switch to Hindi. Just let me know what you'd like to discuss or how I can"
    " help—whether it's about the printer issue, the recipe app, or anything else."
)


def guard(text: str, said: str = "", reply: str = "OK.") -> str | None:
    return transcribed_request(text, user_messages=[said], replies=[reply], user_names=["Yogesh"])


# Junk found in the user's graph on 2026-12-14, each with the turn it came from.
@pytest.mark.parametrize(
    ("text", "said", "reply", "reason"),
    [
        ("Can you check out the garage?", "Can you check out the garage?", "OK.", "a question"),
        (
            "Can you check up our recipe app for me?",
            "Can you check up our recipe app for me?",
            "OK.",
            "a question",
        ),
        (
            "Can you just uh tell me more about it? (referring to the Stripe IPO.)",
            "Can you just uh tell me more about it?",
            "OK.",
            "a question",
        ),
        (
            "I just wanted to know what are the train times for Leeds and York today?",
            "I just wanted to know what are the train times for Leeds and York today?",
            "OK.",
            "a question",
        ),
        ("Can you speak in Hindi?", "Can you speak in Hindi?", "OK.", "a question"),
        ("Switch to Hindi.", "Switch to Hindi.", "OK.", "copies the user's request"),
        (
            "Switch to Hindi.",
            "Okay Lucy, switch to Hindi please.",
            "OK.",
            "copies the user's request",
        ),
        (
            "Switch to Hindi.",
            "That was a long drive. Switch to Hindi.",
            "OK.",
            "copies the user's request",
        ),
        (
            "I just wanted to know the train times for Leeds and York today.",
            "I just wanted to know the train times for Leeds and York today",
            "OK.",
            "copies the user's request",
        ),
        (
            "Sure, I can switch to Hindi. Just let me know what you'd like to discuss or how I"
            " can help—whether it's about the printer issue, anything else, etc.",
            "Can you speak in Hindi?",
            REPLY,
            "copies Lucy's reply",
        ),
        (
            "Yogesh asks if there's anything on my mind regarding the Stripe IPO or checking"
            " my recipe app.",
            "Anything on your mind?",
            "OK.",
            "narrates the conversation",
        ),
        (
            "Yogesh says I’m doing well, thanks for asking!",
            "How are you?",
            "I'm doing well, thanks for asking!",
            "narrates the conversation",
        ),
        ("The user is asking about the weather.", "Weather?", "OK.", "narrates"),
    ],
)
def test_transcribed_requests_are_rejected(text: str, said: str, reply: str, reason: str) -> None:
    got = guard(text, said, reply)
    assert got is not None and got.startswith(reason), got


# Real statements, including copies of what the user declared, must pass.
@pytest.mark.parametrize(
    ("text", "said", "reply"),
    [
        ("I live in Bengaluru.", "I live in Bengaluru.", "Noted."),
        ("Asha is my sister.", "Asha is my sister.", "Lovely."),
        ("When I was young I lived in Pune.", "When I was young I lived in Pune.", "Nice."),
        ("What I love most is tea.", "What I love most is tea.", "Same here."),
        ("Lucy should answer in English.", "Please always answer in English.", "Will do."),
        ("The user wants Lucy to speak Hindi from now on.", "Speak Hindi from now on.", "OK."),
        ("Yogesh wants to switch to Hindi.", "Switch to Hindi.", "OK."),
        ("Yogesh lives in Bengaluru.", "I live in Bengaluru.", "Yogesh lives in Bengaluru."),
        ("Yogesh lives in Bengaluru.", "I live in Bengaluru.", "Got it, you live in Bengaluru."),
        ("Yogesh is vegetarian.", "What should I cook? I'm vegetarian.", "Try a dal."),
        ("Yogesh says he is moving to Pune.", "I'm moving to Pune.", "Exciting!"),
        ("Yogesh prefers short answers.", "Keep your answers short, I prefer that.", "Sure."),
        ("Yogesh has a dog named Rex (a beagle).", "I have a beagle called Rex.", "Cute!"),
    ],
)
def test_real_statements_pass(text: str, said: str, reply: str) -> None:
    assert guard(text, said, reply) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Can you check the weather", True),
        ("uh what are the stock prices of Nvidia", True),
        ("Lucy, switch to Hindi.", True),
        ("Please speak slower.", True),
        ("Tell me a joke.", True),
        ("I want you to remind me at five.", True),
        ("Is there anything new?", True),
        ("I live in Bengaluru.", False),
        ("Asha is my sister.", False),
        ("What I need is a holiday.", False),
        ("Remember that I'm vegetarian.", False),
        ("My car broke down.", False),
    ],
)
def test_is_request(text: str, expected: bool) -> None:
    assert is_request(text) is expected
