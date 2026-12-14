"""The gold file, sampling and scoring of checks/learning_replay (no model, invented data)."""

import sys
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checks" / "learning_replay"))
from replay_gold import (  # noqa: E402
    Candidate,
    GoldTurn,
    load_gold,
    render_gold,
    score,
    spread_sample,
)

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)


def _turns(n: int) -> list[Candidate]:
    return [
        Candidate(turn_id=f"t{i}", ts=T0 + timedelta(hours=i), text=f"message {i}")
        for i in range(n)
    ]


def test_spread_sample_is_fixed_and_covers_the_range() -> None:
    items = _turns(500)
    first = spread_sample(items, 50)
    assert first == spread_sample(items, 50)
    assert len({c.turn_id for c in first}) == 50
    indexes = [int(c.turn_id[1:]) for c in first]
    assert indexes == sorted(indexes)
    assert indexes[0] < 10 and indexes[-1] >= 490
    assert spread_sample(items[:7], 50) == items[:7]


def test_rendered_file_parses_with_defaults(tmp_path: Path) -> None:
    turns = [
        Candidate(
            turn_id="a",
            ts=T0,
            text='She said "hi"\nand left\ttoo',
            reply="A long reply " * 40,
            previous="earlier",
            previous_ts=T0 - timedelta(minutes=3),
        ),
        Candidate(turn_id="b", ts=T0 + timedelta(days=1), text="ok"),
    ]
    text = render_gold(turns, source="x.db", total=2)
    data = tomllib.loads(text)
    assert [t["user"] for t in data["turn"]] == ['She said "hi"\nand left\ttoo', "ok"]
    assert max(len(line) for line in text.splitlines() if line.startswith("#")) <= 100
    path = tmp_path / "gold.toml"
    path.write_text(text)
    gold = load_gold(path)
    assert [t.labelled for t in gold] == [False, False]


def test_expect_forms_and_validation() -> None:
    turn = GoldTurn.model_validate(
        {
            "id": "x",
            "expect": [
                "sister Pune",
                {"words": ["dark roast"], "kind": "preference"},
                {"any": ["gym", "workout"], "kind": ["habit", "fact"]},
            ],
        }
    )
    assert turn.expect[0].words == ["sister", "Pune"]
    assert turn.expect[1].kind == ["preference"]
    assert turn.expect[2].match.matches("Goes to the gym on Mondays")
    with pytest.raises(ValueError):
        GoldTurn.model_validate({"id": "x", "expect": [{"words": ["a"], "kind": "feeling"}]})
    with pytest.raises(ValueError):
        GoldTurn.model_validate({"id": "x", "nothing": True, "expect": ["a"]})


def test_score_counts_matches_misses_and_spurious() -> None:
    gold = [
        GoldTurn.model_validate(
            {"id": "e", "expect": ["sister Pune", {"words": ["coffee"], "kind": "habit"}, "cat"]}
        ),
        GoldTurn(id="n", nothing=True),
        GoldTurn(id="n2", nothing=True),
        GoldTurn(id="t", test=True),
        GoldTurn(id="later", nothing=True),
        GoldTurn(id="unlabelled"),
    ]
    stored = {
        "e": [
            {"text": "Asha is the user's sister and lives in Pune", "kind": "fact", "origin": "s"},
            {"text": "The user drinks coffee daily", "kind": "preference", "origin": "s"},
            {"text": "The user owns a bike", "kind": "fact", "origin": "s"},
        ],
        "n": [{"text": "The user asked about weather", "kind": "fact", "origin": "s"}],
    }
    result = score(gold, stored, replayed={"e", "n", "n2", "t", "unlabelled"})
    totals = result["totals"]
    assert totals["labelled"] == 5
    assert totals["test"] == 1 and totals["not_replayed"] == 1
    assert (totals["expected"], totals["matched"], totals["missed"]) == (3, 2, 1)
    assert totals["kind_wrong"] == 1 and totals["extra"] == 1
    assert (totals["nothing_turns"], totals["nothing_ok"], totals["spurious"]) == (2, 1, 1)
