"""Constructed MJAI inputs and decision comparisons shared by native tests."""

import numpy as np


def opening(players):
    score = 35000 if players == 3 else 25000
    return {
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9s", "kyoku": 1,
        "honba": 0, "kyotaku": 0, "oya": 0, "scores": [score] * players,
        "tehais": [
            ["1m", "9m", "1p", "2p", "3p", "4p", "6p", "7p", "1s", "2s", "3s", "E", "W"],
            *([["?"] * 13] * (players - 1)),
        ],
    }


def draw(seat, tile):
    return {"type": "tsumo", "actor": seat, "pai": tile}


def discard(seat, tile):
    return {"type": "dahai", "actor": seat, "pai": tile, "tsumogiri": True}


def session(model):
    return model.new_mjai_session(seat = 0, bot = "B")


def compare_decisions(left, right):
    for field in ("reply", "chosen_action", "acted", "frames_consumed"):
        assert left[field] == right[field]
    assert [row["action_id"] for row in left["top_k"]] == [row["action_id"] for row in right["top_k"]]
    for a, b in zip(left["top_k"], right["top_k"]):
        for field in ("prob", "logit", "outcome"):
            np.testing.assert_allclose(a[field], b[field], rtol = 1e-5, atol = 1e-6)
    for field in ("value_probs", "temperature"):
        np.testing.assert_allclose(left[field], right[field], rtol = 1e-5, atol = 1e-6)
    np.testing.assert_allclose(left["tile_danger"]["probs"], right["tile_danger"]["probs"], atol = 1e-6)
