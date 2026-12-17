"""Resume an MJAI seat from its events and an independently loaded model."""

import hashlib
import json

import numpy as np
import pytest

from packages import manifest, package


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


@pytest.mark.parametrize("players,dtype", [(3, "bf16"), (4, "fp32")])
@pytest.mark.parametrize("boundary", [0, 1, 5])
def test_resume_and_probe_across_workers(lib, tmp_path, players, dtype, boundary):
    profile = manifest(players, matrix_dtype = dtype, outcome = True)
    raw = package(profile)
    path = tmp_path / "模型 牌譜" / "model.mikiri"
    path.parent.mkdir()
    path.write_bytes(raw)
    live = session(lib.load_file(path))
    events = [{"type": "start_game", "num_players": players}, opening(players), draw(0, "9p"), discard(0, "9p")]
    for seat in range(1, players):
        events.extend([draw(seat, "?"), discard(seat, "7s")])
    prefix = events[:2 + boundary]
    suffix = [*events[len(prefix):], draw(0, "5pr")]
    live.feed(prefix)
    data = live.export_cache()
    assert data[8:40] == hashlib.sha256(raw).digest()
    actor = profile["actor"]
    slot_bytes = 2 * actor["keys"] * actor["temporal_head_dim"] * (2 if dtype == "bf16" else 4)
    assert len(data) == 76 + slot_bytes * min(boundary, actor["window"] - 1)

    other = session(lib.load_bytes(raw))
    frames = [other.apply_event_only(json.dumps(ev, sort_keys = True)) for ev in prefix]
    assert sum(frames) == boundary
    if boundary:
        with pytest.raises(RuntimeError, match = "replayed frames"):
            other.export_cache()
    assert other.import_cache(data)
    assert other.export_cache() == data
    compare_decisions(live.probe(suffix, with_outcome = True), other.probe(suffix, with_outcome = True))
    assert other.export_cache() == data
    result = other.feed(suffix, with_outcome = True)
    assert result["acted"] and result["frames_consumed"] == len(suffix)
    compare_decisions(live.feed(suffix, with_outcome = True), result)


def test_same_manifest_different_weights_refused(lib):
    raw = package(manifest(4, matrix_dtype = "fp32", outcome = False))
    changed = bytearray(raw)
    changed[-1] ^= 1
    prefix = [opening(4), draw(0, "9p")]
    original = session(lib.load_bytes(raw))
    original.feed(prefix)
    different = session(lib.load_bytes(bytes(changed)))
    different.feed(prefix)
    before = different.export_cache()
    assert not different.import_cache(original.export_cache())
    assert different.export_cache() == before


def test_equal_positions_and_markers_require_the_actual_prefix(four_player):
    game = {"type": "start_game", "num_players": 4, "game_uuid": "a"}
    prefix = [game, opening(4), draw(0, "9p")]
    source = session(four_player)
    source.feed(prefix)
    data = source.export_cache()
    for events in (
        [{**game, "game_uuid": "b"}, *prefix[1:]],
        [*prefix[:-1], draw(0, "8p")],
        [*prefix, {"type": "dora", "dora_marker": "3s"}],
        [*prefix, {"type": "reach", "actor": 0}],
    ):
        other = session(four_player)
        assert sum(other.apply_event_only(ev) for ev in events) == 1
        assert not other.import_cache(data)
        with pytest.raises(RuntimeError, match = "replayed frames"):
            other.feed(discard(0, events[2]["pai"]))
        # A cache miss can always be rebuilt from the authoritative events.
        rebuilt = session(four_player)
        rebuilt.feed(events)
        assert other.import_cache(rebuilt.export_cache())
        assert other.feed(discard(0, events[2]["pai"])) == rebuilt.feed(discard(0, events[2]["pai"]))


def test_settings_and_conditioning_history(four_player):
    events = [opening(4), draw(0, "8p")]
    live = session(four_player)
    live.feed(events)
    saved = live.export_cache()
    settings = dict(seat = 0, bot = "B")
    for change in (dict(east_only = True), dict(bot = "A")):
        other = four_player.new_mjai_session(**(settings | change))
        for ev in events:
            other.apply_event_only(ev)
        assert not other.import_cache(saved)
    empty = session(four_player).export_cache()
    assert not four_player.new_mjai_session(**(settings | {"seat": 1})).import_cache(empty)


def test_hand_boundary_discards_previous_history(four_player):
    game = {"type": "start_game", "num_players": 4}
    first = [opening(4), draw(0, "9p"), discard(0, "9p"), draw(1, "?")]
    new_hand = {**opening(4), "honba": 1}
    live = session(four_player)
    live.feed([game, *first, new_hand, draw(0, "8p")])
    clean = session(four_player)
    clean.feed([game, new_hand, draw(0, "8p")])
    assert live.export_cache() == clean.export_cache()
    live.reset_hand()
    assert not live.import_cache(clean.export_cache())
    assert len(live.export_cache()) == len(session(four_player).export_cache())


def test_cache_misses_do_not_mutate_a_live_session(four_player):
    live = session(four_player)
    live.feed([opening(4), draw(0, "8p")])
    saved = live.export_cache()
    for bad in (b"", saved[:-1], saved + b"x", bytes(len(saved)), saved[:72] + bytes(4) + saved[76:]):
        assert not live.import_cache(bad)
        assert live.export_cache() == saved


def test_external_projection_and_conditioning(four_player):
    events = [opening(4), draw(0, "9p")]
    projected = session(four_player)
    live = session(four_player)
    projected.apply_event_only(events[0])
    emitted, reset, cells, mask = projected.apply_and_project(events[1])
    assert emitted and not reset
    result = four_player.advance(four_player.new_ring(), cells, mask)
    decision = projected.format_external_result(
        result.logits[-1], result.probabilities[-1], mask, frames_consumed = 1, is_live_write = False,
    )
    expected = live.feed(events)
    assert decision["reply"] == expected["reply"]
    assert decision["chosen_action"] == expected["chosen_action"]
    np.testing.assert_allclose([row["prob"] for row in decision["top_k"]],
                               [row["prob"] for row in expected["top_k"]], rtol = 1e-6, atol = 1e-6)
    saved = live.export_cache()
    assert projected.import_cache(saved)
    other = four_player.new_mjai_session(seat = 0, bot = "A")
    for event in events:
        other.apply_event_only(event)
    assert not other.import_cache(saved)


def test_window_of_one_keeps_position_without_kv(lib):
    profile = manifest(3, matrix_dtype = "bf16", outcome = True)
    profile["actor"]["window"] = 1
    model = lib.load_bytes(package(profile))
    live, replay = session(model), session(model)
    prefix = [opening(3), draw(0, "9p"), discard(0, "9p")]
    live.feed(prefix)
    for event in prefix:
        replay.apply_event_only(event)
    data = live.export_cache()
    assert len(data) == 76
    assert replay.import_cache(data)
    suffix = [draw(1, "?"), discard(1, "7s"), draw(2, "?"), discard(2, "7s"), draw(0, "5pr")]
    compare_decisions(live.feed(suffix, with_outcome = True), replay.feed(suffix, with_outcome = True))


@pytest.mark.parametrize("players,frames", [(4, 9), (3, 7), (3, 9)])
def test_bf16_decision_is_independent_of_request_boundaries(lib, players, frames):
    profile = manifest(players, matrix_dtype = "bf16", outcome = True)
    model = lib.load_bytes(package(profile))
    viewer = model.new_mjai_session(seat = 0, bot = "A" if players == 3 else "B", top_k = model.info.actions)
    hand = opening(players)
    hand["tehais"][0] = "1p 2p 3p 4p 5p 6p 1s 2s 3s 5p 5pr 5s 5s".split()
    hand["dora_marker"] = "C"
    events = [dict(type = "start_game", num_players = players, aka_flag = True, id = 0), hand]
    if players == 3 and frames == 9:
        hand["oya"] = 2
        events.extend([draw(2, "?"), discard(2, "7s")])
    events.extend([draw(0, "E"), discard(0, "E")])
    for seat in range(1, players):
        events.extend([draw(seat, "?"), discard(seat, "9s")])
    events.append(draw(0, "9p"))
    rows = []
    for event in events:
        emitted, _, cells, mask = viewer.apply_and_project(event)
        if emitted:
            rows.append((cells, mask))
    assert len(rows) == frames
    cells, masks = map(np.stack, zip(*rows))

    def run(boundaries):
        ring = model.new_ring()
        pieces = []
        for end in boundaries:
            start = ring.position
            pieces.append(model.advance(ring, cells[start:end], masks[start:end], with_outcome = True))
        last = pieces[-1]
        result = viewer.format_external_result(last.logits[-1], last.probabilities[-1], masks[-1],
                                               frames_consumed = frames, is_live_write = False)
        assert result["acted"] and len(result["top_k"]) > 1
        return (result["reply"], [row["action_id"] for row in result["top_k"]],
                np.concatenate([p.logits for p in pieces]), np.concatenate([p.outcome_action_probs for p in pieces]),
                np.concatenate([p.outcome_tile_danger for p in pieces]),
                np.concatenate([p.outcome_value_probs for p in pieces]),
                np.concatenate([p.outcome_temperature for p in pieces]))

    expected = run([frames])
    for ends in ([3, frames], [frames - 1, frames], range(1, frames + 1)):
        actual = run(ends)
        assert actual[:2] == expected[:2]
        for a, b in zip(actual[2:], expected[2:], strict = True):
            np.testing.assert_allclose(a, b, atol = 1e-6, rtol = 1e-6)


@pytest.mark.parametrize("players", [3, 4])
def test_project_without_model(lib, players):
    projector = lib.new_projector(players = players, seat = 0, east_only = False,
                                  bot = "B")
    model = lib.load_bytes(package(manifest(players, matrix_dtype = "fp32", outcome = False)))
    live = session(model)
    for event in [opening(players), draw(0, "5pr"), discard(0, "5pr")]:
        probe = projector.probe(event)
        frame = projector.apply(event)
        emitted, _, cells, mask = live.apply_and_project(event)
        assert emitted == (frame is not None) == (probe is not None)
        if emitted:
            for row in (frame, probe):
                np.testing.assert_array_equal(row.cells, cells)
                np.testing.assert_array_equal(row.mask, mask)
                if event["type"] == "tsumo":
                    assert 35 in row.held
                    assert [i for i, _ in row.actions] == list(np.flatnonzero(mask))
                    assert discard(0, "5pr") in [action for _, action in row.actions]
                else:
                    assert 35 not in row.held and not row.actions
    projector.close()


def test_recorded_call_still_owes_a_discard_after_riichi(lib):
    table = lib.new_projector(players = 4, seat = 0, east_only = False, bot = "B")
    deal = opening(4)
    deal["tehais"][0] = "E E 1m 2m 3m 4p 5p 6p 7s 8s 9s N N".split()
    for event in [deal, draw(0, "F"), {"type": "reach", "actor": 0}, discard(0, "F"),
                  {"type": "reach_accepted", "actor": 0}, draw(1, "?"), discard(1, "E")]:
        frame = table.apply(event)
    assert all(event["type"] != "pon" for _, event in frame.actions)
    opened = table.apply({"type": "pon", "actor": 0, "target": 1, "pai": "E", "consumed": ["E", "E"]})
    assert {**discard(0, "N"), "tsumogiri": False} in [event for _, event in opened.actions]
    assert all(not event["tsumogiri"] for _, event in opened.actions)
    table.close()
