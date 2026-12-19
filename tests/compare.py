"""Replay identical MJAI events through two Release builds on the same host."""

from dataclasses import fields
import sys

import numpy as np

from mikiri import MikiriLibrary, ProjectedFrame
from packages import manifest, package
from replay import compare_decisions, discard, draw, opening, session


def hands(players: int):
    events = [opening(players), draw(0, "5pr"), discard(0, "5pr")]
    for seat in range(1, players):
        events.extend([draw(seat, "?"), discard(seat, "7s")])
    yield events + [draw(0, "N")]

    # Pass on a win, then call pon. The call clears temporary furiten.
    deal = opening(players)
    deal["oya"] = 1
    deal["tehais"][0] = "2p 3p 4p 5p 6p 4s 5s 6s 2s 3s 4s P P".split()
    yield [
        deal, draw(1, "?"), discard(1, "1p"), draw(2, "?"), discard(2, "P"),
        {"type": "pon", "actor": 0, "target": 2, "pai": "P", "consumed": ["P", "P"]},
        {**discard(0, "2p"), "tsumogiri": False}, draw(1, "?"), discard(1, "3p"),
    ]

    if players == 3:
        no_yaku = opening(3)
        no_yaku["oya"] = 1
        no_yaku["tehais"][0] = "1p 1p 4p 5p 6p 7s 8s 9s 1s 2s 3s N 9m".split()
        yield [
            no_yaku, draw(1, "?"), discard(1, "1p"),
            {"type": "pon", "actor": 0, "target": 1, "pai": "1p", "consumed": ["1p", "1p"]},
            {**discard(0, "9m"), "tsumogiri": False}, draw(1, "?"),
            {"type": "kita", "actor": 1, "pai": "N"}, draw(1, "?"), discard(1, "F"),
        ]
        yield [
            opening(3), draw(0, "N"), {"type": "kita", "actor": 0, "pai": "N"},
            draw(0, "C"), discard(0, "C"), draw(1, "?"),
            {"type": "kita", "actor": 1, "pai": "N"}, draw(1, "?"), discard(1, "F"),
        ]


def compare_frames(actual: ProjectedFrame | None, expected: ProjectedFrame | None) -> None:
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    np.testing.assert_array_equal(actual.cells, expected.cells)
    np.testing.assert_array_equal(actual.mask, expected.mask)
    assert actual.held == expected.held
    assert actual.actions == expected.actions


def compare(base: MikiriLibrary, candidate: MikiriLibrary, players: int) -> None:
    raw = package(manifest(players, matrix_dtype = "fp32", outcome = True))
    models = [lib.load_bytes(raw) for lib in (base, candidate)]
    tables = [lib.new_projector(players = players, seat = 0, east_only = False, bot = "B")
              for lib in (base, candidate)]
    errors = {}
    count = decisions = 0
    for events in hands(players):
        frames = []
        for event in events:
            expected = tables[0].apply(event)
            compare_frames(tables[1].probe(event), expected)
            compare_frames(tables[1].apply(event), expected)
            if expected is not None:
                frames.append(expected)
        count += len(frames)
        cells = np.stack([frame.cells for frame in frames])
        masks = np.stack([frame.mask for frame in frames])
        decisions += int((masks.sum(axis = 1) > 1).sum())
        reference, result = [
            model.advance(model.new_ring(), cells, masks, with_outcome = True) for model in models
        ]
        np.testing.assert_array_equal(result.probabilities.argmax(1), reference.probabilities.argmax(1))
        for field in fields(reference):
            actual, expected = getattr(result, field.name), getattr(reference, field.name)
            np.testing.assert_allclose(actual, expected, rtol = 1e-5, atol = 1e-6,
                                       equal_nan = False, err_msg = field.name)
            errors[field.name] = max(errors.get(field.name, 0), float(np.max(np.abs(actual - expected))))

        # Branch from a populated session, then commit the same continuation.
        seats = [session(model) for model in models]
        for seat in seats:
            seat.feed(events[:3])
        compare_decisions(*(seat.probe(events[3:], with_outcome = True) for seat in seats))
        compare_decisions(*(seat.feed(events[3:], with_outcome = True) for seat in seats))

    assert decisions > 0
    print(f"{players}p: {count} frames and probes, {decisions} multi-action frames, max |delta| {errors}")


if __name__ == "__main__":
    _, reference_path, candidate_path = sys.argv
    reference_lib = MikiriLibrary(reference_path)
    candidate_lib = MikiriLibrary(candidate_path)
    for size in (3, 4):
        compare(reference_lib, candidate_lib, size)
