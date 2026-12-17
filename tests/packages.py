"""Construct a small, nonconstant one-layer package in memory for native tests."""

import json
import struct

import numpy as np


def manifest(players: int, *, matrix_dtype: str, outcome: bool) -> dict:
    tiles = [0, *range(8, 34)] if players == 3 else list(range(34))
    red = [6, 15] if players == 3 else [4, 13, 22]
    families = 15 if players == 3 else 20
    return {
        "schema": "mikiri_v1",
        "release": "sample",
        "game": f"riichi_{players}p",
        "encoding": f"riichi-{players}p-2612",
        "matrix_dtype": matrix_dtype,
        "actor": {
            "layers": 1, "width": 8, "ffn_width": 16, "window": 4,
            "temporal_heads": 2, "temporal_kv_heads": 1, "temporal_head_dim": 4,
            "spatial_heads": 2, "spatial_head_dim": 4,
            "keys": len(tiles) + players + 1, "tile_keys": len(tiles),
            "slots": 60 if players == 3 else 72, "cell_vocab": 1265 if players == 3 else 1451,
            "tile_families": families, "global_actions": 4, "actions": len(tiles) * families + 4,
            "rms_eps": 1e-6, "rope_base": 10000.0,
        },
        "riichi": {
            "players": players, "tile_types": tiles, "red_tile_rows": red,
            "physical_tiles": len(tiles) + len(red), "has_chi": players == 4,
            "has_kita": players == 3, "reward_fields": players,
        },
        "outcome": {
            "width": 8, "ffn_width": 16, "ffn_kind": "swiglu", "qk_norm": False,
            "value_bins": 64, "value_support": [-6, 9], "temperature_outputs": 1, "temperature_unit": 1 / 512,
            "ending_classes": 32, "opponents": players - 1, "tile_danger_classes": 7,
        } if outcome else None,
    }


def package(profile: dict) -> bytes:
    actor = profile["actor"]
    header = {"__metadata__": {"mikiri": json.dumps(profile)}}
    data = bytearray()

    def tensor(name: str, rows: int, cols: int = 0) -> None:
        shape = [rows, cols] if cols else [rows]
        values = np.arange(np.prod(shape), dtype = "<f4")
        # Dyadic fractions are exactly representable in both matrix formats.
        values = ((values * 7 + len(header)) % 31 - 15) / 128
        if name.endswith("norm"):
            values.fill(1)
        if name == "actor.readout.tile.bias":
            values[5] = 50  # Prefer a red riichi discard when legal.
        bf16 = name.endswith(".weight") and profile["matrix_dtype"] == "bf16"
        raw = (values.view("<u4") >> 16).astype("<u2") if bf16 else values
        start = len(data)
        data.extend(raw.tobytes())
        header[name] = {"dtype": "BF16" if bf16 else "F32", "shape": shape, "data_offsets": [start, len(data)]}

    def embeddings(role: str) -> None:
        tensor(f"{role}.embed.cell", actor["cell_vocab"], 8)
        tensor(f"{role}.embed.key", actor["keys"], 8)
        tensor(f"{role}.output_norm", 8)

    def readout(name: str, rows: int) -> None:
        tensor(name + ".weight", rows, 8)
        tensor(name + ".bias", rows)

    embeddings("actor")
    for block in ("pre_spatial", "temporal", "post_spatial"):
        prefix = f"actor.blocks.0.{block}"
        tensor(prefix + ".qkv.weight", 16 if block == "temporal" else 24, 8)
        tensor(prefix + ".output.weight", 8, 8)
        tensor(prefix + ".q_norm", 4)
        tensor(prefix + ".k_norm", 4)
    for block in ("pre_ffn", "mid_ffn", "post_ffn"):
        tensor(f"actor.blocks.0.{block}.up.weight", 16, 8)
        tensor(f"actor.blocks.0.{block}.down.weight", 8, 16)
    readout("actor.readout.tile", actor["tile_families"])
    readout("actor.readout.global", 4)

    decoder = profile["outcome"]
    if decoder:
        embeddings("outcome")
        for block in ("temporal", "spatial"):
            tensor(f"outcome.blocks.0.{block}.query.weight", 8, 8)
            tensor(f"outcome.blocks.0.{block}.output.weight", 8, 8)
        tensor("outcome.blocks.0.ffn.gate_value.weight", 32, 8)
        tensor("outcome.blocks.0.ffn.output.weight", 8, 16)
        readout("outcome.readout.tile", actor["tile_families"] * decoder["ending_classes"])
        readout("outcome.readout.global", 4 * decoder["ending_classes"])
        readout("outcome.value", decoder["value_bins"])
        readout("outcome.temperature", 1)
        readout("outcome.tile_danger", 2 * decoder["opponents"] * decoder["tile_danger_classes"])

    encoded = json.dumps(header, separators = (",", ":")).encode()
    encoded += b" " * (-(8 + len(encoded)) % 64)
    return struct.pack("<Q", len(encoded)) + encoded + data
