"""Run the MJAI client in both live and analysis mode."""

import json
from pathlib import Path
import subprocess

import pytest

from packages import manifest, package


def test_four_player_analysis_with_outcome(build: Path, tmp_path: Path) -> None:
    cli_bin = build / "mikiri-cli"
    p4 = tmp_path / "模型 🀄" / "analysis.mikiri"
    p4.parent.mkdir()
    p4.write_bytes(package(manifest(4, matrix_dtype = "bf16", outcome = True)))
    lines_4p = "\n".join(json.dumps(ev, separators = (",", ":")) for ev in [
        {"type": "start_game"},
        {
            "type": "start_kyoku", "bakaze": "E", "dora_marker": "1m", "kyoku": 1, "honba": 0, "kyotaku": 0,
            "oya": 0, "scores": [25000, 25000, 25000, 25000],
            "tehais": [
                ["1m", "2m", "3m", "4p", "5pr", "6p", "1s", "2s", "3s", "E", "E", "P", "F"],
                ["?"] * 13, ["?"] * 13, ["?"] * 13,
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "C"},
    ]) + "\n"

    proc_4p = subprocess.run(
        [str(cli_bin), "--model", str(p4), "--seat", "0", "--analyze", "--outcome", "--top-k", "3",
         "--bot", "A"],
        input = lines_4p, text = True, capture_output = True, check = True,
    )
    out_lines = [json.loads(ln) for ln in proc_4p.stdout.strip().splitlines()]
    assert len(out_lines) == 3
    last = out_lines[-1]
    assert last["acted"] is True
    assert last["reply"]["type"] == "dahai"
    assert len(last["top_k"]) == 3
    assert len(last["top_k"][0]["outcome"]) == 32
    assert len(last["value_probs"]) == 64
    assert sum(last["value_probs"]) == pytest.approx(1, abs = 1e-6)
    assert last["temperature"] > 0
    assert last["tile_danger"]["physical_tiles"] == 37
    assert last["tile_danger"]["opponents"] == 3
    assert last["tile_danger"]["classes"] == 7


def test_three_player_live_reply(build: Path, tmp_path: Path) -> None:
    cli_bin = build / "mikiri-cli"
    p3 = tmp_path / "live.mikiri"
    p3.write_bytes(package(manifest(3, matrix_dtype = "bf16", outcome = False)))
    ev_start_3p = {
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1m", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [35000, 35000, 35000],
        "tehais": [
            ["1m", "9m", "1p", "2p", "3p", "4p", "5pr", "6p", "1s", "2s", "3s", "N", "E"],
            ["?"] * 13, ["?"] * 13,
        ],
    }
    ev_tsumo_3p = {"type": "tsumo", "actor": 0, "pai": "5sr"}

    with subprocess.Popen(
        [str(cli_bin), "--model", str(p3), "--seat", "0",
         "--bot", "A"],
        stdin = subprocess.PIPE, stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True,
    ) as proc_3p:
        assert proc_3p.stdin is not None and proc_3p.stdout is not None
        # Synchronous handshake: non-acting start_kyoku MUST yield {"type":"none"} immediately before next write.
        proc_3p.stdin.write(json.dumps(ev_start_3p, separators = (",", ":")) + "\n")
        proc_3p.stdin.flush()
        reply_start = json.loads(proc_3p.stdout.readline())
        assert reply_start == {"type": "none"}

        proc_3p.stdin.write(json.dumps(ev_tsumo_3p, separators = (",", ":")) + "\n")
        proc_3p.stdin.flush()
        reply_3p = json.loads(proc_3p.stdout.readline())
        assert reply_3p["actor"] == 0
        assert reply_3p["type"] in ("dahai", "kita", "reach")
        proc_3p.stdin.close()
        assert proc_3p.wait(timeout = 10) == 0


@pytest.mark.parametrize("args", [[], ["--bot"]])
def test_cli_requires_bot(build: Path, args: list[str]) -> None:
    result = subprocess.run(
        [build / "mikiri-cli", "--model", "sample.mikiri", "--seat", "0", *args],
        text = True, capture_output = True, check = False,
    )
    assert result.returncode == 2
    assert "--bot" in result.stderr
