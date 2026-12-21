# SPDX-License-Identifier: Apache-2.0
"""The glimmer15 launcher hands vLLM the arguments its numerics rely on.

A recording interpreter stands in for the server, so the exact argument
list is checked without a model or a GPU.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/serve_recipe_glimmer15.sh"


def _launch(tmp_path: Path, **env: str) -> tuple[int, list[str], str]:
    """Run the launcher's ``serve`` with a recording interpreter."""
    for name in ("model/config.json", "draft/config.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    capture = tmp_path / "argv.txt"
    stub = tmp_path / "python.sh"
    # The spec-config helper runs ``python - <draft> <ns>``; anything else is
    # the server launch, whose argv is what the test reads.
    stub.write_text(
        f"""#!/bin/sh
if [ "$1" = "-" ]; then
  spec='{{"method": "dflash", '
  spec="$spec"'"num_speculative_tokens": '"$3"', "kv_cache_dtype": "bfloat16"}}'
  echo "$spec"
  exit 0
fi
printf "%s\\0" "$@" > "{capture}"
"""
    )
    stub.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", str(LAUNCHER), "serve"],
        env={
            **os.environ,
            "VLLM_PYTHON": str(stub),
            "MODEL_DIR": str(tmp_path / "model"),
            "DRAFT_MODEL_DIR": str(tmp_path / "draft"),
            "LOG_DIR": str(tmp_path / "logs"),
            "API_KEY_FILE": "",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    argv = (
        [a.decode() for a in capture.read_bytes().split(b"\0") if a]
        if capture.exists()
        else []
    )
    return result.returncode, argv, result.stderr


def _value(argv: list[str], flag: str) -> str:
    at = argv.index(flag)
    return argv[at + 1]


def test_sliding_window_layers_keep_bf16_kv(tmp_path):
    """The published checkpoint quantizes the K/V of its 13 global layers
    and keeps its 39 sliding-window layers in BF16 with a 2048 window. The
    skip list takes bare attention kinds: quoted as a JSON array the flag is
    one literal string that matches no layer, and every layer gets q4 K/V
    and no window (that was the recipe's first form: 105 tok/s at W1 C32
    44k instead of 218-238)."""
    code, argv, stderr = _launch(tmp_path)
    assert code == 0, stderr
    skip_at = argv.index("--kv-cache-dtype-skip-layers")
    assert argv[skip_at + 1] == "sliding_window"
    assert argv[skip_at + 2].startswith("--")  # one bare token, not a list
    assert _value(argv, "--kv-cache-dtype") == "q4_gs32_zpf16"


def test_default_serving_arguments(tmp_path):
    code, argv, stderr = _launch(tmp_path)
    assert code == 0, stderr
    assert _value(argv, "--tensor-parallel-size") == "4"
    assert _value(argv, "--max-model-len") == "1048576"
    assert _value(argv, "--max-num-seqs") == "32"
    names_at = argv.index("--served-model-name")
    assert argv[names_at + 1] == "muse-glimmer-1.5-30b-int4"
    assert "default" in argv[names_at + 1 : names_at + 3]
    spec = json.loads(_value(argv, "--speculative-config"))
    assert spec["num_speculative_tokens"] == 3
    assert spec["kv_cache_dtype"] == "bfloat16"
    assert "--mm-encoder-tp-mode" in argv and "data" in argv


@pytest.mark.parametrize(
    "layout,tp,dps",
    [("tp4", "4", "1"), ("tp2dp2", "2", "2"), ("dp4", "1", "4"), ("tp1", "1", "1")],
)
def test_layout_shorthand_sets_the_parallel_sizes(tmp_path, layout, tp, dps):
    """LAYOUT names a parallel layout: how far a layer's weights are split
    over XGMI (TP) and how many whole-model replicas serve requests (DP)."""
    code, argv, stderr = _launch(tmp_path, LAYOUT=layout)
    assert code == 0, stderr
    assert _value(argv, "--tensor-parallel-size") == tp
    assert _value(argv, "--data-parallel-size") == dps


def test_unknown_layout_refuses_the_boot(tmp_path):
    code, argv, stderr = _launch(tmp_path, LAYOUT="tp3")
    assert code == 2 and not argv
    assert "LAYOUT=tp3" in stderr


def test_an_int8_lever_refuses_the_boot(tmp_path):
    """No gfx908 INT8 lever may touch the checkpoint's numerics."""
    for lever in ("VLLM_GFX908_INT8_LM_HEAD", "VLLM_GFX908_ACT_QUANT"):
        code, argv, stderr = _launch(tmp_path, **{lever: "round"})
        assert code == 2, (lever, stderr)
        assert lever in stderr
        assert argv == []  # nothing was launched
