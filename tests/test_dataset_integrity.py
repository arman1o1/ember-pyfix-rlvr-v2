"""Fast offline CI integrity tests for ember-pyfix-rlvr-v2."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SECRET_RE = re.compile(r"LLM_\d{10,}_[A-Za-z0-9_-]{10,}")


def test_row_parity_and_parquet_schema() -> None:
    rlvr = [json.loads(l) for l in (DATA / "ember_pyfix_rlvr_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sft = [json.loads(l) for l in (DATA / "ember_pyfix_sft_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dpo = [json.loads(l) for l in (DATA / "ember_pyfix_dpo_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.read_parquet(DATA / "ember_pyfix_rlvr_v2.parquet")

    assert len(rlvr) == len(sft) == len(df) == 530
    assert len(dpo) == 192
    assert len({r["task_id"] for r in rlvr}) == 530
    assert len({r["content_hash"] for r in rlvr}) == 530


def test_no_leaked_secrets() -> None:
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".py", ".md", ".toml", ".yml"}:
            assert not SECRET_RE.search(p.read_text(encoding="utf-8", errors="ignore")), f"Secret in {p}"
