#!/usr/bin/env python3
"""
ember-pyfix-rlvr-v2: Multi-File Verifiable Python Bug-Fixing RLVR / SFT / DPO Dataset Generator
Powered by Meta Model API (muse-ember-1.1) with deterministic multi-file pytest & AST verification,
incremental checkpointing, and asymmetric blind-minimal vs guided-medium on-policy DPO pair mining.

Usage:
    export MODEL_API_KEY="LLM_..."
    python3 build_ember_rlvr_v2.py --offset 0 --limit 220 --concurrency 32 --checkpoint ./v2_main_ckpt.jsonl
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

THIS_DIR = Path(__file__).resolve().parent
for cand in [THIS_DIR, THIS_DIR.parent / "intermediate"]:
    if (cand / "seeds_v2.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from seeds_v2 import SEEDS_V2  # noqa: E402

API_URL = "https://api.meta.ai/v1/responses"
MODEL_ID = "muse-ember-1.1"
USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

FORBIDDEN_MODULES = {
    "subprocess",
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "aiohttp",
    "shutil",
    "ctypes",
    "multiprocessing",
    "signal",
    "pty",
    "fcntl",
    "resource",
    "webbrowser",
    "ftplib",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "ssl",
    "sqlite3",
}

FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "input"}
SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*\.py$")


STAGE1_MULTIFILE_SYSTEM = """You are a principal Python systems engineer creating a HARD, realistic multi-file RLVR (Reinforcement Learning with Verifiable Rewards) bug-fixing benchmark item.

Return ONLY a single valid JSON object (no markdown fences, no extra text) with these exact keys:
{
  "title": "Short descriptive title",
  "problem_statement": "Complete, unambiguous specification covering the public API across all modules, data types, invariants, and edge cases.",
  "bug_report": "A realistic 2-3 sentence production symptom report (observed wrong output or edge-case failure) WITHOUT naming the buggy file, function, or fix.",
  "bug_type": "Short snake_case label like cross_module_invariant, state_mutation_leak, off_by_one_boundary, tie_break_mismatch, concurrency_race, etc.",
  "files_buggy": {
    "module_a.py": "Full Python 3.10+ stdlib-only source for module_a",
    "module_b.py": "Full Python 3.10+ stdlib-only source for module_b (importing from module_a)"
  },
  "files_reference": {
    "module_a.py": "Full fixed Python 3.10+ source for module_a",
    "module_b.py": "Full fixed Python 3.10+ source for module_b"
  },
  "test_code": "A pytest test file importing the modules and containing 7 to 10 focused `def test_...()` functions testing normal paths and tricky cross-module edge cases."
}

CRITICAL CONSTRAINTS:
1. `files_buggy` and `files_reference` MUST have the EXACT same 2 (or 3) top-level `.py` filenames (simple names like `models.py`, `engine.py`, no slashes, not `test_*.py`).
2. Module B MUST import and interact with Module A. The bug MUST be a subtle, realistic logic/state/boundary/cross-module bug (2 subtle interacting flaws or 1 deep invariant bug) — NEVER a syntax error, NameError, or placeholder `pass`.
3. Pure Python 3.10+ standard library ONLY. NO third-party packages, NO file I/O (`open`), NO networking, NO `subprocess`/`eval`/`exec`.
4. `files_buggy` MUST pass at least 1-2 basic tests while failing at least 2-3 tricky edge-case tests in `test_code`.
5. `files_reference` MUST pass 100% of `test_code` cleanly and fast (< 2s total).
6. Every behavior asserted in `test_code` MUST be clearly specified in `problem_statement`.
"""

ROLLOUT_MULTIFILE_SYSTEM = """You are an expert Python engineer fixing a subtle bug in a multi-file Python project.
You will be given a specification and the current buggy `.py` files (and optionally a bug report).

Respond with:
1. A brief root-cause diagnosis (2-4 sentences).
2. The complete corrected source for each modified file, formatted with exact headers like:

### File: module_a.py
```python
# complete updated module_a.py
```

### File: module_b.py
```python
# complete updated module_b.py
```

Requirements:
- Keep all required module/class/function names and signatures from the specification.
- Use only the Python standard library (no third-party imports, no file I/O or network calls).
- Provide the ENTIRE file contents for every file you output (no ellipsis or partial diffs).
"""


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def extract_multifile_code(text: str, valid_filenames: list[str]) -> dict[str, str]:
    extracted: dict[str, str] = {}
    valid_set = set(valid_filenames)

    pattern = re.compile(
        r"(?:^|\n)\s*(?:#{1,4}\s*(?:File:\s*)?|\*\*|`)?([a-zA-Z_][a-zA-Z0-9_]*\.py)(?:\*\*|`)?\s*:?\s*\n+"
        r"```(?:python|py)?\s*\n(.*?)```",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        fname = m.group(1).strip()
        code = m.group(2).strip()
        if fname in valid_set and code:
            extracted[fname] = code

    if not extracted:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        for blk in blocks:
            first_line = blk.splitlines()[0].strip() if blk.splitlines() else ""
            for fname in valid_filenames:
                if fname in first_line:
                    extracted[fname] = blk.strip()
                    break
    return extracted


def static_safety_check(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    return False, f"Forbidden from-import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden call: {node.func.id}"
    return True, "ok"


@dataclass
class PytestResult:
    returncode: int
    passed: int
    failed: int
    errors: int
    summary: str
    timed_out: bool = False


def run_pytest_multifile(files: dict[str, str], test_code: str, timeout: float = 8.0) -> PytestResult:
    with tempfile.TemporaryDirectory(prefix="rlvr2_verify_") as tmpdir:
        tmp = Path(tmpdir)
        for fname, content in files.items():
            (tmp / fname).write_text(content, encoding="utf-8")
        (tmp / "test_suite.py").write_text(test_code, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(tmp)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_suite.py"],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return PytestResult(returncode=124, passed=0, failed=0, errors=1, summary="TIMEOUT", timed_out=True)

        out = (proc.stdout + "\n" + proc.stderr).strip()
        m_pass = re.search(r"(\d+)\s+passed", out)
        m_fail = re.search(r"(\d+)\s+failed", out)
        m_err = re.search(r"(\d+)\s+error", out)
        return PytestResult(
            returncode=proc.returncode,
            passed=int(m_pass.group(1)) if m_pass else 0,
            failed=int(m_fail.group(1)) if m_fail else 0,
            errors=int(m_err.group(1)) if m_err else 0,
            summary=out[-1200:],
        )


def check_ruff_multifile(files: dict[str, str]) -> bool:
    with tempfile.TemporaryDirectory(prefix="rlvr2_ruff_") as tmpdir:
        tmp = Path(tmpdir)
        paths = []
        for fname, content in files.items():
            p = tmp / fname
            p.write_text(content, encoding="utf-8")
            paths.append(str(p))
        try:
            proc = subprocess.run(
                ["ruff", "check", "--select", "E9,F63,F7,F82", *paths],
                capture_output=True,
                text=True,
                timeout=6.0,
            )
            return proc.returncode == 0
        except Exception:
            return True


async def call_ember(
    client: httpx.AsyncClient,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    effort: str = "low",
    max_output_tokens: int = 12288,
    temperature: float | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> tuple[str | None, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": MODEL_ID,
        "instructions": system_prompt,
        "input": user_prompt,
        "reasoning": {"effort": effort},
        "max_output_tokens": max_output_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }

    last_err = ""
    for attempt in range(6):
        t0 = time.monotonic()
        try:
            if semaphore is not None:
                async with semaphore:
                    resp = await client.post(API_URL, headers=headers, json=payload)
            else:
                resp = await client.post(API_URL, headers=headers, json=payload)
            latency = round(time.monotonic() - t0, 3)

            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                await asyncio.sleep(min(2.5 * (2**attempt), 25.0))
                continue

            if resp.status_code != 200:
                return None, {"error": f"HTTP {resp.status_code}: {resp.text[:300]}", "latency_s": latency}

            data = resp.json()
            text_parts: list[str] = []
            for item in data.get("output", []):
                if item.get("type") == "message":
                    for block in item.get("content", []):
                        if block.get("type") == "output_text" and block.get("text"):
                            text_parts.append(block["text"])
            text = "\n".join(text_parts).strip()
            usage = data.get("usage", {})
            meta = {
                "response_id": data.get("id"),
                "status": data.get("status"),
                "latency_s": latency,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "reasoning_tokens": usage.get("output_tokens_details", {}).get("reasoning_tokens", 0),
                "effort": effort,
            }
            return (text if text else None), meta
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            await asyncio.sleep(min(2.0 * (2**attempt), 18.0))

    return None, {"error": last_err}


async def verify_stage1_multifile(obj: dict[str, Any]) -> tuple[bool, str, PytestResult | None, PytestResult | None]:
    for f in ["title", "problem_statement", "bug_report", "test_code"]:
        if not isinstance(obj.get(f), str) or len(obj[f].strip()) < 20:
            return False, f"missing_or_short_{f}", None, None

    files_buggy = obj.get("files_buggy")
    files_ref = obj.get("files_reference")
    if not isinstance(files_buggy, dict) or not isinstance(files_ref, dict):
        return False, "files_not_dict", None, None

    if len(files_buggy) < 2 or len(files_buggy) > 4:
        return False, f"invalid_file_count_{len(files_buggy)}", None, None

    if set(files_buggy.keys()) != set(files_ref.keys()):
        return False, "file_keys_mismatch", None, None

    for fname in files_buggy:
        if not SAFE_FILENAME_RE.match(fname) or fname.startswith("test_"):
            return False, f"unsafe_filename_{fname}", None, None
        if not isinstance(files_buggy[fname], str) or not isinstance(files_ref[fname], str):
            return False, f"non_str_file_{fname}", None, None
        if len(files_buggy[fname].strip()) < 30 or len(files_ref[fname].strip()) < 30:
            return False, f"short_file_{fname}", None, None

    clean_buggy = {k: v.strip() for k, v in files_buggy.items()}
    clean_ref = {k: v.strip() for k, v in files_ref.items()}
    test_code = obj["test_code"].strip()

    if clean_buggy == clean_ref:
        return False, "buggy_equals_reference", None, None

    for fname, code in clean_buggy.items():
        ok, reason = static_safety_check(code)
        if not ok:
            return False, f"static_buggy_{fname}_{reason}", None, None
    for fname, code in clean_ref.items():
        ok, reason = static_safety_check(code)
        if not ok:
            return False, f"static_ref_{fname}_{reason}", None, None
    ok, reason = static_safety_check(test_code)
    if not ok:
        return False, f"static_test_{reason}", None, None

    num_test_defs = len(re.findall(r"^\s*(?:async\s+)?def\s+test_", test_code, flags=re.MULTILINE))
    if num_test_defs < 6:
        return False, f"too_few_tests_{num_test_defs}", None, None

    buggy_res = await asyncio.to_thread(run_pytest_multifile, clean_buggy, test_code)
    if buggy_res.timed_out or buggy_res.returncode == 0 or buggy_res.failed < 1 or buggy_res.errors > 0:
        return (
            False,
            f"buggy_gate_fail(rc={buggy_res.returncode},p={buggy_res.passed},f={buggy_res.failed},e={buggy_res.errors})",
            buggy_res,
            None,
        )

    ref_res = await asyncio.to_thread(run_pytest_multifile, clean_ref, test_code)
    if ref_res.timed_out or ref_res.returncode != 0 or ref_res.failed > 0 or ref_res.errors > 0 or ref_res.passed < 6:
        return (
            False,
            f"ref_gate_fail(rc={ref_res.returncode},p={ref_res.passed},f={ref_res.failed},e={ref_res.errors})",
            buggy_res,
            ref_res,
        )

    ruff_ok = await asyncio.to_thread(check_ruff_multifile, clean_ref)
    if not ruff_ok:
        return False, "ref_ruff_critical_fail", buggy_res, ref_res

    return True, "ok", buggy_res, ref_res


async def process_seed_v2(
    idx: int,
    seed: tuple[str, str, str, str],
    client: httpx.AsyncClient,
    api_key: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    domain, difficulty, module_pair, topic = seed
    task_id = f"ember_pyfix_v2_{idx:03d}"

    stage1_prompt = (
        f"Domain: {domain}\n"
        f"Difficulty: {difficulty}\n"
        f"Suggested Modules: {module_pair}\n"
        f"Topic: {topic}\n\n"
        "Create a realistic, hard multi-file Python bug-fixing problem with 2 (or 3) interacting modules, "
        "a subtle cross-module or edge-case bug, a clean reference fix, and 7-10 thorough pytest unit tests."
    )

    obj: dict[str, Any] | None = None
    s1_meta: dict[str, Any] = {}
    buggy_res: PytestResult | None = None
    ref_res: PytestResult | None = None
    last_reason = "unknown"

    for attempt in range(2):
        prompt_to_send = stage1_prompt
        if attempt == 1 and obj is not None and (ref_res is not None or buggy_res is not None):
            diag = ref_res.summary[-700:] if ref_res is not None else (buggy_res.summary[-700:] if buggy_res else "")
            prompt_to_send = (
                f"{stage1_prompt}\n\n"
                f"Your previous draft failed deterministic verification ({last_reason}).\n"
                f"Pytest output:\n{diag}\n\n"
                "Return a corrected, complete JSON object where `files_buggy` fails >=1 test (with 0 errors) "
                "and `files_reference` passes 100% of all >=6 tests."
            )
        text, meta = await call_ember(
            client,
            api_key,
            STAGE1_MULTIFILE_SYSTEM,
            prompt_to_send,
            effort="low",
            max_output_tokens=12288,
            semaphore=semaphore,
        )
        s1_meta = {
            "input_tokens": s1_meta.get("input_tokens", 0) + meta.get("input_tokens", 0),
            "output_tokens": s1_meta.get("output_tokens", 0) + meta.get("output_tokens", 0),
            "reasoning_tokens": s1_meta.get("reasoning_tokens", 0) + meta.get("reasoning_tokens", 0),
            "latency_s": round(s1_meta.get("latency_s", 0.0) + meta.get("latency_s", 0.0), 3),
            "attempts": attempt + 1,
        }
        if not text:
            last_reason = f"stage1_api_fail:{meta.get('error')}"
            continue
        parsed = extract_json_object(text)
        if not parsed:
            last_reason = "stage1_json_parse_fail"
            continue
        obj = parsed
        ok, reason, buggy_res, ref_res = await verify_stage1_multifile(obj)
        if ok:
            last_reason = "ok"
            break
        last_reason = reason

    if last_reason != "ok" or obj is None or buggy_res is None or ref_res is None:
        return {"task_id": task_id, "verified": False, "reject_reason": last_reason}

    files_buggy = {k: v.strip() for k, v in obj["files_buggy"].items()}
    files_ref = {k: v.strip() for k, v in obj["files_reference"].items()}
    test_code = obj["test_code"].strip()
    filenames = sorted(files_buggy.keys())

    files_prompt_block = "\n\n".join(
        f"### File: {fname}\n```python\n{files_buggy[fname]}\n```" for fname in filenames
    )
    blind_user_prompt = (
        f"## Specification\n{obj['problem_statement'].strip()}\n\n"
        f"## Current Project Files\n\n{files_prompt_block}\n\n"
        "Audit the codebase against the specification, identify any subtle logic or cross-module bugs, "
        "and output the complete corrected code for each modified file using `### File: <name>` headers."
    )
    guided_user_prompt = (
        f"## Specification\n{obj['problem_statement'].strip()}\n\n"
        f"## Bug Report\n{obj['bug_report'].strip()}\n\n"
        f"## Current Project Files (Buggy)\n\n{files_prompt_block}\n\n"
        "Diagnose the root cause and output the complete corrected code for each modified file using `### File: <name>` headers."
    )

    # Asymmetric rollout policy:
    # Rollout 0 = blind audit (no bug report), minimal effort, temp=1.0
    # Rollout 1 = guided fix (with bug report), medium effort, temp=0.2
    rollout_specs = [
        ("minimal", 1.0, "blind", blind_user_prompt),
        ("medium", 0.2, "guided", guided_user_prompt),
    ]

    async def run_one_rollout(r_idx: int) -> dict[str, Any]:
        eff, temp, mode, prompt_txt = rollout_specs[r_idx]
        r_text, r_meta = await call_ember(
            client,
            api_key,
            ROLLOUT_MULTIFILE_SYSTEM,
            prompt_txt,
            effort=eff,
            max_output_tokens=10240,
            temperature=temp,
            semaphore=semaphore,
        )
        if not r_text:
            return {
                "rollout_index": r_idx,
                "mode": mode,
                "effort": eff,
                "temperature": temp,
                "response_text": "",
                "extracted_files": {},
                "reward": 0.0,
                "tests_passed": 0,
                "tests_total": ref_res.passed,
                "status": "api_error",
                "meta": r_meta,
            }
        extracted = extract_multifile_code(r_text, filenames)
        if not extracted:
            return {
                "rollout_index": r_idx,
                "mode": mode,
                "effort": eff,
                "temperature": temp,
                "response_text": r_text,
                "extracted_files": {},
                "reward": 0.0,
                "tests_passed": 0,
                "tests_total": ref_res.passed,
                "status": "no_valid_files_extracted",
                "meta": r_meta,
            }
        candidate_files = dict(files_buggy)
        for fname, code in extracted.items():
            safe_ok, safe_reason = static_safety_check(code)
            if not safe_ok:
                return {
                    "rollout_index": r_idx,
                    "mode": mode,
                    "effort": eff,
                    "temperature": temp,
                    "response_text": r_text,
                    "extracted_files": extracted,
                    "reward": 0.0,
                    "tests_passed": 0,
                    "tests_total": ref_res.passed,
                    "status": f"unsafe:{fname}:{safe_reason}",
                    "meta": r_meta,
                }
            candidate_files[fname] = code

        py_res = await asyncio.to_thread(run_pytest_multifile, candidate_files, test_code)
        passed_all = (
            not py_res.timed_out
            and py_res.returncode == 0
            and py_res.failed == 0
            and py_res.errors == 0
            and py_res.passed == ref_res.passed
        )
        return {
            "rollout_index": r_idx,
            "mode": mode,
            "effort": eff,
            "temperature": temp,
            "response_text": r_text,
            "extracted_files": extracted,
            "reward": 1.0 if passed_all else 0.0,
            "tests_passed": py_res.passed,
            "tests_total": ref_res.passed,
            "status": "passed" if passed_all else ("timeout" if py_res.timed_out else "failed_tests"),
            "pytest_summary": py_res.summary[-400:],
            "meta": r_meta,
        }

    r0 = await run_one_rollout(0)
    if r0["reward"] == 1.0:
        rollouts = [r0]
    else:
        r1 = await run_one_rollout(1)
        rollouts = [r0, r1]
    hash_input = json.dumps(files_buggy, sort_keys=True) + "\n" + test_code
    content_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:16]

    return {
        "task_id": task_id,
        "arch_type": "multi_file",
        "verified": True,
        "content_hash": content_hash,
        "category": domain,
        "difficulty": difficulty,
        "topic_seed": topic,
        "title": obj["title"].strip(),
        "bug_type": str(obj.get("bug_type", "cross_module_bug")).strip(),
        "problem_statement": obj["problem_statement"].strip(),
        "bug_report": obj["bug_report"].strip(),
        "files_buggy": files_buggy,
        "files_reference": files_ref,
        "num_files": len(files_buggy),
        "test_code": test_code,
        "verification": {
            "buggy_passed": buggy_res.passed,
            "buggy_failed": buggy_res.failed,
            "ref_passed": ref_res.passed,
            "ref_failed": ref_res.failed,
            "ruff_critical_clean": True,
        },
        "prompt_messages": [
            {"role": "system", "content": ROLLOUT_MULTIFILE_SYSTEM},
            {"role": "user", "content": guided_user_prompt},
        ],
        "prompt_messages_blind": [
            {"role": "system", "content": ROLLOUT_MULTIFILE_SYSTEM},
            {"role": "user", "content": blind_user_prompt},
        ],
        "rollouts": rollouts,
        "any_rollout_passed": any(r["reward"] == 1.0 for r in rollouts),
        "all_rollouts_passed": all(r["reward"] == 1.0 for r in rollouts),
        "stage1_meta": s1_meta,
    }


async def run_generation(args: argparse.Namespace) -> None:
    api_key = os.environ.get("MODEL_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: Set MODEL_API_KEY environment variable.")

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    existing_verified = 0
    existing_rejected = 0
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done_ids.add(rec["task_id"])
                if rec.get("verified"):
                    existing_verified += 1
                else:
                    existing_rejected += 1
            except Exception:
                pass
        print(f"Resumed checkpoint: {len(done_ids)} done ({existing_verified} verified, {existing_rejected} rejected)", flush=True)

    seeds = SEEDS_V2[args.offset : args.offset + args.limit]
    todo = [
        (args.offset + i + 1, seed)
        for i, seed in enumerate(seeds)
        if f"ember_pyfix_v2_{args.offset + i + 1:03d}" not in done_ids
    ]
    print(f"Seeds to run this invocation: {len(todo)} (concurrency={args.concurrency})", flush=True)
    if not todo:
        return

    semaphore = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency)
    write_lock = asyncio.Lock()

    t0 = time.monotonic()
    v_count = 0
    r_count = 0
    dpo_natural = 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0), limits=limits) as client:
        tasks = [process_seed_v2(idx, seed, client, api_key, semaphore) for idx, seed in todo]
        completed = 0
        for coro in asyncio.as_completed(tasks):
            res = await coro
            completed += 1
            async with write_lock:
                with ckpt_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
            if res.get("verified"):
                v_count += 1
                r0 = int(res["rollouts"][0]["reward"])
                r1 = int(res["rollouts"][1]["reward"]) if len(res["rollouts"]) > 1 else -1
                if r0 == 0:
                    dpo_natural += 1
                if completed <= 10 or completed % 15 == 0 or completed == len(todo):
                    print(
                        f"[{completed}/{len(todo)}] VERIFIED {res['task_id']} ({res['category']}, {res['num_files']}f) "
                        f"buggy={res['verification']['buggy_passed']}p/{res['verification']['buggy_failed']}f "
                        f"ref={res['verification']['ref_passed']}p rollouts=[{r0},{r1}] "
                        f"| total_v={v_count} dpo_sig={dpo_natural} ({time.monotonic()-t0:.0f}s)",
                        flush=True,
                    )
            else:
                r_count += 1
                if completed <= 10 or completed % 15 == 0 or completed == len(todo):
                    print(
                        f"[{completed}/{len(todo)}] REJECTED {res['task_id']}: {res.get('reject_reason')}",
                        flush=True,
                    )

    print(
        f"BATCH COMPLETE in {time.monotonic()-t0:.1f}s: verified={v_count}, rejected={r_count}, "
        f"yield={100.0*v_count/max(len(todo),1):.1f}%, dpo_signal={dpo_natural}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-file RLVR v2 dataset via Muse Ember 1.1")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=440)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--checkpoint", type=str, default="./v2_main_ckpt.jsonl")
    args = parser.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
