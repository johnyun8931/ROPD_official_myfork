#!/usr/bin/env python3
"""Build an offline teacher-response index for ROPD training.

Usage:
    uv run --no-sync python scripts/build_teacher_index.py [OPTIONS]

The script reads the training parquet, calls the teacher model N times per
prompt (concurrently), and writes a JSONL file that ROPD's offline_index
provider can replay deterministically during training.

Environment variables (or .env at repo root):
    OPENAI_API_KEY      Required. Teacher API key.
    OPENAI_BASE_URL     Optional. Override for non-OpenAI endpoints.
    ROPD_TEACHER_MODEL  Override teacher model name.

Options override env vars; env vars override defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap: make repo root importable and load .env
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(_REPO_ROOT / ".env", override=False)

# ---------------------------------------------------------------------------
# Project imports (after sys.path is set up)
# ---------------------------------------------------------------------------

from algo.openai_env import apply_selected_openai_profile_to_environment
from algo.ropd_prompts import PROMPT_TEMPLATE_VERSION, build_teacher_input_messages
from algo.ropd_teacher_index import (
    OFFLINE_TEACHER_MULTI_ANSWER_SCHEMA_VERSION,
    build_teacher_fingerprint_payload,
    hash_canonical_raw_prompt,
    hash_teacher_fingerprint,
)
from algo.ropd_pipeline import normalize_raw_prompt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stable_json_dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _load_parquet(path: Path) -> list[dict]:
    try:
        import pandas as pd
    except ImportError:
        raise SystemExit("pandas is required: uv run --no-sync pip install pandas pyarrow")

    df = pd.read_parquet(path)
    return df.to_dict(orient="records")


def _extract_uid(row: dict, row_index: int) -> str:
    for key in ("uid", "index"):
        if key in row and row[key] is not None:
            return str(row[key])
    # check inside extra_info dict (format written by convert_aime26.py)
    extra = row.get("extra_info")
    if isinstance(extra, dict) and extra.get("index") is not None:
        return str(extra["index"])
    raise ValueError(
        f"Row {row_index} has no 'uid', 'index', or 'extra_info.index' column. "
        "The parquet must contain a stable identifier column."
    )


def _extract_raw_prompt(row: dict, uid: str) -> object:
    for key in ("raw_prompt", "prompt"):
        if key in row and row[key] is not None:
            return row[key]
    raise ValueError(f"Row uid={uid!r} has no 'raw_prompt' or 'prompt' column.")


def _load_done_uids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    done: set[str] = set()
    with output_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                done.add(str(record["uid"]))
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def _call_teacher(client, messages: list[dict], *, model: str, max_tokens: int, timeout: float) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return response.choices[0].message.content or ""


def _fetch_teacher_answers(
    client,
    raw_prompt: object,
    *,
    model: str,
    count: int,
    max_tokens: int,
    timeout: float,
    max_retries: int = 3,
) -> tuple[str, ...]:
    messages = build_teacher_input_messages(raw_prompt)
    answers: list[str] = []

    def _fetch_one(_: int) -> str:
        for attempt in range(max_retries):
            try:
                return _call_teacher(client, messages, model=model, max_tokens=max_tokens, timeout=timeout)
            except Exception as exc:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                log.warning("Teacher call failed (attempt %d/%d): %s — retrying in %ds", attempt + 1, max_retries, exc, wait)
                time.sleep(wait)
        raise RuntimeError("unreachable")

    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(_fetch_one, i) for i in range(count)]
        for fut in futures:
            answers.append(fut.result())

    return tuple(answers)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _build_fingerprint(
    *,
    model: str,
    base_url: str | None,
    reasoning_effort: str | None,
    max_output_tokens: int,
    temperature: float | None,
    top_p: float | None,
    timeout_seconds: float,
) -> dict:
    return build_teacher_fingerprint_payload(
        provider="openai_compatible",
        model=model,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        timeout_seconds=timeout_seconds,
        prompt_template_version=PROMPT_TEMPLATE_VERSION,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("DATA_ROOT", "datasets/unified"),
        help="Dataset root (default: %(default)s)",
    )
    parser.add_argument(
        "--task",
        default=os.environ.get("ROPD_TRAIN_TASK", "math/dapo-math-17k"),
        help="Task subpath under DATA_ROOT (default: %(default)s)",
    )
    parser.add_argument(
        "--train-file",
        default=None,
        help="Override path to train.parquet directly (skips --data-root / --task).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output JSONL path. Defaults to "
            "<DATA_ROOT>/<task>/artifacts/teacher_index/shared-teacher-index.jsonl"
        ),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("ROPD_TEACHER_MODEL", "gpt-5.2-chat-latest"),
        help="Teacher model name (default: %(default)s)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=int(os.environ.get("ROPD_TEACHER_ANSWER_COUNT", "4")),
        help="Number of teacher answers per prompt (default: %(default)s)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of prompts processed in parallel (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Max output tokens per teacher call (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Per-request timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Reasoning effort (e.g. 'high') — leave unset for most models.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature. Leave unset to use model default.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print config and first record without writing anything.",
    )
    args = parser.parse_args()

    # Resolve paths
    data_root = Path(args.data_root)
    train_file = Path(args.train_file) if args.train_file else data_root / args.task / "train.parquet"
    output_path = (
        Path(args.output)
        if args.output
        else data_root / args.task / "artifacts" / "teacher_index" / "shared-teacher-index.jsonl"
    )

    # OpenAI client
    apply_selected_openai_profile_to_environment()
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set. Export it or add it to .env.")

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)

    # Build fingerprint — must match what judge_providers.yaml will produce at training time
    fingerprint = _build_fingerprint(
        model=args.model,
        base_url=base_url,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=None,
        timeout_seconds=args.timeout,
    )
    fingerprint_digest = hash_teacher_fingerprint(fingerprint)

    log.info("Teacher model     : %s", args.model)
    log.info("Base URL          : %s", base_url or "(OpenAI default)")
    log.info("Answers per prompt: %d", args.count)
    log.info("Concurrency       : %d prompts", args.concurrency)
    log.info("Max tokens        : %d", args.max_tokens)
    log.info("Timeout           : %.0fs", args.timeout)
    log.info("Fingerprint SHA256: %s", fingerprint_digest[:16] + "…")
    log.info("Train parquet     : %s", train_file)
    log.info("Output JSONL      : %s", output_path)

    if args.dry_run:
        log.info("Dry-run mode — not reading parquet or writing output.")
        return

    # Load parquet
    if not train_file.exists():
        raise SystemExit(f"Training parquet not found: {train_file}")
    log.info("Loading parquet …")
    rows = _load_parquet(train_file)
    log.info("Loaded %d rows", len(rows))

    # Deduplicate by uid (same prompt may appear multiple times in a batch)
    uid_to_row: dict[str, dict] = {}
    for i, row in enumerate(rows):
        uid = _extract_uid(row, i)
        if uid not in uid_to_row:
            uid_to_row[uid] = row
    log.info("%d unique UIDs", len(uid_to_row))

    # Resume: skip already-written UIDs
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_uids = _load_done_uids(output_path)
    if done_uids:
        log.info("Resuming: %d UIDs already in output, skipping.", len(done_uids))

    pending: list[tuple[str, dict]] = [
        (uid, row) for uid, row in uid_to_row.items() if uid not in done_uids
    ]
    log.info("%d UIDs to process", len(pending))

    if not pending:
        log.info("Nothing to do — index is complete.")
        return

    # Process
    completed = 0
    errors = 0

    def _process_one(uid: str, row: dict) -> str | None:
        raw_prompt = _extract_raw_prompt(row, uid)
        normalized = normalize_raw_prompt(raw_prompt)
        raw_prompt_hash = hash_canonical_raw_prompt(normalized)
        answers = _fetch_teacher_answers(
            client,
            normalized,
            model=args.model,
            count=args.count,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
        record = {
            "schema_version": OFFLINE_TEACHER_MULTI_ANSWER_SCHEMA_VERSION,
            "uid": uid,
            "raw_prompt_hash": raw_prompt_hash,
            "teacher_answers": list(answers),
            "teacher_fingerprint": fingerprint,
        }
        return json.dumps(record, ensure_ascii=False)

    with output_path.open("a", encoding="utf-8") as out_fh:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            future_to_uid = {pool.submit(_process_one, uid, row): uid for uid, row in pending}
            total = len(future_to_uid)
            for fut in as_completed(future_to_uid):
                uid = future_to_uid[fut]
                try:
                    line = fut.result()
                    if line:
                        out_fh.write(line + "\n")
                        out_fh.flush()
                    completed += 1
                except Exception as exc:
                    log.error("uid=%s failed: %s", uid, exc)
                    errors += 1
                    completed += 1

                if completed % 50 == 0 or completed == total:
                    log.info("Progress: %d/%d (errors: %d)", completed, total, errors)

    log.info("Done. Written to %s", output_path)
    if errors:
        log.warning("%d prompts failed — re-run to resume.", errors)
        sys.exit(1)


if __name__ == "__main__":
    main()
