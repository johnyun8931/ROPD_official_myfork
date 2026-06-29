#!/usr/bin/env python3
"""Convert aime-26 JSONL to the parquet format expected by ROPD.

Usage:
    uv run --no-sync python scripts/convert_aime26.py

Output:
    datasets/unified/aime-26/test.parquet
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_JSONL = REPO_ROOT / "datasets/unified/aime-26/aime2026.jsonl"
OUTPUT_PARQUET = REPO_ROOT / "datasets/unified/aime-26/train.parquet"

SYSTEM_PROMPT = (
    "You are a mathematical problem-solving expert. "
    "Think step by step and put your final answer in \\boxed{}."
)


def main() -> None:
    rows = []
    with INPUT_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            rows.append({
                "data_source": "aime-26",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["problem"]},
                ],
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": [str(item["answer"])],
                },
                "extra_info": {
                    "index": str(item["id"]),
                    "answer": str(item["answer"]),
                    "problem": item["problem"],
                },
            })

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, OUTPUT_PARQUET)
    print(f"Wrote {len(rows)} rows to {OUTPUT_PARQUET}")


if __name__ == "__main__":
    main()
