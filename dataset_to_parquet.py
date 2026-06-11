"""Convert ICT dataset JSONL to verl RL parquet format.

Writes a parquet with the columns verl expects for GRPO training:
  prompt        — list of chat messages [{role, content}, ...] for the reflector
  data_source   — "ict"
  reward_model  — {"ground_truth": ""}  (reward is env-based, not string-match)
  extra_info    — {system_prompt, env_ids, environment, task_type}

Run automatically by the training script, or manually:
  python dataset_to_parquet.py --train dataset/data.jsonl --output-dir dataset/parquet
  python dataset_to_parquet.py --train dataset/train.jsonl --val dataset/val.jsonl \\
      --output-dir dataset/parquet
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Convert ICT JSONL dataset to verl parquet")
    p.add_argument("--train", "-t", default="./dataset/data.jsonl",
                   help="Training JSONL file (default: ./dataset/data.jsonl)")
    p.add_argument("--val", "-v", default=None,
                   help="Validation JSONL file (optional)")
    p.add_argument("--output-dir", "-o", default="./dataset/parquet",
                   help="Output directory for parquet files (default: ./dataset/parquet)")
    return p.parse_args()


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Skip invalid JSON on line {lineno}: {e}", file=sys.stderr)
                continue

            reflector_input = entry.get("reflector_input") or {}
            system_msg = reflector_input.get("system") or ""
            user_msg = reflector_input.get("user") or ""

            rows.append({
                "prompt": [
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": user_msg},
                ],
                "data_source": "ict",
                "reward_model": {"ground_truth": ""},
                "extra_info": {
                    "system_prompt":      entry.get("prompt") or "",
                    "env_ids":            list(entry.get("env_ids") or {}),
                    "original_env_results": dict(entry.get("env_ids") or {}),  # game_id → original success (bool)
                    "environment":        entry.get("environment", "alfworld"),
                    "task_type":          entry.get("task_type"),
                },
            })
    return rows


def jsonl_to_parquet(input_path: str, output_path: str) -> None:
    try:
        import pandas as pd
    except ImportError:
        print("pandas and pyarrow required: pip install pandas pyarrow", file=sys.stderr)
        sys.exit(1)

    rows = load_jsonl(input_path)

    if os.path.exists(output_path):
        os.remove(output_path)
        print(f"Removed existing file: {output_path}")
    pd.DataFrame(rows).to_parquet(output_path, index=False)
    print(f"Wrote {len(rows)} rows → {output_path}")


def main():
    args = parse_args()

    files = [("train", args.train)]
    if args.val:
        files.append(("val", args.val))

    for _, path in files:
        if not os.path.exists(path):
            print(f"Input file not found: {path}", file=sys.stderr)
            sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    for split, path in files:
        out_path = os.path.join(args.output_dir, f"{split}.parquet")
        jsonl_to_parquet(path, out_path)


if __name__ == "__main__":
    main()
