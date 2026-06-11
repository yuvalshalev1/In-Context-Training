"""Dataset generation script for ICT (In-Context Training).

Runs the ICT loop for N turns × (R runs per task type).
  --runs 2 --task-types 5 6  →  2 runs on type 5, 2 runs on type 6 (4 runs total)

With --turns 4 each run produces 4 rows:
  turn 0 — default init prompt evaluated
  turn 1 — 1st reflection-generated prompt evaluated
  turn 2 — 2nd reflection-generated prompt evaluated
  turn 3 — 3rd reflection-generated prompt evaluated; the 4th reflection output
            is recorded in row 3 but never evaluated (no more episodes after it)

Seed: resets to --start-seed for each task type, increments by 1 per run within that type.
  e.g. --runs 2 --task-types 5 6 --start-seed 1234:
    type 5 run 0 → seed 1234,  type 5 run 1 → seed 1235
    type 6 run 0 → seed 1234,  type 6 run 1 → seed 1235

Each row contains:
  run_id, turn, environment, task_type, agent_model, reflector_model, timestamp
  prompt          — system prompt used for this batch of episodes
  win_rate        — fraction of episodes that succeeded
  env_ids         — {game_id: success_bool}  (same as MetaGym info dict)
  num_episodes, num_successes
  trajectories    — list of full Trajectory dicts (raw data for later formatting)
  reflection      — {analysis, improved_prompt}  ← reference only

A stats file (<output>.stats.json) is written at the end with:
  - per-env_id appearance counts
  - win_rate histogram and summary statistics (combined + per task type)

Usage:
    # ALFWorld
    python create_dataset.py --env alfworld --turns 10 --runs 2 --task-types 1 2 3 --base-url http://localhost:8000/v1
    python create_dataset.py --turns 5 --runs 1 --task-types 5 --agent-model gpt-4o

    # MiniHack
    python create_dataset.py --env minihack --turns 10 --runs 5 \\
        --task-types MiniHack-Room-Random-5x5-v0 MiniHack-Eat-v0 \\
        --num-envs 3 --base-url http://localhost:8000/v1
"""

import argparse
import json
import math
import os
import uuid
from collections import Counter, defaultdict
from datetime import datetime

from metagym import Actor, Reflector
from metagym.envs.alfworld import ALFWorldMetaEnv
from metagym.envs.alfworld.prompts import SYSTEM_PROMPT as ALFWORLD_SYSTEM_PROMPT
from metagym.envs.minihack import MiniHackMetaEnv, MINIHACK_TRAIN_SEEDS
from metagym.envs.minihack.prompts import SYSTEM_PROMPT as MINIHACK_SYSTEM_PROMPT


ALFWORLD_TASK_TYPE_NAMES = {
    1: "pick_and_place",
    2: "look_at_obj",
    3: "pick_clean_then_place",
    4: "pick_heat_then_place",
    5: "pick_cool_then_place",
    6: "pick_two_obj",
}

DEFAULT_AGENT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_MINIHACK_ENV = "MiniHack-Room-Random-5x5-v0"


def parse_args():
    p = argparse.ArgumentParser(description="Generate ICT dataset of prompt–reflection pairs")
    p.add_argument("--env", type=str, default="alfworld", choices=["alfworld", "minihack"],
                   help="Environment to use (default: alfworld)")
    p.add_argument("--turns", "-n", type=int, default=10,
                   help="ICT turns per run (default: 10). "
                        "Each turn evaluates one prompt; the final turn's reflection is recorded but not evaluated.")
    p.add_argument("--runs", "-r", type=int, default=1,
                   help="Number of runs per task type (default: 1)")
    p.add_argument("--num-envs", "-k", type=int, default=3,
                   help="Parallel environments per turn / train batch size (default: 3)")
    p.add_argument("--task-types", type=str, nargs="+",
                   default=None,
                   help="ALFWorld: int task types 1-6 (default: all 6). "
                        "MiniHack: gymnasium env ID strings "
                        "(default: MiniHack-Room-Random-5x5-v0).")
    p.add_argument("--agent-model", type=str, default=DEFAULT_AGENT_MODEL,
                   help=f"Actor/agent model (default: {DEFAULT_AGENT_MODEL})")
    p.add_argument("--reflector-model", type=str, default=None,
                   help="Reflector model (default: same as agent, shared server)")
    p.add_argument("--output", "-o", type=str, default="./dataset/data.jsonl",
                   help="Output JSONL file — appended to if it exists (default: ./dataset/data.jsonl)")
    p.add_argument("--base-url", type=str, default=None,
                   help="Base URL of a running vLLM server. If omitted, one is auto-launched.")
    p.add_argument("--reflector-base-url", type=str, default=None,
                   help="Base URL for the reflector server (only needed when using a separate model)")
    p.add_argument("--start-seed", type=int, default=1234,
                   help="Starting RNG seed per task type. Increments by 1 per run within a type (default: 1234)")
    p.add_argument("--thoughts", action="store_true",
                   help="Include agent thoughts in reflector input (default: excluded)")
    p.add_argument("--available-actions", action="store_true",
                   help="Include available actions in reflector input (default: excluded)")
    p.add_argument("--split", type=str, default="train",
                   choices=["train", "eval_in_distribution", "eval_out_of_distribution"],
                   help="ALFWorld data split (default: train)")
    return p.parse_args()


def _resolve_task_types(args):
    """Return the task_types list, applying per-env defaults."""
    if args.task_types is not None:
        return args.task_types
    if args.env == "alfworld":
        return ["1", "2", "3", "4", "5", "6"]
    return [DEFAULT_MINIHACK_ENV]


def write_entry(output_file: str, entry: dict) -> None:
    with open(output_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def run_ict_run(
    global_run_idx: int,
    task_type: str,
    turns: int,
    num_envs: int,
    actor: Actor,
    reflector: Reflector,
    output_file: str,
    seed: int,
    split: str,
    include_thoughts: bool,
    include_available_actions: bool,
    env_type: str,
    seed_start_index: int,
) -> list[dict]:
    """Run one ICT run and write dataset entries. Returns list of written entries."""
    run_id = str(uuid.uuid4())

    if env_type == "alfworld":
        task_label = ALFWORLD_TASK_TYPE_NAMES.get(int(task_type), task_type)
    else:
        task_label = task_type

    print(f"\n{'=' * 60}")
    print(f"Run {global_run_idx + 1}  |  task_type={task_type} ({task_label})  "
          f"|  seed={seed}  |  run_id={run_id[:8]}...")
    print(f"{'=' * 60}")

    if env_type == "alfworld":
        env = ALFWorldMetaEnv(
            num_envs=num_envs,
            actor=actor,
            split=split,
            task_types=[int(task_type)],
            seed=seed,
            shuffle=True,
        )
        current_prompt = ALFWORLD_SYSTEM_PROMPT
    else:
        env = MiniHackMetaEnv(
            num_envs=num_envs,
            actor=actor,
            env_names=[task_type],
            seeds=MINIHACK_TRAIN_SEEDS,
            seed_start_index=seed_start_index,
            rng_seed=seed,
            shuffle=True,
        )
        current_prompt = MINIHACK_SYSTEM_PROMPT

    entries = []

    # Turn 0: run initial batch with base prompt
    print("  Turn 0 (init prompt)...")
    trajectories, info = env.reset(current_prompt)
    _print_batch_summary("  Reset", trajectories, info)

    for turn in range(turns):
        print(f"\n  Turn {turn}/{turns - 1}")

        num_successes = sum(info.values())
        win_rate = num_successes / len(info) if info else 0.0

        reflection = reflector.reflect(
            trajectories,
            current_prompt,
            include_thoughts=include_thoughts,
            include_available_actions=include_available_actions,
        )

        entry = {
            "run_id": run_id,
            "turn": turn,
            "environment": env_type,
            "task_type": task_type,
            "agent_model": actor.model,
            "reflector_model": reflector.model,
            "timestamp": datetime.now().isoformat(),

            "prompt": current_prompt,
            "win_rate": win_rate,
            "env_ids": info,           # {game_id: success_bool}
            "num_episodes": len(trajectories),
            "num_successes": num_successes,

            "trajectories": [t.to_dict() for t in trajectories],

            # Exact prompt sent to the reflector — used as training input for verl
            # (prompt_sent is the verbatim string sent to the LLM API, guaranteeing
            # the parquet prompt matches what the ICT evaluation loop uses)
            "reflector_input": {
                "system": reflector.system_prompt,
                "user": reflection.prompt_sent,
            },

            # Reference only: what the teacher reflector produced
            "reflection": {
                "analysis": reflection.analysis,
                "improved_prompt": reflection.improved_prompt,
            },
        }
        write_entry(output_file, entry)
        entries.append(entry)

        print(f"    win_rate={win_rate:.0%}  ({num_successes}/{len(info)})")

        current_prompt = reflection.improved_prompt

        # Run next batch — skip after the last turn (its reflection is reference-only)
        if turn < turns - 1:
            trajectories, _, _, info = env.step(current_prompt)
            _print_batch_summary(f"  Turn {turn + 1}", trajectories, info)

    env.close()
    return entries


def _print_batch_summary(label: str, trajectories, info: dict) -> None:
    wins = sum(info.values())
    n = len(trajectories)
    avg_steps = sum(len(t) for t in trajectories) / n if n else 0
    print(f"{label}: {wins}/{n} won  |  avg steps: {avg_steps:.1f}")


def _compute_histogram_stats(win_rates: list[float], num_buckets: int = 10) -> dict:
    """Compute win-rate histogram and summary stats for a list of win rates."""
    n = len(win_rates)
    if n == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "histogram": {}}
    mean = sum(win_rates) / n
    variance = sum((w - mean) ** 2 for w in win_rates) / n
    histogram = [0] * num_buckets
    for wr in win_rates:
        bucket = min(int(wr * num_buckets), num_buckets - 1)
        histogram[bucket] += 1
    return {
        "mean": mean,
        "std": math.sqrt(variance),
        "min": min(win_rates),
        "max": max(win_rates),
        "histogram": {
            f"{i / num_buckets:.1f}-{(i + 1) / num_buckets:.1f}": histogram[i]
            for i in range(num_buckets)
        },
    }


def write_stats(output_file: str, all_entries: list[dict], tokenizer) -> None:
    """Write a stats JSON file alongside the dataset."""
    stats_file = output_file + ".stats.json"

    env_id_counts: Counter = Counter()
    win_rates_all = []
    win_rates_by_type: dict[str, list[float]] = defaultdict(list)
    prompt_user_lens = []
    prompt_system_lens = []

    for entry in all_entries:
        env_id_counts.update(entry["env_ids"].keys())
        wr = entry["win_rate"]
        win_rates_all.append(wr)

        # Resolve a human-readable key for the env type
        task_type = entry.get("task_type")
        environment = entry.get("environment", "")
        if environment == "alfworld" and task_type is not None:
            type_key = ALFWORLD_TASK_TYPE_NAMES.get(int(task_type), str(task_type))
        else:
            type_key = str(task_type)
        win_rates_by_type[type_key].append(wr)

        ri = entry.get("reflector_input", {})
        if ri.get("user"):
            prompt_user_lens.append(len(tokenizer.encode(ri["user"])))
        if ri.get("system"):
            prompt_system_lens.append(len(tokenizer.encode(ri["system"])))

    combined_stats = _compute_histogram_stats(win_rates_all)
    per_type_stats = {k: _compute_histogram_stats(v) for k, v in win_rates_by_type.items()}

    stats = {
        "total_entries": len(win_rates_all),
        "win_rate": combined_stats,
        "win_rate_by_env_type": per_type_stats,
        "env_id_counts": dict(env_id_counts.most_common()),
        "reflector_prompt_tokens": {
            "user": {
                "mean": sum(prompt_user_lens) / len(prompt_user_lens) if prompt_user_lens else None,
                "max": max(prompt_user_lens) if prompt_user_lens else None,
            },
            "system": {
                "mean": sum(prompt_system_lens) / len(prompt_system_lens) if prompt_system_lens else None,
                "max": max(prompt_system_lens) if prompt_system_lens else None,
            },
        },
    }

    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)

    mean_wr = combined_stats["mean"] or 0.0
    std_wr = combined_stats["std"] or 0.0
    min_wr = combined_stats["min"] or 0.0
    max_wr = combined_stats["max"] or 0.0
    print(f"\nStats written to: {stats_file}")
    print(f"  win_rate  mean={mean_wr:.2%}  std={std_wr:.2%}  "
          f"min={min_wr:.2%}  max={max_wr:.2%}")
    for type_key, s in per_type_stats.items():
        if s["mean"] is not None:
            print(f"    [{type_key}]  mean={s['mean']:.2%}  std={s['std']:.2%}  "
                  f"min={s['min']:.2%}  max={s['max']:.2%}")
    print(f"  unique env_ids seen: {len(env_id_counts)}")
    rpt = stats["reflector_prompt_tokens"]
    print(f"  reflector user prompt tokens   mean={rpt['user']['mean']:.0f}  max={rpt['user']['max']}")
    print(f"  reflector system prompt tokens mean={rpt['system']['mean']:.0f}  max={rpt['system']['max']}")


def main():
    args = parse_args()
    task_types = _resolve_task_types(args)

    reflector_model = args.reflector_model or args.agent_model
    shared_server = (reflector_model == args.agent_model)

    total_runs = args.runs * len(task_types)
    print(f"Environment    : {args.env}")
    print(f"Agent model    : {args.agent_model}")
    print(f"Reflector model: {reflector_model}{' (shared server)' if shared_server else ''}")
    print(f"Turns/run: {args.turns}  |  Runs/type: {args.runs}  |  Task types: {task_types}")
    print(f"Total runs: {total_runs}  |  Num envs: {args.num_envs}")
    print(f"Start seed: {args.start_seed}", end="")
    if args.env == "alfworld":
        print(f"  |  Split: {args.split}")
    else:
        print()
    print(f"Include thoughts: {args.thoughts}  |  Include available actions: {args.available_actions}")
    print(f"Output: {args.output}")
    print()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Tokenizer for stats (token count)
    from transformers import AutoTokenizer
    print(f"Loading tokenizer: {args.agent_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.agent_model)
    print()

    # Actor — auto-launches vLLM if no base_url provided
    actor = Actor(args.agent_model, base_url=args.base_url)
    print(f"Actor vLLM server: {actor.base_url}\n")

    # Reflector — shares actor's server when same model
    if shared_server:
        reflector = Reflector(reflector_model, base_url=actor.base_url)
    else:
        reflector = Reflector(reflector_model, base_url=args.reflector_base_url)

    all_entries = []
    global_run_idx = 0

    for task_type in task_types:
        for run_in_type in range(args.runs):
            seed = args.start_seed + run_in_type
            seed_start_index = global_run_idx * args.num_envs * args.turns
            entries = run_ict_run(
                global_run_idx=global_run_idx,
                task_type=task_type,
                turns=args.turns,
                num_envs=args.num_envs,
                actor=actor,
                reflector=reflector,
                output_file=args.output,
                seed=seed,
                split=args.split,
                include_thoughts=args.thoughts,
                include_available_actions=args.available_actions,
                env_type=args.env,
                seed_start_index=seed_start_index,
            )
            all_entries.extend(entries)
            print(f"\n  Run {global_run_idx + 1}/{total_runs} done — {len(entries)} entries written")
            global_run_idx += 1

    print(f"\nDone. Total entries written this session: {len(all_entries)}")
    print(f"Dataset: {args.output}")

    with open(args.output) as f:
        total_lines = sum(1 for _ in f)
    print(f"Total entries in file: {total_lines}")

    write_stats(args.output, all_entries, tokenizer)


if __name__ == "__main__":
    main()
