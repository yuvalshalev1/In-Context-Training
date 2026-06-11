"""In-Context Training (ICT) loop for ALFWorld.

Uses a shared Qwen2.5-7B vLLM server for both the actor and reflector.
Each turn:
  1. Run a training batch of 3 episodes with the current prompt.
  2. Reflect on the batch to get an improved prompt.
  3. Evaluate the improved prompt on a fixed validation set.
  4. Print a summary and repeat.

Usage:
    python scripts/ict_alfworld.py
    python scripts/ict_alfworld.py --turns 4 --num-runs 10 --log-dir logs/my_run
"""

import argparse
import concurrent.futures
import json
import os
import threading
import time
import types

from metagym import Actor, Reflector
from metagym.env import _EpisodeState
from metagym.envs.alfworld import ALFWorldMetaEnv
from metagym.envs.alfworld.prompts import SYSTEM_PROMPT
from metagym.trajectory import Trajectory


ACTOR_MODEL = "Qwen/Qwen2.5-7B-Instruct"
REFLECTOR_MODEL = ACTOR_MODEL   # override with --reflector-model

# GPU memory split when actor and reflector share one GPU
ACTOR_GPU_MEM   = 0.65
REFLECTOR_GPU_MEM = 0.3
TASK_TYPE = 5       # pick_cool_then_place_in_recep
TRAIN_BATCH = 3
VAL_ENVS = 32
TURNS = 4
NUM_RUNS = 1


def _detect_gpu_count() -> int:
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def parse_args():
    p = argparse.ArgumentParser(description="ICT loop for ALFWorld")
    p.add_argument("--turns", type=int, default=TURNS,
                   help="Number of reflect-then-validate turns per run")
    p.add_argument("--num-runs", type=int, default=NUM_RUNS,
                   help="Number of independent ICT runs (vLLM server stays up between runs)")
    p.add_argument("--log-dir", default=None,
                   help="Directory to write stats/plots. "
                        "Default: logs/ict_alfworld_TIMESTAMP")
    p.add_argument("--base-url", default=None,
                   help="Base URL of an already-running vLLM server for the actor. "
                        "If omitted, one is launched automatically.")
    p.add_argument("--reflector-base-url", default=None,
                   help="Base URL of an already-running vLLM server for the reflector. "
                        "If omitted, falls back to --base-url (shared server) or launches one.")
    p.add_argument("--reflector-model", default=None,
                   help="Model for the reflector. Defaults to ACTOR_MODEL (shared server). "
                        "Pass a different model/path to launch a separate vLLM server.")
    p.add_argument("--models-dir", default="",
                   help="Local directory containing model folders. "
                        "If omitted or empty, models are loaded from HuggingFace Hub.")
    p.add_argument("--tensor-parallel-size", type=int, default=0,
                   help="Tensor parallel size for the Actor vLLM server. "
                        "0 = auto-detect GPU count. Reflector always uses 1 GPU.")
    p.add_argument("--task-type", type=int, default=TASK_TYPE,
                   help="ALFWorld task type (1-6). Default: 5 (pick_cool_then_place_in_recep)")
    p.add_argument("-k", "--train-batch", type=int, default=TRAIN_BATCH,
                   help="Number of training episodes per turn (default: 3)")
    p.add_argument("--seed", type=int, default=1234,
                   help="Base RNG seed. Incremented by 1 for each run.")
    return p.parse_args()


def main():
    args = parse_args()

    log_dir = args.log_dir
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    def _resolve(hf_id: str) -> str:
        if args.models_dir:
            return os.path.join(args.models_dir, hf_id.split("/")[-1])
        return hf_id

    actor_model = _resolve(ACTOR_MODEL)
    reflector_model = args.reflector_model or actor_model
    shared_server = (reflector_model == actor_model) and not args.reflector_base_url
    tp = args.tensor_parallel_size or _detect_gpu_count()

    # When two separate servers are needed, split GPUs: actor gets tp-1, reflector gets 1.
    # (Mirrors improve/train.py:1650 pattern.)
    if shared_server:
        actor_tp = tp
        actor_cvd = None
        reflector_cvd = None
    else:
        actor_tp = max(1, tp - 1)
        actor_cvd = ",".join(str(i) for i in range(actor_tp))
        reflector_cvd = str(tp - 1)

    print(f"Actor model    : {actor_model}  (tensor_parallel_size={actor_tp}"
          + (f", CUDA_VISIBLE_DEVICES={actor_cvd}" if actor_cvd else "") + ")")
    print(f"Reflector model: {reflector_model}"
          + (" (shared server)" if shared_server
             else f"  (base_url={args.reflector_base_url})" if args.reflector_base_url
             else f"  (1 GPU, CUDA_VISIBLE_DEVICES={reflector_cvd})"))
    print(f"Task type  : {args.task_type}")
    print(f"Runs: {args.num_runs}  |  Turns/run: {args.turns}  |  "
          f"Train batch: {args.train_batch}  |  Val envs: {VAL_ENVS}")
    print(f"Log dir: {log_dir or '(disabled)'}")
    print()

    if log_dir:
        meta = {
            "actor_model": actor_model,
            "reflector_model": reflector_model,
            "shared_server": shared_server,
            "tensor_parallel_size": actor_tp,
            "task_type": args.task_type,
            "num_runs": args.num_runs,
            "turns": args.turns,
            "train_batch": args.train_batch,
            "val_envs": VAL_ENVS,
            "seed": args.seed,
            "models_dir": args.models_dir or "",
            "log_dir": log_dir,
        }
        with open(os.path.join(log_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

    # ------------------------------------------------------------------ #
    # Actor — auto-launches vLLM if no base_url provided                  #
    # ------------------------------------------------------------------ #
    actor_gpu_mem = ACTOR_GPU_MEM if (not shared_server and tp == 1) else 0.9
    actor = Actor(
        actor_model,
        max_steps=25,
        base_url=args.base_url,
        gpu_memory_utilization=actor_gpu_mem,
        tensor_parallel_size=actor_tp,
        **({"cuda_visible_devices": actor_cvd} if actor_cvd else {}),
    )
    print(f"Actor vLLM server: {actor.base_url}\n")

    # ------------------------------------------------------------------ #
    # Reflector — shares the actor server when same model, else own server #
    # Reflector always uses a single GPU (no tensor_parallel_size).        #
    # ------------------------------------------------------------------ #
    if shared_server:
        reflector = Reflector(reflector_model, base_url=actor.base_url)
    elif args.reflector_base_url:
        reflector = Reflector(reflector_model, base_url=args.reflector_base_url)
    else:
        reflector = Reflector(
            reflector_model,
            gpu_memory_utilization=0.9 if tp > 1 else REFLECTOR_GPU_MEM,
            cuda_visible_devices=reflector_cvd,
        )

    # ------------------------------------------------------------------ #
    # Val env — built once, reused across all runs (shuffle=False)        #
    # Train env — rebuilt each run with seed=base_seed+run                #
    # ------------------------------------------------------------------ #
    val_env = ALFWorldMetaEnv(
        num_envs=VAL_ENVS,
        actor=actor,
        split="eval_in_distribution",
        task_types=[args.task_type],
        seed=args.seed,   # fixed — same episodes every run
        shuffle=False,
    )

    # ------------------------------------------------------------------ #
    # Multi-run loop                                                       #
    # ------------------------------------------------------------------ #
    all_run_max_winrates = []
    start_run = 0

    if log_dir and os.path.isdir(log_dir):
        for _r in range(args.num_runs):
            stats_file = os.path.join(log_dir, f"run_{_r:02d}", "run_stats.json")
            if not os.path.isfile(stats_file):
                break
            with open(stats_file) as f:
                rs = json.load(f)
            turns = rs.get("turns", [])
            if turns:
                best = max(turns, key=lambda x: x["val_winrate"])
                all_run_max_winrates.append({
                    "run": _r,
                    "max_winrate": best["val_winrate"],
                    "best_turn": best["turn"],
                })
            start_run = _r + 1
        if start_run > 0:
            print(f"Resuming: {start_run} runs already complete, starting from run {start_run + 1}.")

    for run in range(start_run, args.num_runs):
        run_dir = os.path.join(log_dir, f"run_{run:02d}") if log_dir else None
        if run_dir:
            os.makedirs(run_dir, exist_ok=True)

        run_seed = args.seed + run   # increments per run; val env seed is fixed
        train_env = ALFWorldMetaEnv(
            num_envs=args.train_batch,
            actor=actor,
            split="train",
            task_types=[args.task_type],
            seed=run_seed,
            shuffle=True,
            progress_bar=False,
        )

        print(f"\n{'#' * 70}")
        print(f"RUN {run + 1}/{args.num_runs}")
        print(f"{'#' * 70}\n")

        current_prompt = SYSTEM_PROMPT

        # ---- Warm-up: baseline val + first train batch (excluded from stats) ---- #
        print("=== Warm-up (initial prompt) ===")
        print(f"\n[Initial prompt]\n{current_prompt}\n")

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            val_reset_future   = pool.submit(_timed, val_env.reset)
            train_reset_future = pool.submit(_timed, train_env.reset)

            (val_trajectories, val_info), val_elapsed = val_reset_future.result()
            _print_val_summary("Val  (baseline)", val_trajectories, val_info, val_env.num_envs,
                               elapsed=val_elapsed)
            if run_dir:
                _save_step(
                    os.path.join(run_dir, "turn_0_baseline", "val"),
                    trajectories=val_trajectories, turn=0, is_val=True,
                )

            (train_trajectories, _), train_elapsed = train_reset_future.result()
            _print_batch_summary("Train (warm-up)", train_trajectories, elapsed=train_elapsed)
            if run_dir:
                _save_step(
                    os.path.join(run_dir, "turn_0_baseline", "train"),
                    trajectories=train_trajectories, turn=0, is_val=False,
                )

        val_winrates = []

        for turn in range(1, args.turns + 1):
            turn_dir = os.path.join(run_dir, f"turn_{turn}") if run_dir else None
            if turn_dir:
                os.makedirs(turn_dir, exist_ok=True)

            print(f"\n{'=' * 60}")
            print(f"Turn {turn}/{args.turns}")
            print('=' * 60)

            # ---- Reflect --------------------------------------------- #
            # Start val game reloads in background before reflection:
            # loading is prompt-independent, so the 32 serial reloads
            # (each holding _textworld_lock for 2-3 s) can overlap with
            # the LLM-based reflector call instead of blocking train later.
            val_prewarm = _start_val_prewarm(val_env)

            if turn_dir:
                _save_reflector_input(turn_dir, reflector, train_trajectories, current_prompt)
            reflection = reflector.reflect(train_trajectories, current_prompt)
            current_prompt = reflection.improved_prompt
            print(f"\n[Reflection analysis]\n{reflection.analysis}\n")
            print(f"[Improved prompt — {len(current_prompt)} chars]\n{current_prompt}\n")
            if turn_dir:
                _save_reflector_output(turn_dir, reflection)

            # ---- Train + Validate (parallel) ----------------------------- #
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                # Train starts immediately; val waits for pre-warm to finish
                # so it hits no game-reload lock contention.
                train_future = pool.submit(_timed, train_env.step, current_prompt)
                val_prewarm.join()
                val_future   = pool.submit(_timed, val_env.step,   current_prompt)

                (train_trajectories, _, _, _), train_elapsed = train_future.result()
                _print_batch_summary("Train", train_trajectories, elapsed=train_elapsed)
                if turn_dir:
                    _save_step(
                        os.path.join(turn_dir, "train"),
                        trajectories=train_trajectories, turn=turn, is_val=False,
                    )

                (val_trajectories, _, _, val_info), val_elapsed = val_future.result()

            wins = sum(val_info.values())
            val_winrate = wins / val_env.num_envs
            val_winrates.append({"turn": turn, "val_winrate": val_winrate})
            _print_val_summary("Val", val_trajectories, val_info, val_env.num_envs,
                               elapsed=val_elapsed)
            if turn_dir:
                _save_step(
                    os.path.join(turn_dir, "val"),
                    trajectories=val_trajectories, turn=turn, is_val=True,
                    val_winrate=val_winrate,
                )

            # Update curve + stats after every turn so they're readable mid-run
            if run_dir and len(val_winrates) >= 2:
                _plot_val_curve(run_dir, val_winrates)
            if run_dir:
                with open(os.path.join(run_dir, "run_stats.json"), "w") as f:
                    json.dump({"run": run, "turns": val_winrates}, f, indent=2)

        # ---- Per-run summary ----------------------------------------- #
        if run_dir and len(val_winrates) >= 2:
            _plot_val_curve(run_dir, val_winrates)

        if val_winrates:
            best = max(val_winrates, key=lambda x: x["val_winrate"])
            all_run_max_winrates.append({
                "run": run,
                "max_winrate": best["val_winrate"],
                "best_turn": best["turn"],
            })
            print(f"\nRun {run + 1} best: turn {best['turn']}, "
                  f"val winrate {best['val_winrate']:.1%}")

        train_env.close()

    val_env.close()

    # ------------------------------------------------------------------ #
    # Global stats + boxplot                                               #
    # ------------------------------------------------------------------ #
    if all_run_max_winrates and log_dir:
        global_dir = os.path.join(log_dir, "global")
        os.makedirs(global_dir, exist_ok=True)
        with open(os.path.join(global_dir, "global_stats.json"), "w") as f:
            json.dump(all_run_max_winrates, f, indent=2)
        _plot_boxplot(global_dir, all_run_max_winrates)
        print(f"\nGlobal stats saved to {global_dir}/")

    print("\nDone.")


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _timed(fn, *args, **kwargs):
    """Call fn(*args, **kwargs) and return (result, elapsed_seconds)."""
    t0 = time.monotonic()
    result = fn(*args, **kwargs)
    return result, time.monotonic() - t0


def _start_val_prewarm(val_env) -> threading.Thread:
    """Load val game environments in a background thread (prompt-independent).

    Game loading holds _textworld_lock for 2-3 s per env.  Starting this
    before the reflector call lets the 32 serial reloads finish during
    reflection, so train's LLM loop never waits on the lock.

    Patches val_env._init_episode on the instance so that _run_batch reuses
    the pre-loaded state instead of reloading each game.
    """
    game_ids = val_env._fixed_game_ids()
    cache: dict = {}

    _original_init = type(val_env)._init_episode  # unbound

    def _patched_init(self, env, system_prompt, game_id):
        key = id(env)
        if key in cache:
            eid, task, obs, avail = cache.pop(key)
            return _EpisodeState(
                env=env,
                game_id=eid,
                task=task,
                observation=obs,
                available_actions=avail,
                messages=[{"role": "system", "content": system_prompt}],
                trajectory=Trajectory(
                    game_id=eid,
                    task=task,
                    initial_observation=obs,
                    system_prompt=system_prompt,
                ),
            )
        return _original_init(self, env, system_prompt, game_id)

    val_env._init_episode = types.MethodType(_patched_init, val_env)

    def _load():
        for env, gid in zip(val_env._envs, game_ids):
            val_env._reset_env_to_game(env, gid)
            obs, avail = env.reset()
            task = getattr(env, "task", "")
            eid = getattr(env, "game_id", "") or gid or ""
            cache[id(env)] = (eid, task, obs, avail)

    t = threading.Thread(target=_load, daemon=True)
    t.start()
    return t


# ------------------------------------------------------------------ #
# Logging helpers                                                      #
# ------------------------------------------------------------------ #

def _save_step(step_dir: str, trajectories, turn: int, is_val: bool,
               val_winrate: float = None):
    os.makedirs(step_dir, exist_ok=True)
    wins = sum(t.success for t in trajectories)
    total = len(trajectories)
    stats = {
        "turn": turn,
        "is_val": is_val,
        "win_rate": wins / total if total else 0.0,
        **({"val_winrate": val_winrate} if is_val else {}),
        "envs": [
            {
                "game_id": t.game_id,
                "success": t.success,
                "reward": t.total_reward,
                "steps": len(t.steps),
            }
            for t in trajectories
        ],
    }
    with open(os.path.join(step_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    traj_dir = os.path.join(step_dir, "trajectories")
    os.makedirs(traj_dir, exist_ok=True)
    for i, traj in enumerate(trajectories):
        short = _short_game_name(traj.game_id)
        traj.save_to_file(os.path.join(traj_dir, f"{i}_{short}.txt"))


def _short_game_name(game_id: str) -> str:
    try:
        return os.path.basename(os.path.dirname(os.path.dirname(game_id)))[:40]
    except Exception:
        return "unknown"


def _save_reflector_input(turn_dir: str, reflector, trajectories, current_prompt: str):
    try:
        trajectories_text = reflector._format_trajectories(trajectories)
        user_prompt = reflector.user_prompt_template.format(
            previous_prompt=current_prompt,
            trajectories_text=trajectories_text,
        )
        content = (
            f"=== SYSTEM ===\n{reflector.system_prompt}"
            f"\n\n=== USER ===\n{user_prompt}"
        )
        with open(os.path.join(turn_dir, "reflector_input.txt"), "w") as f:
            f.write(content)
    except Exception:
        pass


def _save_reflector_output(turn_dir: str, reflection):
    try:
        content = (
            f"=== ANALYSIS ===\n{reflection.analysis}"
            f"\n\n=== IMPROVED PROMPT ===\n{reflection.improved_prompt}"
        )
        with open(os.path.join(turn_dir, "reflector_output.txt"), "w") as f:
            f.write(content)
    except Exception:
        pass


def _plot_val_curve(run_dir: str, val_winrates: list):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        turns = [e["turn"] for e in val_winrates]
        rates = [e["val_winrate"] for e in val_winrates]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(turns, rates, "o-", linewidth=2, markersize=6)
        ax.set_xlabel("Turn")
        ax.set_ylabel("Validation Win Rate")
        ax.set_ylim(-0.02, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_title("Validation Win Rate over Turns")
        ax.set_xticks(turns)
        fig.tight_layout()
        plt.savefig(os.path.join(run_dir, "val_curve.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass


def _plot_boxplot(global_dir: str, all_run_max_winrates: list):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        max_winrates = [e["max_winrate"] for e in all_run_max_winrates]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.boxplot(max_winrates, vert=True, patch_artist=True,
                   boxprops=dict(facecolor="lightblue"))
        ax.set_ylabel("Max Validation Win Rate")
        ax.set_ylim(-0.02, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_title(f"Max Val Win Rate per Run ({len(max_winrates)} runs)")
        ax.set_xticks([])
        fig.tight_layout()
        plt.savefig(os.path.join(global_dir, "boxplot_max_winrate.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass


def _print_batch_summary(label: str, trajectories, elapsed: float = None):
    wins = sum(t.success for t in trajectories)
    avg_steps = sum(len(t) for t in trajectories) / len(trajectories)
    time_str = f"  |  time: {elapsed:.0f}s" if elapsed is not None else ""
    print(f"  {label}: {wins}/{len(trajectories)} won  |  avg steps: {avg_steps:.1f}{time_str}")


def _print_val_summary(label: str, trajectories, info, num_envs, elapsed: float = None):
    wins = sum(info.values())
    avg_steps = sum(len(t) for t in trajectories) / len(trajectories)
    time_str = f"  |  time: {elapsed:.0f}s" if elapsed is not None else ""
    print(f"  {label}: {wins}/{num_envs} won  ({wins/num_envs:.0%})  |  avg steps: {avg_steps:.1f}{time_str}")


if __name__ == "__main__":
    main()
