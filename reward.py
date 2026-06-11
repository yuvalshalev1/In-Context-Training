"""
Reward function for ICT GRPO training (verl).

Format check: model output must have ANALYSIS and IMPROVED PROMPT sections
(MetaGym Reflector format). Invalid format => penalty.

Env-based reward:
  The policy model generates improved system prompts.
  We re-run the original env_ids from the dataset using the generated prompt
  via MetaGym's ALFWorldMetaEnv / MiniHackMetaEnv.
  reward = avg_reward(generated_prompt on original env_ids)

Episode failures are fatal — a trajectory with 0 steps indicates a context
overflow or vLLM error and will raise RuntimeError to crash the reward worker
rather than silently returning 0.

Environment variables:
  AGENT_VLLM_URL    vLLM server URL (REQUIRED, e.g. http://localhost:8000/v1)
  AGENT_MODEL       model name served by the vLLM server
  AGENT_MAX_STEPS   max steps per episode (default: 25)
  REFLECTION_INVALID_FORMAT_PENALTY  penalty for bad format (default: -0.2)
"""

import os
import sys
import threading
from typing import List, Optional

# Add MetaGym to path
_METAGYM_PATH = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "MetaGym")
)
if _METAGYM_PATH not in sys.path:
    sys.path.insert(0, _METAGYM_PATH)

from metagym.actor import Actor
from metagym.envs.alfworld import ALFWorldMetaEnv
from metagym.reflector import Reflector

# Serialise all gym.make() calls process-wide to prevent an import-lock deadlock.
# NLE's gym.make() triggers lazy Python imports (minihack submodules, numpy internals)
# that hold the per-module import lock while reading from Lustre.  A second thread
# calling gym.make() concurrently holds the GIL waiting for that lock — neither can
# proceed.  A single mutex here prevents concurrent gym.make() calls; it only covers
# env construction (fast), not game episodes (slow).
_gym_make_lock = threading.Lock()
try:
    import gymnasium as _gymnasium_module
    _orig_gym_make = _gymnasium_module.make
    def _locked_gym_make(*args, **kwargs):
        with _gym_make_lock:
            return _orig_gym_make(*args, **kwargs)
    _gymnasium_module.make = _locked_gym_make
except Exception:
    pass

try:
    from metagym.envs.minihack import MiniHackMetaEnv
except Exception:
    MiniHackMetaEnv = None

# Use a bare Reflector instance solely for its _parse_reflection() method.
# No model or server is needed — we only call the parsing logic.
# _parse_reflection() returns ("", "") for missing sections — never raises.
_reflector = Reflector.__new__(Reflector)


def _parse_reflection(response: str):
    """Extract (analysis, improved_prompt) using MetaGym's Reflector parser.

    Returns ("", "") if either section is absent — never raises.
    """
    return _reflector._parse_reflection(response)


def _get_format_penalty() -> float:
    return float(os.environ.get("REFLECTION_INVALID_FORMAT_PENALTY", "-0.2"))


# ---------------------------------------------------------------------------
# Process-level Actor singleton (shared across threads; stateless per-call)
# ---------------------------------------------------------------------------

_actor: Optional[Actor] = None
_actor_lock = threading.Lock()


def _get_actor() -> Actor:
    global _actor
    if _actor is not None:
        return _actor
    with _actor_lock:
        if _actor is not None:
            return _actor
        vllm_url = os.environ.get("AGENT_VLLM_URL", "").strip()
        if not vllm_url:
            raise RuntimeError(
                "AGENT_VLLM_URL is required. Start vLLM and set the env var, e.g.:\n"
                "  AGENT_VLLM_URL=http://localhost:8000/v1"
            )
        model = os.environ.get("AGENT_MODEL", "").strip()
        if not model:
            raise RuntimeError("AGENT_MODEL is required.")
        max_steps = int(os.environ.get("AGENT_MAX_STEPS", "25"))
        _actor = Actor(
            model=model,
            max_steps=max_steps,
            base_url=vllm_url,
            history_steps=None,  # full context — vLLM server has sufficient max_model_len
        )
        return _actor


# ---------------------------------------------------------------------------
# Thread-local MetaGymEnv pool (one env per (num_envs, env_type) per thread)
# ---------------------------------------------------------------------------

_thread_local = threading.local()


def _get_meta_env(num_envs: int, env_type: str):
    """Return a cached MetaGymEnv for this thread, creating it on first use."""
    envs_dict = _thread_local.__dict__.setdefault("envs", {})
    key = (num_envs, env_type)
    if key not in envs_dict:
        actor = _get_actor()
        if env_type == "minihack":
            if MiniHackMetaEnv is None:
                raise RuntimeError("MiniHack is not installed.")
            env = MiniHackMetaEnv(num_envs=num_envs, actor=actor, progress_bar=False)
        else:
            env = ALFWorldMetaEnv(num_envs=num_envs, actor=actor, progress_bar=False)
        env.reset(skip_batch=True)  # initialise inner env pool, no episode run
        envs_dict[key] = env
    return envs_dict[key]


# ---------------------------------------------------------------------------
# Per-step logging
# ---------------------------------------------------------------------------

def _log_step(log_dir, global_steps, is_validate, original_prompt, reflector_output,
              trajectories, original_env_results):
    """Write per-step logs: summary.txt, stats.json, reflector_output.txt, and trajectory files.

    Controlled by ICT_LOG_DIR env var. Empty string disables logging entirely.
    Errors are silently suppressed — logging must never break training.
    """
    if not log_dir:
        return
    try:
        import json
        import time
        step_name = f"val_step_{global_steps}" if is_validate else f"step_{global_steps}"
        ts = time.strftime("%H%M%S")
        first_game = os.path.basename(os.path.dirname(os.path.dirname(trajectories[0].game_id))) if trajectories else "unknown"
        entry_dir = os.path.join(log_dir, step_name, f"{ts}_{first_game[:30]}")
        traj_dir = os.path.join(entry_dir, "trajectories")
        os.makedirs(traj_dir, exist_ok=True)

        with open(os.path.join(entry_dir, "reflector_output.txt"), "w") as f:
            f.write(reflector_output)

        # Build per-env stats
        gen_n = sum(1 for t in trajectories if t.success)
        gen_total = len(trajectories)
        orig_results = original_env_results or {}

        lines = ["=== ORIGINAL PROMPT ===", original_prompt or "(none)", ""]
        lines += ["=== RESULTS ===",
                  f"{'ENV':<55} {'ORIG':<8} {'NEW':<8} REWARD", "-" * 80]
        for traj in trajectories:
            # game_id: .../task_name/trial_TXXXXXXX/game.tw-pddl — task name is 2 levels up
            short = os.path.basename(os.path.dirname(os.path.dirname(traj.game_id)))
            orig_success = orig_results.get(traj.game_id)
            orig_str = "SUCCESS" if orig_success else ("FAILED" if orig_success is False else "?")
            new_str = "SUCCESS" if traj.success else "FAILED"
            lines.append(f"{short:<55} {orig_str:<8} {new_str:<8} {traj.total_reward:.3f}")

        # Count original success only over the envs actually evaluated (not the full dataset entry)
        orig_n = sum(1 for t in trajectories if orig_results.get(t.game_id)) if orig_results else None
        orig_total = len(trajectories) if orig_results else None
        lines += ["-" * 80]
        if orig_n is not None:
            lines.append(f"Original win rate : {orig_n}/{orig_total} = {orig_n/max(orig_total,1):.1%}")
        lines.append(f"Generated win rate: {gen_n}/{gen_total} = {gen_n/max(gen_total,1):.1%}")

        with open(os.path.join(entry_dir, "summary.txt"), "w") as f:
            f.write("\n".join(lines))

        # stats.json — machine-readable for analysis
        stats = {
            "global_steps": global_steps,
            "validate": is_validate,
            "original_win_rate": orig_n / orig_total if orig_n is not None else None,
            "generated_win_rate": gen_n / gen_total if gen_total else 0.0,
            "envs": [
                {
                    "game_id": t.game_id,
                    "original_success": orig_results.get(t.game_id),
                    "generated_success": t.success,
                    "generated_reward": t.total_reward,
                    "steps": len(t.steps),
                }
                for t in trajectories
            ],
        }
        stats_path = os.path.join(entry_dir, "stats.json")
        tmp_path = stats_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(stats, f, indent=2)
        os.replace(tmp_path, stats_path)

        for i, traj in enumerate(trajectories):
            short = os.path.basename(os.path.dirname(os.path.dirname(traj.game_id)))
            traj.save_to_file(os.path.join(traj_dir, f"{i}_{short[:40]}.txt"))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Public reward entry point
# ---------------------------------------------------------------------------

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth,
    extra_info=None,
    **kwargs,
) -> float:
    """Reward = avg success rate of generated prompt on the original env_ids.

    Invalid format (missing ANALYSIS or IMPROVED PROMPT) adds a penalty.
    Penalty magnitude is controlled by REFLECTION_INVALID_FORMAT_PENALTY
    (default: -0.2).

    A trajectory with 0 steps is treated as a fatal error (raises RuntimeError)
    to prevent silent context overflows from polluting training rewards.
    """
    assert data_source == "ict", f"Expected data_source='ict', got {data_source!r}"

    extra_info = extra_info or {}

    # --- Format validation ---
    # _parse_reflection returns ("", "") for missing sections — never raises.
    format_penalty = 0.0
    generated_prompt = ""

    if not solution_str or not solution_str.strip():
        format_penalty = _get_format_penalty()
    else:
        _, generated_prompt = _parse_reflection(solution_str)
        if not generated_prompt:
            format_penalty = _get_format_penalty()

    env_ids: List[str] = extra_info.get("env_ids") or []
    env_type: str = (extra_info.get("environment") or "alfworld").lower()

    # If we can't evaluate (no env_ids or no generated prompt), return penalty only
    if not env_ids or not generated_prompt.strip():
        return format_penalty

    # --- Environment evaluation ---
    env = _get_meta_env(len(env_ids), env_type)
    trajectories, reward, _done, info = env.step(
        generated_prompt, game_ids=env_ids
    )

    # Fail loudly on silent failures (0-step trajectories = context overflow / vLLM error)
    for traj in trajectories:
        if len(traj.steps) == 0:
            raise RuntimeError(
                f"[ICT reward] Zero-step trajectory for env_id={traj.game_id!r}. "
                "This indicates a context overflow or vLLM error. "
                "Check AGENT_MAX_STEPS and the vLLM server's max_model_len."
            )

    _log_step(
        log_dir=os.environ.get("ICT_LOG_DIR", ""),
        global_steps=extra_info.get("global_steps", "unknown"),
        is_validate=extra_info.get("validate", False),
        original_prompt=extra_info.get("system_prompt", ""),
        reflector_output=solution_str,
        trajectories=trajectories,
        original_env_results=extra_info.get("original_env_results"),
    )

    return reward + format_penalty
