# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Train a PPO agent on PandaPickCube using JAX/Brax."""

import datetime
import functools
import json
import os
import time
import warnings

from absl import app
from absl import flags
from absl import logging
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from etils import epath
import jax
import jax.numpy as jp
from ml_collections import config_dict
import tensorboardX

from panda_pick import registry
from panda_pick import wrapper
from panda_pick.config import manipulation_params

try:
    import wandb
except ImportError:
    wandb = None

xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["MUJOCO_GL"] = "egl"

logging.set_verbosity(logging.WARNING)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="jax")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="jax")
warnings.filterwarnings("ignore", category=UserWarning, module="absl")

# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------
_ENV_NAME = flags.DEFINE_string(
    "env_name",
    "PandaPickCube",
    "Environment name. One of: PandaPickCube, PandaPickCubeOrientation.",
)
_SUFFIX = flags.DEFINE_string(
    "suffix", None, "Optional suffix for the experiment name."
)
_SEED = flags.DEFINE_integer("seed", 1, "Random seed.")
_USE_WANDB = flags.DEFINE_boolean("use_wandb", False, "Log to Weights & Biases.")
_USE_TB = flags.DEFINE_boolean("use_tb", False, "Log to TensorBoard.")
_LOAD_CHECKPOINT_PATH = flags.DEFINE_string(
    "load_checkpoint_path", None, "Path to restore a checkpoint from."
)

# PPO hyper-parameters (all have sensible defaults from manipulation_params).
_NUM_TIMESTEPS = flags.DEFINE_integer(
    "num_timesteps", None, "Override total timesteps."
)
_NUM_EVALS = flags.DEFINE_integer("num_evals", None, "Override number of evals.")
_NUM_ENVS = flags.DEFINE_integer("num_envs", None, "Override number of parallel envs.")
_NUM_EVAL_ENVS = flags.DEFINE_integer("num_eval_envs", 128, "Number of eval envs.")
_UNROLL_LENGTH = flags.DEFINE_integer("unroll_length", None, "Override unroll length.")
_NUM_MINIBATCHES = flags.DEFINE_integer(
    "num_minibatches", None, "Override minibatches."
)
_NUM_UPDATES_PER_BATCH = flags.DEFINE_integer(
    "num_updates_per_batch", None, "Override updates per batch."
)
_BATCH_SIZE = flags.DEFINE_integer("batch_size", None, "Override batch size.")
_LEARNING_RATE = flags.DEFINE_float("learning_rate", None, "Override learning rate.")
_ENTROPY_COST = flags.DEFINE_float("entropy_cost", None, "Override entropy cost.")
_DISCOUNTING = flags.DEFINE_float("discounting", None, "Override discount factor.")
_REWARD_SCALING = flags.DEFINE_float("reward_scaling", None, "Override reward scaling.")
_MAX_GRAD_NORM = flags.DEFINE_float("max_grad_norm", None, "Override max grad norm.")

# Evaluation / logging
_RUN_EVALS = flags.DEFINE_boolean(
    "run_evals", True, "Run eval rollouts between updates."
)
_LOG_TRAINING_METRICS = flags.DEFINE_boolean(
    "log_training_metrics",
    False,
    "Log per-step training metrics (can slow down training).",
)
_TRAINING_METRICS_STEPS = flags.DEFINE_integer(
    "training_metrics_steps",
    1_000_000,
    "Interval (in env steps) between training metric logs.",
)

# rscope interactive visualiser
_RSCOPE_ENVS = flags.DEFINE_integer(
    "rscope_envs",
    None,
    "Number of envs to record for the rscope viewer. Disabled if not set.",
)
_DETERMINISTIC_RSCOPE = flags.DEFINE_boolean(
    "deterministic_rscope", True, "Use deterministic policy for rscope rollouts."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _apply_flag_overrides(ppo_params: config_dict.ConfigDict) -> None:
    """Overwrite ppo_params fields with any flags that were explicitly set."""
    overrides = {
        "num_timesteps": _NUM_TIMESTEPS,
        "num_evals": _NUM_EVALS,
        "num_envs": _NUM_ENVS,
        "unroll_length": _UNROLL_LENGTH,
        "num_minibatches": _NUM_MINIBATCHES,
        "num_updates_per_batch": _NUM_UPDATES_PER_BATCH,
        "batch_size": _BATCH_SIZE,
        "learning_rate": _LEARNING_RATE,
        "entropy_cost": _ENTROPY_COST,
        "discounting": _DISCOUNTING,
        "reward_scaling": _REWARD_SCALING,
        "max_grad_norm": _MAX_GRAD_NORM,
        "run_evals": _RUN_EVALS,
        "log_training_metrics": _LOG_TRAINING_METRICS,
        "training_metrics_steps": _TRAINING_METRICS_STEPS,
    }
    for key, flag in overrides.items():
        if flag.present:
            ppo_params[key] = flag.value


def _resolve_checkpoint(path_str: str) -> epath.Path:
    """Return the latest checkpoint directory or the given path directly."""
    p = epath.Path(path_str).resolve()
    if p.is_dir():
        subdirs = sorted(
            [d for d in p.glob("*") if d.is_dir()], key=lambda d: int(d.name)
        )
        return subdirs[-1]
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv):
    del argv

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    env_cfg = registry.get_default_config(_ENV_NAME.value)
    ppo_params = manipulation_params.brax_ppo_config(_ENV_NAME.value)
    _apply_flag_overrides(ppo_params)

    print(f"Environment config:\n{env_cfg}")
    print(f"PPO params:\n{ppo_params}")

    # ------------------------------------------------------------------
    # Logging setup
    # ------------------------------------------------------------------
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_name = f"{_ENV_NAME.value}-{timestamp}"
    if _SUFFIX.value:
        exp_name += f"-{_SUFFIX.value}"
    print(f"Experiment: {exp_name}")

    logdir = epath.Path("logs").resolve() / exp_name
    logdir.mkdir(parents=True, exist_ok=True)
    print(f"Log dir: {logdir}")

    if _USE_WANDB.value:
        if wandb is None:
            raise ImportError("Install wandb: pip install wandb")
        wandb.init(project="mjxrl", name=exp_name)
        wandb.config.update(env_cfg.to_dict())
        wandb.config.update({"env_name": _ENV_NAME.value})

    tb_writer = None
    if _USE_TB.value:
        tb_writer = tensorboardX.SummaryWriter(logdir)

    # ------------------------------------------------------------------
    # Checkpoint paths
    # ------------------------------------------------------------------
    restore_checkpoint_path = None
    if _LOAD_CHECKPOINT_PATH.value:
        restore_checkpoint_path = _resolve_checkpoint(_LOAD_CHECKPOINT_PATH.value)
        print(f"Restoring from: {restore_checkpoint_path}")

    ckpt_path = logdir / "checkpoints"
    ckpt_path.mkdir(parents=True, exist_ok=True)
    with open(ckpt_path / "config.json", "w", encoding="utf-8") as fp:
        json.dump(env_cfg.to_dict(), fp, indent=4)

    # ------------------------------------------------------------------
    # Build train_fn
    # ------------------------------------------------------------------
    training_params = {k: v for k, v in ppo_params.items() if k != "network_factory"}
    num_eval_envs = training_params.pop("num_eval_envs", _NUM_EVAL_ENVS.value)

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks, **ppo_params.network_factory
    )

    train_fn = functools.partial(
        ppo.train,
        **training_params,
        network_factory=network_factory,
        seed=_SEED.value,
        restore_checkpoint_path=restore_checkpoint_path,
        save_checkpoint_path=ckpt_path,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        num_eval_envs=num_eval_envs,
    )

    # ------------------------------------------------------------------
    # Progress callback
    # ------------------------------------------------------------------
    times = [time.monotonic()]

    def progress(num_steps, metrics):
        times.append(time.monotonic())
        if _USE_WANDB.value:
            wandb.log(metrics, step=num_steps)
        if tb_writer is not None:
            for key, value in metrics.items():
                tb_writer.add_scalar(key, value, num_steps)
            tb_writer.flush()
        if _RUN_EVALS.value and "eval/episode_reward" in metrics:
            print(
                f"  step {num_steps}: eval reward = {metrics['eval/episode_reward']:.3f}"
            )
        if _LOG_TRAINING_METRICS.value and "episode/sum_reward" in metrics:
            print(
                f"  step {num_steps}: train reward = {metrics['episode/sum_reward']:.3f}"
            )

    # ------------------------------------------------------------------
    # rscope visualiser (optional)
    # ------------------------------------------------------------------
    policy_params_fn = lambda *args: None

    if _RSCOPE_ENVS.value:
        from rscope import (
            brax as rscope_utils,
        )  # pylint: disable=import-outside-toplevel

        rscope_env = registry.load(_ENV_NAME.value, config=env_cfg)
        rscope_env = wrapper.wrap_for_brax_training(
            rscope_env,
            episode_length=ppo_params.episode_length,
            action_repeat=ppo_params.action_repeat,
        )

        def _rscope_callback(full_states, obs, rew, done):
            done_mask = jp.cumsum(done, axis=0)
            episode_rewards = jp.sum(rew * (done_mask == 0), axis=0)
            print(
                f"  rscope reward: {episode_rewards.mean():.3f}"
                f" ± {episode_rewards.std():.3f}"
            )

        rscope_handle = rscope_utils.BraxRolloutSaver(
            rscope_env,
            ppo_params,
            False,  # vision=False
            _RSCOPE_ENVS.value,
            _DETERMINISTIC_RSCOPE.value,
            jax.random.PRNGKey(_SEED.value),
            _rscope_callback,
        )

        def policy_params_fn(
            current_step, make_policy, params
        ):  # pylint: disable=function-redefined
            rscope_handle.set_make_policy(make_policy)
            rscope_handle.dump_rollout(params)

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    env = registry.load(_ENV_NAME.value, config=env_cfg)
    eval_env = registry.load(_ENV_NAME.value, config=env_cfg)

    make_inference_fn, params, _ = train_fn(
        environment=env,
        progress_fn=progress,
        policy_params_fn=policy_params_fn,
        eval_env=eval_env,
    )

    print("Training complete.")
    if len(times) > 1:
        print(f"  JIT compile : {times[1] - times[0]:.1f}s")
        print(f"  Training    : {times[-1] - times[1]:.1f}s")


def run():
    app.run(main)


if __name__ == "__main__":
    run()
