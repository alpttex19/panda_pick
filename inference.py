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
"""Run deterministic inference from a saved checkpoint.

Two modes:
  --realtime   Open a live MuJoCo viewer window (requires a display).
  default      Save a video file (headless-friendly).

Usage:
    # Live viewer
    python3 inference.py --checkpoint_path logs/<exp>/checkpoints --realtime

    # Save video
    python3 inference.py --checkpoint_path logs/<exp>/checkpoints --output out.mp4
"""

import functools
import os
import time

import numpy as np
from absl import app
from absl import flags
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from etils import epath
import jax
import mediapy as media
import mujoco
import mujoco.viewer

from panda_pick import registry
from panda_pick import wrapper
from panda_pick.config import manipulation_params

# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------
_ENV_NAME = flags.DEFINE_string(
    "env_name",
    "PandaPickSphere",
    "Environment name. Must match what was used during training.",
)
_CHECKPOINT_PATH = flags.DEFINE_string(
    "checkpoint_path",
    None,
    "Path to checkpoints dir (e.g. logs/<exp>/checkpoints). "
    "The latest numbered sub-directory is loaded automatically.",
    required=True,
)
_NUM_EPISODES = flags.DEFINE_integer("num_episodes", 3, "Number of episodes to run.")
_SEED = flags.DEFINE_integer("seed", 0, "Base random seed (each episode uses seed+i).")

# Video-only flags
_OUTPUT = flags.DEFINE_string("output", "inference.mp4", "Output video path.")
_RENDER_EVERY = flags.DEFINE_integer(
    "render_every",
    2,
    "Capture one frame every N steps when saving video.",
)

# Real-time flag
_REALTIME = flags.DEFINE_boolean(
    "realtime",
    False,
    "Open a live interactive MuJoCo viewer instead of saving a video. "
    "Requires a display (set DISPLAY or use a virtual framebuffer).",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_latest_checkpoint(ckpt_dir: epath.Path) -> epath.Path:
    subdirs = sorted(
        [p for p in ckpt_dir.iterdir() if p.is_dir()],
        key=lambda p: int(p.name),
    )
    if not subdirs:
        raise FileNotFoundError(f"No checkpoint sub-dirs in {ckpt_dir}")
    return subdirs[-1]


def _load_policy(env, ppo_params, ckpt_path, seed):
    """Restore checkpoint and return a JIT-compiled inference function."""
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks, **ppo_params.network_factory
    )
    training_params = {
        k: v
        for k, v in ppo_params.items()
        if k not in ("network_factory", "num_eval_envs", "num_resets_per_eval")
    }
    training_params["num_timesteps"] = 0
    training_params["num_evals"] = 0

    make_inference_fn, params, _ = ppo.train(
        environment=env,
        **training_params,
        network_factory=network_factory,
        seed=seed,
        restore_checkpoint_path=ckpt_path,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        num_eval_envs=1,
        progress_fn=lambda *_: None,
        eval_env=env,
    )
    inference_fn = make_inference_fn(params, deterministic=True)
    return jax.jit(inference_fn)


# ---------------------------------------------------------------------------
# Real-time viewer mode
# ---------------------------------------------------------------------------


def _run_realtime(env, jit_inference_fn, ppo_params, seed, num_episodes):
    """Run episodes in a live MuJoCo viewer window.

    The simulation runs on JAX/GPU; each step the state is copied back to a
    CPU MjData struct so the viewer can render it.  A time.sleep() call
    throttles the loop to wall-clock real-time.
    """
    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    episode_length = ppo_params.episode_length

    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    # Warm up JIT before opening the window so the first episode feels smooth
    print("Warming up JIT (first reset + step) ...")
    _rng = jax.random.PRNGKey(seed)
    _s = jit_reset(_rng)
    _a, _ = jit_inference_fn(_s.obs, _rng)
    jit_step(_s, _a).obs.block_until_ready()
    print("Ready — opening viewer window.")

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        for ep in range(num_episodes):
            if not viewer.is_running():
                break

            rng = jax.random.PRNGKey(seed + ep)
            state = jit_reset(rng)
            total_reward = 0.0
            step_idx = 0

            for step_idx in range(episode_length):
                if not viewer.is_running():
                    return

                step_start = time.perf_counter()

                # Sync JAX state → CPU MjData so the viewer can render it
                mj_data.qpos[:] = np.array(state.data.qpos)
                mj_data.qvel[:] = np.array(state.data.qvel)
                mj_data.mocap_pos[:] = np.array(state.data.mocap_pos)
                mj_data.mocap_quat[:] = np.array(state.data.mocap_quat)
                mj_data.ctrl[:] = np.array(state.data.ctrl)
                mujoco.mj_forward(mj_model, mj_data)
                viewer.sync()

                # Policy step on GPU
                rng, act_rng = jax.random.split(rng)
                action, _ = jit_inference_fn(state.obs, act_rng)
                state = jit_step(state, action)
                total_reward += float(state.reward)

                # Throttle to real-time (ctrl_dt = env.dt seconds per step)
                elapsed = time.perf_counter() - step_start
                time.sleep(max(0.0, env.dt - elapsed))

                if state.done:
                    break

            print(
                f"  Episode {ep + 1}/{num_episodes}: "
                f"steps={step_idx + 1}, reward={total_reward:.3f}"
            )
            time.sleep(1.0)  # brief pause before next episode reset


# ---------------------------------------------------------------------------
# Video-save mode
# ---------------------------------------------------------------------------


def _run_video(
    env, jit_inference_fn, ppo_params, seed, num_episodes, output_path, render_every
):
    """Run episodes and save a video file (no display needed)."""
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)
    episode_length = ppo_params.episode_length

    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False

    all_frames = []

    for ep in range(num_episodes):
        rng = jax.random.PRNGKey(seed + ep)
        state = jit_reset(rng)
        states = [state]
        total_reward = 0.0

        for _ in range(episode_length):
            rng, act_rng = jax.random.split(rng)
            action, _ = jit_inference_fn(state.obs, act_rng)
            state = jit_step(state, action)
            states.append(state)
            total_reward += float(state.reward)
            if state.done:
                break

        print(
            f"  Episode {ep + 1}/{num_episodes}: "
            f"steps={len(states)}, reward={total_reward:.3f}"
        )

        frames = env.render(
            states[::render_every],
            height=480,
            width=640,
            scene_option=scene_option,
        )
        all_frames.extend(frames)

    fps = 1.0 / env.dt / render_every
    media.write_video(output_path, all_frames, fps=fps)
    print(
        f"\nVideo saved → '{output_path}'  ({len(all_frames)} frames @ {fps:.0f} fps)"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv):
    del argv

    if _REALTIME.value:
        # The live viewer needs a real display — do NOT force EGL/osmesa
        os.environ.pop("MUJOCO_GL", None)
    else:
        os.environ["MUJOCO_GL"] = "egl"

    # Load environment
    env_cfg = registry.get_default_config(_ENV_NAME.value)
    env = registry.load(_ENV_NAME.value, config=env_cfg)
    print(f"Environment : {_ENV_NAME.value}")
    print(f"  obs size  : {env.observation_size}")
    print(f"  act size  : {env.action_size}")
    print(f"  ctrl_dt   : {env.dt}s  ({1/env.dt:.0f} Hz)")

    # Resolve checkpoint path
    ckpt_root = epath.Path(_CHECKPOINT_PATH.value).resolve()
    if not (ckpt_root / "_CHECKPOINT_METADATA").exists():
        ckpt_path = _find_latest_checkpoint(ckpt_root)
    else:
        ckpt_path = ckpt_root
    print(f"Checkpoint  : {ckpt_path}")

    # Load policy
    ppo_params = manipulation_params.brax_ppo_config(_ENV_NAME.value)
    jit_inference_fn = _load_policy(env, ppo_params, ckpt_path, _SEED.value)

    if _REALTIME.value:
        _run_realtime(
            env, jit_inference_fn, ppo_params, _SEED.value, _NUM_EPISODES.value
        )
    else:
        _run_video(
            env,
            jit_inference_fn,
            ppo_params,
            _SEED.value,
            _NUM_EPISODES.value,
            _OUTPUT.value,
            _RENDER_EVERY.value,
        )


def run():
    app.run(main)


if __name__ == "__main__":
    run()
