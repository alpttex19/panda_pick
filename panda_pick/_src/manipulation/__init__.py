# Trimmed manipulation module — only PandaPickCube / PandaPickCubeOrientation.
from typing import Any, Callable, Dict, Optional, Tuple, Type, Union

import jax
from ml_collections import config_dict
from mujoco import mjx

from panda_pick._src import mjx_env
from panda_pick._src.manipulation.franka_emika_panda import pick as panda_pick

_envs = {
    "PandaPickCube": panda_pick.PandaPickCube,
    "PandaPickCubeOrientation": panda_pick.PandaPickCubeOrientation,
    "PandaPickSphere": panda_pick.PandaPickSphere,
}

_cfgs = {
    "PandaPickCube": panda_pick.default_config,
    "PandaPickCubeOrientation": panda_pick.default_config,
    "PandaPickSphere": panda_pick.sphere_default_config,
}

_randomizer: Dict = {}


def __getattr__(name):
    if name == "ALL_ENVS":
        return tuple(_envs.keys())
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def register_environment(
    env_name: str,
    env_class: Type[mjx_env.MjxEnv],
    cfg_class: Callable[[], config_dict.ConfigDict],
) -> None:
    _envs[env_name] = env_class
    _cfgs[env_name] = cfg_class


def get_default_config(env_name: str) -> config_dict.ConfigDict:
    if env_name not in _cfgs:
        raise ValueError(f"Env '{env_name}' not found. Available: {list(_cfgs.keys())}")
    return _cfgs[env_name]()


def load(
    env_name: str,
    config: Optional[config_dict.ConfigDict] = None,
    config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
) -> mjx_env.MjxEnv:
    mjx_env.ensure_menagerie_exists()
    if env_name not in _envs:
        raise ValueError(f"Env '{env_name}' not found. Available: {list(_envs.keys())}")
    config = config or get_default_config(env_name)
    return _envs[env_name](config=config, config_overrides=config_overrides)


def get_domain_randomizer(
    env_name: str,
) -> Optional[Callable[[mjx.Model, jax.Array], Tuple[mjx.Model, mjx.Model]]]:
    if env_name not in _randomizer:
        return None
    return _randomizer[env_name]
