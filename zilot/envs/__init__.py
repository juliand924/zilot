from typing import Union

import torch
from gymnasium_robotics import GoalEnv

from zilot.envs.base import EnvMixin
from zilot.envs.gymnasium_mujoco import DSETS as DSETS_MJ
from zilot.envs.gymnasium_mujoco import GOAL_TRANSFORMS as GOAL_TRANSFORMS_MJ
from zilot.envs.gymnasium_mujoco import make_env as make_mujoco_env
from zilot.envs.gymnasium_robotics import DSETS as DSETS_GR
from zilot.envs.gymnasium_robotics import make_fetch_vel_goal_transform
from zilot.envs.gymnasium_robotics import GOAL_TRANSFORMS as GOAL_TRANSFORMS_GR
from zilot.envs.gymnasium_robotics import OBS_TRANSFORMS as OBS_TRANSFORMS_GR
from zilot.envs.gymnasium_robotics import make_env as make_gr_env

Env = Union[EnvMixin, GoalEnv]


GOAL_TRANSFORMS = {**GOAL_TRANSFORMS_GR, **GOAL_TRANSFORMS_MJ}

OBS_TRANSFORMS = {**OBS_TRANSFORMS_GR}

DSETS = {**DSETS_GR, **DSETS_MJ}


def goal_vel_on(cfg) -> bool:
    return cfg.get("goal_vel", False)


def goal_vel_masked(cfg) -> bool:
    return goal_vel_on(cfg) and cfg.get("goal_vel_mask_p", 0.0) > 0


def vel_metrics_on(cfg) -> bool:
    return goal_vel_on(cfg) or cfg.get("goal_vel_gate", False)


def get_goal_transform(cfg):
    """obs -> model goal"""
    if goal_vel_on(cfg):
        return make_fetch_vel_goal_transform(cfg.goal_vel_scale, flag=goal_vel_masked(cfg))
    return GOAL_TRANSFORMS.get(cfg.env)


def augment_goal(cfg, goal):
    if not goal_vel_on(cfg):
        return goal

    v = torch.zeros_like(goal)
    if not goal_vel_masked(cfg):
        return torch.cat([goal, v], dim=-1)

    flag = torch.full_like(goal[..., :1], float(cfg.goal_vel_expert == "rest"))
    if cfg.goal_vel_expert == "last":
        flag[-1] = 1.0  # final waypoint

    return torch.cat([goal, v, flag], dim=-1)


def goal_space_metric(cfg):
    if not goal_vel_masked(cfg):
        return cfg.eval_metric

    def masked_l2(s, g):
        dp2 = (s[..., 0:3] - g[..., 0:3]).pow(2).sum(-1)
        dv2 = (s[..., 3:6] - g[..., 3:6]).pow(2).sum(-1)
        flag = g[..., 6].clamp(0.0, 1.0)
        return (dp2 + flag * dv2).sqrt()

    return masked_l2


def make_env(cfg) -> EnvMixin:
    """
    unified interface for making environments
    """
    env = None
    exception = None
    for fn in [make_gr_env, make_mujoco_env]:
        try:
            env: Env = fn(cfg, render_mode="rgb_array", max_episode_steps=10_000_000)
        except KeyError:
            continue
        except Exception as e:
            exception = e
            break
    if env is None:
        raise ValueError(f'Failed to make environment "{cfg.env}": {exception}')

    cfg.setdefault("obs", "state")
    try:
        cfg.obs_shape = {k: v.shape for k, v in env.observation_space["observation"].items()}
    except Exception:  # Box
        cfg.obs_shape = {cfg.obs: env.observation_space["observation"].shape}

    cfg.goal = cfg.get("goal", cfg.obs)  # default: goal is obs which is state
    try:
        cfg.goal_shape = {k: v.shape for k, v in env.observation_space["desired_goal"].items()}
    except Exception:  # Box
        cfg.goal_shape = {cfg.goal: env.observation_space["desired_goal"].shape}

    if goal_vel_on(cfg):
        cfg.goal_shape = {cfg.goal: (7,) if goal_vel_masked(cfg) else (6,)}

    cfg.action_dim = env.action_space.shape[0]
    cfg.value_scale = cfg.max_episode_length
    print(f"Reward range: [{-cfg.value_scale}, 0]")

    return env
