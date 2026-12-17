import abc
import math
import warnings
from enum import Enum

import gymnasium as gym
import numpy as np
import ot
import torch
from omegaconf import Container, DictConfig

import zilot.types as ty
from zilot.envs import Env, vel_metrics_on
from zilot.envs.gymnasium_robotics import fetch_cube_speed
from zilot.utils.color_util import GOAL_COLOR
from zilot.utils.lis_util import lis_update

GOAL_CLR = (*GOAL_COLOR, 0.8)


class TaskSpec(Enum):
    SINGLE = 1
    MULTI = 2


class Task(abc.ABC, gym.Wrapper):
    _task_spec: TaskSpec | None = None

    def __init__(self, cfg: Container, env: Env):
        if self.task_spec is None:
            raise ValueError("Task must have a task_spec attribute")
        super().__init__(env)
        self.cfg = cfg

    @property
    def task_spec(self) -> TaskSpec:
        return self._task_spec

    @property
    @abc.abstractmethod
    def max_episode_length(self) -> int:
        pass

    @abc.abstractmethod
    def reset_task(self) -> None:
        """
        Resets random state so that the same goals are sampled again.
        """
        pass


class GoalTask(Task):
    _task_spec = TaskSpec.SINGLE

    def __init__(self, cfg: Container, env: Env):
        super().__init__(cfg, gym.wrappers.TimeLimit(env, max_episode_steps=cfg.max_episode_length))
        self.env: Env
        self.seed = False

    @property
    def max_episode_length(self) -> int:
        return self.cfg.max_episode_length

    def reset_task(self):
        self.seed = True

    def reset(self):
        s = self.cfg.seed if self.seed else None
        self.seed = False
        obs, info = self.env.reset(seed=s)
        obs["desired_goal"] = obs["desired_goal"].unsqueeze(0)
        return obs, info

    def step(self, action):
        self._stats = {}
        obs, reward, terminated, truncated, info = self.env.step(action)
        success = info.get("success", False) or info.get("is_success", False)
        done = success or truncated or terminated
        info["metrics"] = {
            "success": success,
            "goal_frac": float(success),
            "W1": self.cfg.eval_metric(obs["achieved_goal"], obs["desired_goal"]),
            "last": success,
            "gidx": int(success),
        }
        if vel_metrics_on(self.cfg):
            speed = fetch_cube_speed(obs["observation"]).item()
            info["metrics"]["goal_frac_vel"] = float(success and speed <= self.cfg.goal_vmax)
            info["metrics"]["cube_speed"] = speed
        return obs, reward, terminated, done, info


class TrajectoryTask(Task):
    _task_spec = TaskSpec.SINGLE

    def __init__(
        self,
        cfg: Container,
        env: Env,
        expert_trajectories: list[ty.Goal],
        steps_per_goal: int = 1,
    ):
        super().__init__(cfg, env)
        self.env: Env
        self.expert_traj = None
        self.expert_trajectories = expert_trajectories
        self.steps_per_goal = steps_per_goal
        self.demo_idx = 0

    @property
    def max_episode_length(self) -> int:
        return math.ceil(max(len(ex) * self.steps_per_goal for ex in self.expert_trajectories))

    def reset_task(self):
        _ = self.env.reset(seed=self.cfg.seed)
        self.demo_idx = 0
        self.expert_traj = None
        self.agent_history = None

    def reset(self):
        if self.demo_idx >= len(self.expert_trajectories):
            raise ValueError("Expert trajectories exhausted")
        self.expert_traj = self.expert_trajectories[self.demo_idx]
        self.demo_idx += 1
        obs0, info = self.env.reset_to_goal(self.expert_traj[0])
        obs0["desired_goal"] = self.expert_traj.clone()
        self.agent_history = [obs0["achieved_goal"].clone()]
        self.ep_len = 0
        self.lis_dp = []
        self.lis_dp_vel = []
        return obs0, info

    def step(self, action):
        stats = {}
        obs, reward, _, _, info = self.env.step(action)
        self.ep_len += 1
        obs_as_goal = obs["achieved_goal"]

        achieved_this_step_mask = self.cfg.eval_metric(obs_as_goal, self.expert_traj) <= self.cfg.goal_success_threshold
        achieved_this_step = torch.where(achieved_this_step_mask)[0]
        assert achieved_this_step.dim() == 1
        achieved_this_step = achieved_this_step.sort().values  # should be sorted, but who knows
        for gid in achieved_this_step:
            self.lis_dp = lis_update(gid.item(), self.lis_dp)
        n_goals = len(self.lis_dp)

        success = n_goals >= self.expert_traj.size(0)
        stats["success"] = success
        stats["goal_frac"] = n_goals / self.expert_traj.size(0)
        stats["last"] = achieved_this_step_mask[-1].item()
        stats["gidx"] = achieved_this_step[-1].item() if achieved_this_step.numel() > 0 else -1
        if vel_metrics_on(self.cfg):
            speed = fetch_cube_speed(obs["observation"]).item()
            if speed <= self.cfg.goal_vmax:
                for gid in achieved_this_step:
                    self.lis_dp_vel = lis_update(gid.item(), self.lis_dp_vel)
            stats["goal_frac_vel"] = len(self.lis_dp_vel) / self.expert_traj.size(0)
            stats["cube_speed"] = speed
        stats.update(self._compute_stats())
        info["metrics"] = stats
        done = self.ep_len >= self.steps_per_goal * self.expert_traj.size(0)
        self.agent_history.append(obs_as_goal.clone())
        del obs["desired_goal"]
        try:
            self.env.clear_points()
            colors = [GOAL_CLR for _ in range(self.expert_traj.size(0))]
            if self.cfg.env != "halfcheetah":
                self.env.draw_goals(self.expert_traj.clone(), colors=colors)
        except Exception as e:
            warnings.warn(f"Failed to draw points: {e}")
        try:  # move actual single goal out of the way if it exists
            p = self.expert_traj[-1].clone()
            p[:] = -99
            self.env.get_wrapper_attr("set_target")(p)
        except Exception as e:
            warnings.warn(f"Failed to move target out of the way: {e}")
        done = done or bool(info.get("flipped", False))
        return obs, reward, done, done, info

    def _compute_stats(self) -> float:
        a = self.expert_traj
        b = torch.stack(self.agent_history)
        M = self.cfg.eval_metric(a[:, None, :], b[None, :, :])
        W1 = ot.emd2([], [], M.cpu().numpy())
        return dict(W1=W1)


class FixedTrajectoryTask(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        trajectory: str = "L-sparse",
        n: int = 512,
        **kwargs,
    ):
        is_dense = trajectory.endswith("-dense")
        shape = trajectory.split("-")[0]
        step_size = cfg.step_size if is_dense else 1e8

        # goal space
        # z is the exact z that the object has after one step in the environment (env.reset(); env.step())
        z = {
            "fetch_pick_and_place": 0.42473605275154114,
            "fetch_push": 0.4247373938560486,
            "fetch_slide_large_2D": 0.4249346852302551,
        }[cfg.env]
        y_lo, y_hi = {
            "fetch_pick_and_place": (0.45, 1.05),
            "fetch_push": (0.45, 1.05),
            "fetch_slide_large_2D": (0.4, 1.1),
        }[cfg.env]
        x_lo, x_hi = {
            "fetch_pick_and_place": (1.15, 1.4),
            "fetch_push": (1.15, 1.4),
            "fetch_slide_large_2D": (1.1, 1.4),
        }[cfg.env]
        marg = 0.05
        margin = torch.tensor([marg, marg, 0.0])
        min_goal = torch.tensor([x_lo, y_lo, z]) + margin
        max_goal = torch.tensor([x_hi, y_hi, z]) - margin
        middle = (min_goal + max_goal) / 2

        def S(i):
            p1 = torch.tensor([middle[0], min_goal[1], middle[2]])
            p2 = torch.tensor([middle[0], middle[1], middle[2]])
            p3 = torch.tensor([middle[0], max_goal[1], middle[2]])

            def circle(p1, p2, right=True):
                c = (p1 + p2) / 2
                r = torch.norm(p2 - p1) / 2
                length = max(math.ceil(math.pi * r / step_size), 2) + 1
                t = torch.linspace(0, math.pi, length)
                if right:
                    t = t - math.pi / 2
                else:
                    t = t.flip(0) + math.pi / 2
                x = c[0] + r * torch.cos(t)
                y = c[1] + r * torch.sin(t)
                z = middle[2].expand_as(x)
                return torch.stack([x, y, z], dim=1)

            ori = (i % 4) < 2
            curve = torch.cat([circle(p1, p2, ori)[:-1], circle(p2, p3, not ori)], dim=0)
            flip = i % 2
            if flip:
                curve = curve.flip(0)
            return curve

        def L(i):
            p1, p2, p3, p4 = [
                min_goal,
                torch.tensor([max_goal[0], min_goal[1], middle[2]]),
                max_goal,
                torch.tensor([min_goal[0], max_goal[1], middle[2]]),
            ]
            variants = [
                [p1, p2, p3],
                [p2, p1, p4],
                [p3, p4, p1],
                [p4, p3, p2],
            ]
            p1, p2, p3 = variants[i % 4]
            t1 = torch.linspace(0, 1, max(torch.norm(p2 - p1).div(step_size).ceil().int(), 2))
            t2 = torch.linspace(0, 1, max(torch.norm(p3 - p2).div(step_size).ceil().int(), 2))
            ll1 = (1 - t1[:-1, None]) * p1 + t1[:-1, None] * p2
            ll2 = (1 - t2[:, None]) * p2 + t2[:, None] * p3
            return torch.cat([ll1, ll2], dim=0)

        def U(i):
            p1, p2, p3, p4 = [
                min_goal,
                torch.tensor([max_goal[0], min_goal[1], middle[2]]),
                max_goal,
                torch.tensor([min_goal[0], max_goal[1], middle[2]]),
            ]
            variants = [
                [p1, p4, p3, p2],
                [p2, p3, p4, p1],
                [p3, p2, p1, p4],
                [p4, p1, p2, p3],
            ]
            p1, p2, p3, p4 = variants[i % 4]
            t1 = torch.linspace(0, 1, max(torch.norm(p2 - p1).div(step_size).ceil().int(), 2))
            t2 = torch.linspace(0, 1, max(torch.norm(p3 - p2).div(step_size).ceil().int(), 2))
            t3 = torch.linspace(0, 1, max(torch.norm(p4 - p3).div(step_size).ceil().int(), 2))
            ll1 = (1 - t1[:-1, None]) * p1 + t1[:-1, None] * p2
            ll2 = (1 - t2[:-1, None]) * p2 + t2[:-1, None] * p3
            ll3 = (1 - t3[:, None]) * p3 + t3[:, None] * p4
            return torch.cat([ll1, ll2, ll3], dim=0)

        if shape == "S":
            expert_trajectories = [S(i) for i in range(n)]
        elif shape == "L":
            expert_trajectories = [L(i) for i in range(n)]
        elif shape == "U":
            expert_trajectories = [U(i) for i in range(n)]
        else:
            raise ValueError(f"Invalid trajectory: {trajectory}")

        n_steps = cfg.eval_metric(expert_trajectories[0][:-1], expert_trajectories[0][1:]).sum().item() / cfg.step_size
        n_goals = len(expert_trajectories[0])
        slack_per_step = 8.0
        kwargs.setdefault("steps_per_goal", slack_per_step * n_steps / n_goals)

        super().__init__(cfg, env, expert_trajectories, **kwargs)


def _circle(center, radius, n=12) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n + 1)
    return np.stack([center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)], axis=1)


# maze trajectories in continuous xy coordinates, per env (cell centers of the free maze cells)
MAZE_TRAJECTORIES = {
    "pointmaze_medium": {
        "circle": np.array(
            [
                [-2.5, -2.5],
                [-0.5, -2.5],
                [-0.5, -1.5],
                [0.5, -1.5],
                [0.5, 0.5],
                [-1.5, 0.5],
                [-1.5, -0.5],
                [-2.5, -0.5],
                [-2.5, -2.5],
            ]
        ),
        "path": np.array(
            [
                [-2.5, 2.5],
                [-1.5, 1.5],
                [-1.5, 0.5],
                [0.5, 0.5],
                [0.5, -0.5],
                [2.5, -0.5],
                [2.5, -2.5],
                [1.5, -2.5],
            ]
        ),
    },
    # MEDIUM_MAZE_DIVERSE_GR (8x8 cells, size 4, centered at origin): free cell centers at x,y in {-14,...,14}
    "antmaze_medium": {
        # circle inside the free 2x2 block at the top-left (cells around x in [-12,-4], y in [4,12])
        "circle": _circle((-8.0, 8.0), 2.0),
        # snake through the corridors from the top-left reset cell (-10,10) to the bottom-right goal cell (6,-10)
        "path": np.array(
            [
                [-10, 10],
                [-10, 6],
                [-6, 6],
                [-6, 2],
                [-2, 2],
                [2, 2],
                [2, -2],
                [6, -2],
                [10, -2],
                [10, -6],
                [10, -10],
                [6, -10],
            ]
        ),
    },
    # OPEN map (7x5 cells, size 4): free interior x in [-10,10], y in [-6,6]
    "antmaze_open": {
        "circle": _circle((0.0, 0.0), 5.0, n=16),
        "path": np.array(
            [
                [-8, -4],
                [-8, 4],
                [8, 4],
                [8, -4],
            ]
        ),
    },
    # U map (5x5 cells, size 4, centered at origin): free cells are the top row y=4 (x in {-4,0,4}),
    # the right column x=4 (y in {-4,0,4}) and the bottom row y=-4 (x in {-4,0,4}); the left column is
    # blocked at y=0 (U_MAZE[2][1] == 1), so the free region is a "C"/bracket shape open to the left
    "antmaze_umaze": {
        # closed loop along the free cells: top row -> right column -> bottom row -> back
        "circle": np.array(
            [
                [-4, 4],
                [0, 4],
                [4, 4],
                [4, 0],
                [4, -4],
                [0, -4],
                [-4, -4],
                [0, -4],
                [4, -4],
                [4, 0],
                [4, 4],
                [0, 4],
                [-4, 4],
            ]
        ),
        # top-left -> top row -> down the right column -> bottom row -> bottom-left
        "path": np.array(
            [
                [-4, 4],
                [0, 4],
                [4, 4],
                [4, 0],
                [4, -4],
                [0, -4],
                [-4, -4],
            ]
        ),
    },
}


class MazeCircleTask(TrajectoryTask):
    def __init__(self, cfg: Container, env: Env, n: int = 512, trajectory: str = "path-sparse", **kwargs):
        traj, kind = trajectory.split("-")

        try:
            c = MAZE_TRAJECTORIES[cfg.env][traj].copy()
        except KeyError:
            raise ValueError(f"Invalid trajectory: {trajectory} for env {cfg.env}")

        if kind == "dense":
            stride = float(cfg.get("dense_stride", 12))
            ii = np.ceil(cfg.eval_metric(c[:-1], c[1:]) / cfg.step_size / stride).astype(int)
            t = np.concatenate(
                [
                    np.linspace(1, 0, ni + 1)[:, None] * c1 + np.linspace(0, 1, ni + 1)[:, None] * c2
                    for c1, c2, ni in zip(c[:-1], c[1:], ii)
                ]
            )
            expert_trajectories = [torch.from_numpy(t.copy()).float() for _ in range(n)]
        elif kind == "sparse":
            expert_trajectories = [torch.from_numpy(c.copy()).float() for _ in range(n)]
        else:
            raise ValueError(f"Invalid trajectory: {trajectory}")

        n_steps = cfg.eval_metric(expert_trajectories[0][:-1], expert_trajectories[0][1:]).sum().item() / cfg.step_size
        n_goals = len(expert_trajectories[0])
        slack_per_step = float(cfg.get("slack_per_step", 2.0))
        kwargs.setdefault("steps_per_goal", slack_per_step * n_steps / n_goals)
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahFrontFlip(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        # t_max = 21  # HalfCheetah-v4 runs at 20Hz (frameskip=5, sim timestep=0.01), flips take ~1s
        start = torch.tensor([1, np.deg2rad(180)], dtype=torch.float32)
        end = torch.tensor([2, np.deg2rad(360)], dtype=torch.float32)

        flip = torch.stack([start, end], dim=0)

        expert_trajectories = [flip.clone() for _ in range(n)]

        kwargs.setdefault("steps_per_goal", 80 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahBackFlip(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        # t_max = 21  # HalfCheetah-v4 runs at 20Hz (frameskip=5, sim timestep=0.01), flips take ~1s
        start = torch.tensor([0, np.deg2rad(-180)], dtype=torch.float32)
        end = torch.tensor([0, np.deg2rad(-360)], dtype=torch.float32)

        flip = torch.stack([start, end], dim=0)

        expert_trajectories = [flip.clone() for _ in range(n)]

        kwargs.setdefault("steps_per_goal", 80 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahRunningFrontFlip(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        # t_max = 21  # HalfCheetah-v4 runs at 20Hz (frameskip=5, sim timestep=0.01), flips take ~1s

        flip = torch.tensor(
            [
                [4, np.deg2rad(0)],
                [5, np.deg2rad(180)],
                [6, np.deg2rad(360)],
            ],
            dtype=torch.float32,
        )

        expert_trajectories = [flip.clone() for _ in range(n)]

        kwargs.setdefault("steps_per_goal", 150 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahRunningBackFlip(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        # t_max = 21  # HalfCheetah-v4 runs at 20Hz (frameskip=5, sim timestep=0.01), flips take ~1s

        flip = torch.tensor(
            [
                [4, np.deg2rad(0)],
                [4, np.deg2rad(-180)],
                [4, np.deg2rad(-360)],
            ],
            dtype=torch.float32,
        )

        expert_trajectories = [flip.clone() for _ in range(n)]

        kwargs.setdefault("steps_per_goal", 150 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahRunForward(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        start = torch.tensor([1.0, np.deg2rad(0)], dtype=torch.float32)
        end = torch.tensor([5.0, np.deg2rad(0)], dtype=torch.float32)
        t = torch.linspace(0, 1, 10)
        run = (1 - t[:, None]) * start + t[:, None] * end
        expert_trajectories = [run.clone() for _ in range(n)]
        kwargs.setdefault("steps_per_goal", 120 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahRunBackward(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        start = torch.tensor([-1.0, np.deg2rad(0)], dtype=torch.float32)
        end = torch.tensor([-5.0, np.deg2rad(0)], dtype=torch.float32)
        t = torch.linspace(0, 1, 10)
        run = (1 - t[:, None]) * start + t[:, None] * end
        expert_trajectories = [run.clone() for _ in range(n)]
        kwargs.setdefault("steps_per_goal", 120 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahHopForward(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        start = torch.tensor([1.0, np.deg2rad(-66)], dtype=torch.float32)
        end = torch.tensor([5.0, np.deg2rad(-66)], dtype=torch.float32)
        t = torch.linspace(0, 1, 10)
        run = (1 - t[:, None]) * start + t[:, None] * end
        expert_trajectories = [run.clone() for _ in range(n)]
        kwargs.setdefault("steps_per_goal", 300 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


class CheetahHopBackward(TrajectoryTask):
    def __init__(
        self,
        cfg: Container,
        env: Env,
        n: int = 512,
        **kwargs,
    ):
        start = torch.tensor([-1.0, np.deg2rad(66)], dtype=torch.float32)
        end = torch.tensor([-5.0, np.deg2rad(66)], dtype=torch.float32)
        t = torch.linspace(0, 1, 10)
        run = (1 - t[:, None]) * start + t[:, None] * end
        expert_trajectories = [run.clone() for _ in range(n)]
        kwargs.setdefault("steps_per_goal", 300 / expert_trajectories[0].size(0))
        super().__init__(cfg, env, expert_trajectories, **kwargs)


_DATASET_CACHE: dict = {}


class DemoTask(TrajectoryTask):
    """Eval task that replays expert trajectories from the offline dataset (e.g. D4RL demos).

    Each expert trajectory is the `achieved_goal` sequence of a successful dataset episode.
    The env is reset so that the initial achieved goal equals the first expert goal
    (`reset_to_goal`), and the policy is scored on tracking the whole trajectory
    (success/goal_frac/W1 as in TrajectoryTask).
    """

    def __init__(self, cfg: Container, env: Env, n: int = 512, **kwargs):
        from zilot.envs.dsets import get_dataset  # lazy import to avoid circulars

        if cfg.get("dset", None) is None:
            raise ValueError("DemoTask requires a dataset, e.g. `dset=minari`")
        key = (cfg.env, str(cfg.dset))
        if key not in _DATASET_CACHE:
            _DATASET_CACHE[key] = get_dataset(cfg.dset, cfg, None)
        dataset = _DATASET_CACHE[key]

        zero = torch.zeros(3)
        trajs = [
            td["achieved_goal"].float()
            for td in dataset
            if bool(cfg.eval_metric(td["achieved_goal"][-1], zero) <= cfg.goal_success_threshold)
        ]
        if len(trajs) == 0:  # fall back to all episodes if none are successful
            trajs = [td["achieved_goal"].float() for td in dataset]
        max_goals = int(cfg.get("demo_max_goals", 64))
        expert_trajectories = []
        for traj in trajs[:n]:
            m = min(max_goals, len(traj))
            idx = torch.linspace(0, len(traj) - 1, m).round().long()
            expert_trajectories.append(traj[idx])
        # keep episode length at max_episode_length: ep_len = steps_per_goal * n_goals
        kwargs.setdefault("steps_per_goal", cfg.max_episode_length / max_goals)
        super().__init__(cfg, env, expert_trajectories, **kwargs)


def make_task_from_env(name: str, cfg: DictConfig, env: Env) -> Task:
    if name == "goal":
        return GoalTask(cfg=cfg, env=env)
    if "adroit" in cfg.env.lower():
        if name == "demo":
            return DemoTask(cfg=cfg, env=env)
    if "fetch" in cfg.env.lower():
        if name in ["S-sparse", "L-sparse", "U-sparse", "S-dense", "L-dense", "U-dense"]:
            return FixedTrajectoryTask(cfg=cfg, env=env, trajectory=name)
    if "maze" in cfg.env.lower():
        if name in ["circle-sparse", "circle-dense", "path-sparse", "path-dense"]:
            return MazeCircleTask(cfg=cfg, env=env, trajectory=name)
    if "cheetah" in cfg.env.lower():
        if name == "frontflip":
            return CheetahFrontFlip(cfg=cfg, env=env)
        elif name == "frontflip-running":
            return CheetahRunningFrontFlip(cfg=cfg, env=env)
        elif name == "backflip":
            return CheetahBackFlip(cfg=cfg, env=env)
        elif name == "backflip-running":
            return CheetahRunningBackFlip(cfg=cfg, env=env)
        elif name == "hop-forward":
            return CheetahHopForward(cfg=cfg, env=env)
        elif name == "hop-backward":
            return CheetahHopBackward(cfg=cfg, env=env)
        elif name == "run-forward":
            return CheetahRunForward(cfg=cfg, env=env)
        elif name == "run-backward":
            return CheetahRunBackward(cfg=cfg, env=env)

    raise ValueError(f"Unknown task {name} for env {cfg.env}")


def make_tasks_from_env(cfg: DictConfig, env: Env) -> dict[str, Task]:
    return {k: make_task_from_env(name=k, cfg=cfg, env=env) for k in cfg.tasks.keys()}


if __name__ == "__main__":
    from omegaconf import OmegaConf

    from zilot.envs import make_env
    from zilot.parse import parse_cfg

    warnings.filterwarnings("ignore", category=DeprecationWarning)

    cfg = OmegaConf.load("cfg/config.yaml")
    cfg = parse_cfg(cfg)
    env = make_env(cfg)

    def imitate_task_usage(cfg, env):
        task = GoalTask(cfg, env)
        task.reset_task()
        seq1 = [task.reset() for _ in range(10)]
        task.reset_task()
        seq2 = [task.reset() for _ in range(10)]
        return seq1, seq2

    seq1, seq2 = imitate_task_usage(cfg, env)
    seq3, seq4 = imitate_task_usage(cfg, env)
    for s1, s2, s3, s4 in zip(seq1, seq2, seq3, seq4):
        assert (s1[0] == s2[0]).all() and (s1[0] == s3[0]).all() and (s1[0] == s4[0]).all()
        assert (s1[1] == s2[1]).all() and (s1[1] == s3[1]).all() and (s1[1] == s4[1]).all()
    print("Success!")
