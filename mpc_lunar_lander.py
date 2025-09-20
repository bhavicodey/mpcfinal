#!/usr/bin/env python3
# mpc_lunar_lander.py
# Constrained MPC for OpenAI Gymnasium LunarLanderContinuous-v2
# Author: Bhavishyaa Vignesh
#
# Usage:
#   pip install "gymnasium[box2d]" numpy matplotlib
#   python mpc_lunar_lander.py --render 1 --episodes 1 --seed 0
#
# Notes:
# - We use an approximate point-mass dynamics model for MPC planning. It's not identical
#   to Box2D, but good enough to bias actions toward safe landings and constraint compliance.
# - Constraints: fuel budget, max vertical/horizontal speed near ground, min altitude,
#   obstacle avoidance (circular obstacles), and soft landing angle.
#
# - The controller uses CEM (Cross-Entropy Method) to optimize a sequence of continuous actions
#   over a short horizon, then applies the first action and repeats (receding horizon).
#
# - This module avoids heavy dependencies (no cvxpy). If you prefer true convex MPC,
#   you can swap the CEM planner with a cvxpy-based one and linearize dynamics around state.
#
# Tested with: gymnasium==0.29.*, Box2D==2.3.10 (via gymnasium[box2d])
#
from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any

import numpy as np

try:
    import gymnasium as gym
except Exception:
    import gym  # fallback for older gym
import matplotlib.pyplot as plt


# ---------------------------
# Utility
# ---------------------------

def clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


# ---------------------------
# Configuration dataclasses
# ---------------------------

@dataclass
class ConstraintConfig:
    # Safety / mission constraints
    max_vertical_speed: float = 0.5       # |vy| allowed near ground (normalized env units)
    max_horizontal_speed: float = 0.5     # |vx| allowed near ground
    min_altitude: float = 0.02            # don't fly below this except when landing
    max_tilt: float = 0.3                 # radians, soft landing attitude
    fuel_budget: float = 200.0            # abstract fuel units
    obstacle_centers: List[Tuple[float, float]] = field(default_factory=lambda: [(-0.5, 0.5), (0.6, 0.7)])
    obstacle_radii: List[float] = field(default_factory=lambda: [0.2, 0.15])
    # Where is "ground"? In LunarLander obs, y ~ 1.4 at top; landing pad at y ~ 0.
    ground_y: float = 0.0
    pad_x: float = 0.0
    pad_y: float = 0.0



@dataclass
class CostWeights:
    # Tracking and smoothing
    w_pos: float = 3.0
    w_alt: float = 4.0
    w_v: float = 1.0
    w_angle: float = 0.5
    w_omega: float = 0.05
    w_fuel: float = 0.1

    # Terminal landing bonus near pad
    w_terminal_pos: float = 20.0
    w_terminal_v: float = 10.0
    w_terminal_angle: float = 5.0

    # Obstacles and constraints
    w_obstacle: float = 30.0
    w_violation: float = 200.0


@dataclass
class MPCConfig:
    horizon: int = 20               # planning steps
    cem_iters: int = 4
    population: int = 300
    elite_frac: float = 0.1
    action_low: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0], dtype=np.float32))  # main in [0,1], side in [-1,1]
    action_high: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0], dtype=np.float32))
    init_std: np.ndarray = field(default_factory=lambda: np.array([0.4, 0.6], dtype=np.float32))
    gamma: float = 0.99
    dt: float = 1.0 / 50.0          # approx simulation step for internal model
    seed: int = 0


# ---------------------------
# Approximate dynamics model
# ---------------------------

class ApproxLanderDynamics:
    """
    Minimal 2D point-mass + angle model to predict effect of actions.
    State vector (approx, mapped from obs):
      s = [x, y, vx, vy, theta, omega]
    Controls (continuous action space):
      u = [main_throttle, side_throttle]  with main in [0,1], side in [-1,1]
    """
    def __init__(self, dt: float = 1/50, g: float = 10.0, thrust_main: float = 20.0, thrust_side: float = 5.0, rot_accel: float = 5.0):
        self.dt = dt
        self.g = g
        self.thrust_main = thrust_main
        self.thrust_side = thrust_side
        self.rot_accel = rot_accel

    def from_obs(self, obs: np.ndarray) -> np.ndarray:
        x, y, vx, vy, theta, omega, leg1, leg2 = obs
        return np.array([x, y, vx, vy, theta, omega], dtype=np.float32)

    def to_obs_like(self, s: np.ndarray, leg1: float = 0.0, leg2: float = 0.0) -> np.ndarray:
        x, y, vx, vy, theta, omega = s
        return np.array([x, y, vx, vy, theta, omega, leg1, leg2], dtype=np.float32)

    def step(self, s: np.ndarray, u: np.ndarray) -> np.ndarray:
        # Extract
        x, y, vx, vy, theta, omega = s
        main = float(clip(u[0], 0.0, 1.0))
        side = float(clip(u[1], -1.0, 1.0))

        # Force from main engine in body +y (rotate by theta to world)
        # Body thrust vector (0, main*thrust_main). Rotate by theta
        fx = math.sin(theta) * self.thrust_main * main
        fy = math.cos(theta) * self.thrust_main * main - self.g

        # Side engine gives lateral force roughly along +x body axis
        fx += math.cos(theta) * self.thrust_side * side
        fy += math.sin(theta) * self.thrust_side * side

        # Integrate translational
        vx2 = vx + fx * self.dt
        vy2 = vy + fy * self.dt
        x2 = x + vx2 * self.dt
        y2 = max(0.0, y + vy2 * self.dt)  # don't go under ground in the model

        # Integrate rotation (simple)
        omega2 = omega + self.rot_accel * side * self.dt
        theta2 = theta + omega2 * self.dt
        # keep theta in [-pi, pi]
        theta2 = (theta2 + math.pi) % (2 * math.pi) - math.pi

        return np.array([x2, y2, vx2, vy2, theta2, omega2], dtype=np.float32)


# ---------------------------
# Cost and constraints
# ---------------------------

class ConstraintTracker:
    def __init__(self, cfg: ConstraintConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.fuel = self.cfg.fuel_budget
        self.violations: Dict[str, int] = {
            "altitude": 0,
            "v_speed": 0,
            "h_speed": 0,
            "tilt": 0,
            "obstacle": 0,
            "fuel": 0,
        }
        self.history: Dict[str, List[float]] = {"fuel": [], "vx": [], "vy": [], "x": [], "y": [], "theta": []}

    def step(self, obs: np.ndarray, action: np.ndarray):
        # fuel model: proportional to absolute thrust commands
        main = float(clip(action[0], 0.0, 1.0))
        side = float(abs(clip(action[1], -1.0, 1.0)))
        self.fuel -= (0.8 * main + 0.2 * side)

        x, y, vx, vy, theta, omega, leg1, leg2 = obs

        # altitude constraint
        if y < self.cfg.min_altitude and y > self.cfg.ground_y + 1e-3:
            self.violations["altitude"] += 1

        # speed constraints near ground (y < 0.2)
        if y < 0.2:
            if abs(vy) > self.cfg.max_vertical_speed:
                self.violations["v_speed"] += 1
            if abs(vx) > self.cfg.max_horizontal_speed:
                self.violations["h_speed"] += 1

        # tilt
        if abs(theta) > self.cfg.max_tilt and y < 0.3:
            self.violations["tilt"] += 1

        # obstacle proximity
        for (cx, cy), r in zip(self.cfg.obstacle_centers, self.cfg.obstacle_radii):
            d = math.hypot(x - cx, y - cy)
            if d < r:
                self.violations["obstacle"] += 1

        if self.fuel < 0:
            self.violations["fuel"] += 1

        # history
        self.history["fuel"].append(self.fuel)
        self.history["vx"].append(vx)
        self.history["vy"].append(vy)
        self.history["x"].append(x)
        self.history["y"].append(y)
        self.history["theta"].append(theta)

    def violation_cost(self, obs: np.ndarray, action: np.ndarray, w: CostWeights) -> float:
        cost = 0.0
        x, y, vx, vy, theta, omega, leg1, leg2 = obs
        # speed near ground
        if y < 0.2:
            if abs(vy) > self.cfg.max_vertical_speed:
                cost += w.w_violation * (abs(vy) - self.cfg.max_vertical_speed)
            if abs(vx) > self.cfg.max_horizontal_speed:
                cost += w.w_violation * (abs(vx) - self.cfg.max_horizontal_speed)
            if abs(theta) > self.cfg.max_tilt:
                cost += w.w_violation * (abs(theta) - self.cfg.max_tilt)

        # obstacle penalty
        for (cx, cy), r in zip(self.cfg.obstacle_centers, self.cfg.obstacle_radii):
            d = math.hypot(x - cx, y - cy)
            if d < r:
                cost += w.w_obstacle * (r - d + 1e-3)

        # fuel soft penalty
        main = float(clip(action[0], 0.0, 1.0))
        side = float(abs(clip(action[1], -1.0, 1.0)))
        if self.fuel - (0.8 * main + 0.2 * side) < 0:
            cost += w.w_violation * 1.0

        return float(cost)


def rollout_cost(dyn: ApproxLanderDynamics, s0: np.ndarray, U: np.ndarray, tracker: ConstraintTracker,
                 w: CostWeights, cfg: ConstraintConfig, mpc_cfg: MPCConfig) -> Tuple[float, Dict[str, Any]]:
    """
    Rollout the approximate dynamics for a sequence of actions U and compute cost.
    Returns (total_cost, info).
    """
    gamma = mpc_cfg.gamma
    cost = 0.0
    s = s0.copy()
    fuel = tracker.fuel

    # helper to build obs-like for constraint cost
    def obs_like(st):
        x, y, vx, vy, theta, omega = st
        return np.array([x, y, vx, vy, theta, omega, 0.0, 0.0], dtype=np.float32)

    for t in range(U.shape[0]):
        u = U[t]
        # stage costs
        x, y, vx, vy, theta, omega = s
        # tracking to pad at (0,0) with upright angle
        pos_err = (x - cfg.pad_x) ** 2 + (y - max(cfg.pad_y, 0.0)) ** 2
        v_err = vx ** 2 + vy ** 2
        angle_err = theta ** 2
        omega_err = omega ** 2
        fuel_cost = 0.8 * max(0.0, u[0]) + 0.2 * abs(u[1])

        stage = (w.w_pos * (x - cfg.pad_x) ** 2 +
                 w.w_alt * (y - cfg.pad_y) ** 2 +
                 w.w_v * v_err +
                 w.w_angle * angle_err +
                 w.w_omega * omega_err +
                 w.w_fuel * fuel_cost)

        # constraints (soft)
        obs_t = obs_like(s)
        # Temporarily set tracker's fuel to local fuel for penalty estimation
        saved_fuel = tracker.fuel
        tracker.fuel = fuel
        stage += tracker.violation_cost(obs_t, u, w)
        tracker.fuel = saved_fuel

        cost += (gamma ** t) * stage

        # integrate
        s = dyn.step(s, u)
        # update local fuel
        fuel -= (0.8 * max(0.0, u[0]) + 0.2 * abs(u[1]))

    # terminal costs
    x, y, vx, vy, theta, omega = s
    term = (w.w_terminal_pos * ((x - cfg.pad_x) ** 2 + (y - cfg.pad_y) ** 2) +
            w.w_terminal_v * (vx ** 2 + vy ** 2) +
            w.w_terminal_angle * (theta ** 2))
    cost += (gamma ** U.shape[0]) * term

    return float(cost), {"terminal_state": s}


# ---------------------------
# CEM-based MPC
# ---------------------------

class CEM_MPC:
    def __init__(self, dyn: ApproxLanderDynamics, cost_fn, mpc_cfg: MPCConfig, action_low, action_high, seed: int = 0):
        self.dyn = dyn
        self.cost_fn = cost_fn
        self.cfg = mpc_cfg
        self.action_low = np.array(action_low, dtype=np.float32)
        self.action_high = np.array(action_high, dtype=np.float32)
        self.rng = np.random.RandomState(seed)

    def plan(self, s0: np.ndarray, tracker: ConstraintTracker, w: CostWeights, c_cfg: ConstraintConfig):
        H = self.cfg.horizon
        pop = self.cfg.population
        elite = max(1, int(self.cfg.elite_frac * pop))
        mean = np.tile((self.action_low + self.action_high) / 2.0, (H, 1))
        std = np.tile(self.cfg.init_std, (H, 1))

        for it in range(self.cfg.cem_iters):
            # sample
            samples = self.rng.normal(loc=mean, scale=std, size=(pop, H, 2)).astype(np.float32)
            samples = np.clip(samples, self.action_low, self.action_high)

            # evaluate
            costs = np.empty(pop, dtype=np.float32)
            for i in range(pop):
                c, _ = self.cost_fn(self.dyn, s0, samples[i], tracker, w, c_cfg, self.cfg)
                costs[i] = c

            # elite selection
            idx = np.argsort(costs)[:elite]
            elites = samples[idx]
            mean = elites.mean(axis=0)
            std = elites.std(axis=0) + 1e-5

        # return first action of the final mean sequence
        a0 = mean[0]
        return a0


# ---------------------------
# Runner
# ---------------------------

def make_env(render: bool, seed: int = 0):
    try:
        env = gym.make("LunarLanderContinuous-v3", render_mode="human" if render else None)
    except TypeError:
        # older gym
        env = gym.make("LunarLanderContinuous-v2")
        if render:
            env.render()
    try:
        env.reset(seed=seed)
    except TypeError:
        env.seed(seed)
    return env


def run_episode(render: bool, seed: int, constraints: ConstraintConfig, costs: CostWeights, mpc: MPCConfig,
                record_plot: bool = True) -> Dict[str, Any]:
    env = make_env(render, seed=seed)
    obs, info = env.reset(seed=seed)
    tracker = ConstraintTracker(constraints)
    tracker.reset()

    dyn = ApproxLanderDynamics(dt=mpc.dt)
    mpc_planner = CEM_MPC(dyn, rollout_cost, mpc, action_low=mpc.action_low, action_high=mpc.action_high, seed=mpc.seed)

    done = False
    total_reward = 0.0
    T = 0
    traj = {"x": [], "y": [], "vx": [], "vy": [], "theta": [], "omega": [], "actions": [], "rewards": []}

    while not done:
        # Map observation to internal state
        s = dyn.from_obs(obs)
        # Plan action sequence
        a = mpc_planner.plan(s, tracker, costs, constraints)
        a = np.array(a, dtype=np.float32)

        # Step env
        obs2, reward, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        total_reward += reward

        # Log + constraints
        tracker.step(obs2, a)
        x, y, vx, vy, theta, omega, leg1, leg2 = obs2
        traj["x"].append(x); traj["y"].append(y); traj["vx"].append(vx); traj["vy"].append(vy)
        traj["theta"].append(theta); traj["omega"].append(omega); traj["actions"].append(a.copy()); traj["rewards"].append(reward)

        obs = obs2
        T += 1
        if T > 2000:
            break

    env.close()

    result = {
        "total_reward": float(total_reward),
        "steps": T,
        "violations": tracker.violations,
        "history": tracker.history,
        "traj": traj,
        "constraints": constraints,
    }

    if record_plot:
        plot_episode(result)

    return result


def plot_episode(result: Dict[str, Any], save_path: str | None = None):
    # Trajectory plot with obstacles
    x = np.array(result["traj"]["x"]); y = np.array(result["traj"]["y"])
    obstacles = list(zip(result["constraints"].obstacle_centers, result["constraints"].obstacle_radii))

    plt.figure(figsize=(7, 6))
    plt.plot(x, y, label="trajectory")
    plt.scatter([0.0], [0.0], marker="x", s=80, label="landing pad")
    # obstacles
    for (cx, cy), r in obstacles:
        circ = plt.Circle((cx, cy), r, fill=False, linestyle="--")
        plt.gca().add_artist(circ)
        plt.text(cx, cy + r + 0.02, "obst", ha="center", fontsize=8)

    plt.axhline(0.0, linestyle=":", label="ground")
    plt.title("MPC Lunar Lander Trajectory")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    if save_path is None:
        save_path = "mpc_trajectory.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    print(f"[plot] saved {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", type=int, default=0, help="1 to render")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fuel", type=float, default=200.0)
    parser.add_argument("--min_alt", type=float, default=0.02)
    parser.add_argument("--max_v", type=float, default=0.5)
    parser.add_argument("--max_vx", type=float, default=0.5)
    parser.add_argument("--max_tilt", type=float, default=0.3)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--cem_iters", type=int, default=4)
    parser.add_argument("--population", type=int, default=300)
    args = parser.parse_args()

    constraints = ConstraintConfig(
        max_vertical_speed=args.max_v,
        max_horizontal_speed=args.max_vx,
        min_altitude=args.min_alt,
        max_tilt=args.max_tilt,
        fuel_budget=args.fuel,
    )
    costs = CostWeights()
    mpc_cfg = MPCConfig(
        horizon=args.horizon,
        cem_iters=args.cem_iters,
        population=args.population,
        seed=args.seed,
    )

    rng = np.random.RandomState(args.seed)

    for ep in range(args.episodes):
        print(f"\n=== Episode {ep+1}/{args.episodes} ===")
        res = run_episode(render=bool(args.render), seed=args.seed + ep, constraints=constraints, costs=costs, mpc=mpc_cfg, record_plot=True)
        print("Total reward:", res["total_reward"])
        print("Steps:", res["steps"])
        print("Violations:", res["violations"])

        # Also save a CSV of the trajectory for analysis
        import csv
        csv_path = f"trajectory_ep{ep+1}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t","x","y","vx","vy","theta","omega","a_main","a_side","reward"])
            for t, (x,y,vx,vy,th,om,a,r) in enumerate(zip(
                res["traj"]["x"],
                res["traj"]["y"],
                res["traj"]["vx"],
                res["traj"]["vy"],
                res["traj"]["theta"],
                res["traj"]["omega"],
                res["traj"]["actions"],
                res["traj"]["rewards"],
            )):
                writer.writerow([t,x,y,vx,vy,th,om,float(a[0]),float(a[1]),r])
        print(f"[save] wrote {csv_path}")


if __name__ == "__main__":
    main()
