"""Carries out the plan picked in the chat, inside the running physics world.

Legged bodies step with a rhythmic gait on their own joints while their root is
steered toward each waypoint and kept upright; the drone flies with its hover
controller and the car drives with its own. `apply` runs on the physics thread
(Simulation._step) under the simulation lock.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from world.maps import terrain_height

TIMEOUT = 150.0          # s of sim time before a run is stopped
EZ = np.array([0.0, 0.0, 1.0])
TAU = 2 * math.pi

# freq: gait Hz at cruise · speed: cruise m/s · jump: launch m/s · reach: arrival radius m
# carry: where a carried apple sits, in the root's frame
BODY = {
    "dog": dict(freq=2.6, speed=0.9, jump=2.4, reach=0.45, carry=(0.36, 0.0, 0.05)),
    "humanoid": dict(freq=1.7, speed=0.55, jump=2.0, reach=0.5, carry=(0.3, 0.0, 0.12)),
    "fly": dict(freq=6.0, speed=0.5, jump=1.8, reach=0.3, carry=(0.16, 0.0, -0.04)),
    "drone": dict(freq=0.0, speed=1.6, jump=0.0, reach=0.35, carry=(0.0, 0.0, -0.17)),
    "car": dict(freq=0.0, speed=4.0, jump=0.0, reach=1.6, carry=(0.0, 0.0, 0.45)),
}
LEGGED_DEFAULT = BODY["dog"]


@dataclass
class Step:
    kind: str                     # go | grab | drop | jump | spin | wave | wait | follow | land | pose | face
    label: str
    target: object = None         # [x, y, z] | "apple" | "start" | "here" | ("body", key)
    speed: float = 1.0            # multiple of the body's cruise speed (jump: forward m/s)
    height: float = 1.2           # drone / airborne fly: height above the target
    radius: float | None = None
    seconds: float = 0.0
    turns: float = 1.0
    count: int = 1
    forward: float = 0.0          # jump: forward speed, m/s
    air: bool = False             # the fly travels airborne
    pose: str = ""                # pose: sit | lie | bow | crouch | tall


def ground(sim, x: float, y: float) -> float:
    info = sim.world.map
    if info is not None and info.key == "open":
        return float(terrain_height(np.array(x), np.array(y)))
    return 0.0


def _wrap(a: float) -> float:
    return (a + math.pi) % TAU - math.pi


class Actor:
    def __init__(self, sim, key: str, steps: list[Step]):
        m, d = sim.m, sim.d
        self.key = key
        self.h = sim.world.bodies[key]
        self.c = sim.controllers[key]
        self.kind = self.h.spec.kind
        self.cfg = BODY.get(key, LEGGED_DEFAULT)
        self.steps = steps
        self.i = 0
        self.t = 0.0
        self.sub = 0
        self.phase = 0.0
        self.clock = 0.0
        self.done = False
        self.ok = True
        self.note = ""
        root = self.h.root_body
        self.start = d.xpos[root].copy()
        self.last = self.start[:2].copy()
        self.dist = 0.0
        pre = self.h.spec.prefix
        names = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or "").removeprefix(pre)
                 for a in self.h.actuators]
        self.ix = {n: i for i, n in enumerate(names)}
        self.n = len(names)
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, self.h.home_qpos[3:7])
        self.up_local = R0.reshape(3, 3).T @ EZ          # the body's "up" at rest, in its own frame
        hx, hy = self.h.home_qpos[0], self.h.home_qpos[1]
        self.stand = float(self.h.home_qpos[2] - ground(sim, hx, hy))
        self.carry_pose = False
        self.anchor = self.start.copy()
        if self.c.hover is not None:
            self.c.hover.setpoint = np.array([self.start[0], self.start[1], max(self.start[2], 1.2)])

    # -- helpers --------------------------------------------------------------------------
    @property
    def step(self) -> Step:
        return self.steps[min(self.i, len(self.steps) - 1)]

    def _set(self, o: np.ndarray, name: str, v: float) -> None:
        i = self.ix.get(name)
        if i is not None:
            o[i] += v

    def _resolve(self, sim, d, target) -> np.ndarray:
        if target == "apple":
            return d.xpos[sim.world.objects["apple"]].copy()
        if target == "start":
            return np.array([self.start[0], self.start[1], ground(sim, *self.start[:2])])
        if target == "here":                                # where this step began (fixed)
            return np.array([self.anchor[0], self.anchor[1], ground(sim, *self.anchor[:2])])
        if isinstance(target, tuple) and target[0] == "body":
            return d.xpos[sim.world.bodies[target[1]].root_body].copy()
        pt = np.array(target, float)
        pt[2] = max(pt[2], ground(sim, pt[0], pt[1]))       # waypoints are given at z=0; hills are higher
        return pt

    def _gait(self, amp: float) -> np.ndarray:
        o = np.zeros(self.n)
        if amp <= 0:
            return o
        ph = self.phase
        if self.key == "dog":
            for leg, p in (("FL", 0.0), ("RR", 0.0), ("FR", math.pi), ("RL", math.pi)):
                c, s = math.cos(ph + p), math.sin(ph + p)
                self._set(o, f"{leg}_thigh", 0.32 * amp * c)
                self._set(o, f"{leg}_calf", -0.6 * amp * max(s, 0.0))
        elif self.key == "humanoid":
            for side, p in (("left", 0.0), ("right", math.pi)):
                c, s = math.cos(ph + p), math.sin(ph + p)
                self._set(o, f"{side}_hip_pitch_joint", -0.38 * amp * c)
                self._set(o, f"{side}_knee_joint", 0.75 * amp * max(s, 0.0))
                self._set(o, f"{side}_ankle_pitch_joint", -0.35 * amp * max(s, 0.0))
                self._set(o, f"{side}_shoulder_pitch_joint", 0.4 * amp * c)
        elif self.key == "fly":
            for seg in ("T1", "T2", "T3"):
                for side in ("left", "right"):
                    p = 0.0 if (seg in ("T1", "T3")) == (side == "left") else math.pi   # tripod gait
                    c, s = math.cos(ph + p), math.sin(ph + p)
                    self._set(o, f"coxa_{seg}_{side}", 0.35 * amp * c)
                    self._set(o, f"femur_{seg}_{side}", -0.35 * amp * max(s, 0.0))
                    self._set(o, f"tibia_{seg}_{side}", 0.45 * amp * max(s, 0.0))
        return o

    def _wings(self, o: np.ndarray) -> None:
        w = math.sin(TAU * 18.0 * self.clock)
        for side in ("left", "right"):
            self._set(o, f"wing_yaw_{side}", 0.95 * w)
            self._set(o, f"wing_pitch_{side}", 0.7 * math.cos(TAU * 18.0 * self.clock))

    def _carry_offsets(self, o: np.ndarray) -> None:
        if self.key == "humanoid":
            self._set(o, "left_shoulder_pitch_joint", -0.8)
            self._set(o, "right_shoulder_pitch_joint", -0.8)

    def _root(self, d, vx: float, vy: float, yaw_rate: float, vz: float | None = None, pitch: float = 0.0) -> None:
        """Steer the root: horizontal velocity and turning, while keeping the body upright
        (or pitched nose-up by `pitch` radians, nose-down if negative)."""
        dof = self.h.dof_adr
        R = d.xmat[self.h.root_body].reshape(3, 3)
        d.qvel[dof[0]] = vx
        d.qvel[dof[1]] = vy
        if vz is not None:
            d.qvel[dof[2]] = vz
        up = EZ
        if pitch:
            h = math.atan2(R[1, 0], R[0, 0])
            fwd = np.array([math.cos(h), math.sin(h), 0.0])
            up = math.cos(pitch) * EZ - math.sin(pitch) * fwd
        w = 8.0 * np.cross(R @ self.up_local, up) + np.array([0.0, 0.0, yaw_rate])
        d.qvel[dof[3:6]] = R.T @ w                          # free-joint spin is in the body frame

    def _support(self, sim, d, airborne_alt: float | None = None) -> float | None:
        """Vertical velocity that stops a sagging body, or flies the fly at an altitude."""
        p = d.xpos[self.h.root_body]
        g = ground(sim, p[0], p[1])
        if airborne_alt is not None:
            return float(np.clip(2.5 * (g + airborne_alt - p[2]), -1.5, 1.5))
        if p[2] < g + 0.75 * self.stand:
            return float(2.5 * (g + self.stand - p[2]))
        return None

    def _heading(self, d) -> float:
        R = d.xmat[self.h.root_body].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def _walk(self, sim, d, dt, goal: np.ndarray, speed: float, radius: float, air: bool) -> float:
        p = d.xpos[self.h.root_body]
        to = goal[:2] - p[:2]
        dist = float(np.hypot(*to))
        cruise = self.cfg["speed"] * speed
        if dist <= radius:
            v, yaw_rate = 0.0, 0.0
        else:
            err = _wrap(math.atan2(to[1], to[0]) - self._heading(d))
            yaw_rate = float(np.clip(3.0 * err, -2.5, 2.5))
            v = cruise * max(0.0, math.cos(err)) ** 2 * min(1.0, 0.3 + dist / 0.8)
        h = self._heading(d)
        vz = self._support(sim, d, 1.0 if air else None)
        self._root(d, v * math.cos(h), v * math.sin(h), yaw_rate, vz)
        stride = min(1.0, v / max(cruise, 1e-6) + 0.3 * abs(yaw_rate)) if not air else 0.0
        self.phase += TAU * self.cfg["freq"] * math.sqrt(max(speed, 0.3)) * dt * (0.4 + 0.6 * stride)
        o = self._gait(stride * min(1.3, 0.85 + 0.25 * speed))
        if air:
            self._wings(o)
        self._pose(o)
        return dist

    def _pose(self, o: np.ndarray) -> None:
        if self.carry_pose:
            self._carry_offsets(o)
        self.c.offset[:] = o

    def _still(self, sim, d) -> None:
        self._root(d, 0.0, 0.0, 0.0, self._support(sim, d))

    # -- step kinds -------------------------------------------------------------------------
    def _go(self, sim, d, dt, s: Step) -> bool:
        goal = self._resolve(sim, d, s.target)
        radius = s.radius if s.radius is not None else self.cfg["reach"]
        if self.c.hover is not None:
            hv = self.c.hover
            want = np.array([goal[0], goal[1], goal[2] + s.height])
            delta = want - hv.setpoint
            step = self.cfg["speed"] * s.speed * dt
            n = float(np.linalg.norm(delta))
            hv.setpoint = want if n <= step else hv.setpoint + delta * (step / n)
            return float(np.linalg.norm(d.xpos[self.h.root_body] - want)) < max(radius, 0.25)
        if self.c.drive is not None:
            self.c.drive.target = goal[:2].copy()
            return float(np.hypot(*(goal[:2] - d.xpos[self.h.root_body][:2]))) < radius
        return self._walk(sim, d, dt, goal, s.speed, radius, s.air) <= radius

    def _follow(self, sim, d, dt, s: Step) -> bool:
        goal = self._resolve(sim, d, s.target)
        if self.c.hover is not None:
            self.c.hover.setpoint = np.array([goal[0], goal[1], goal[2] + s.height])
        else:
            self._walk(sim, d, dt, goal, s.speed, s.radius or 1.2, s.air)
        return self.t >= s.seconds

    def _wait(self, sim, d, dt, s: Step) -> bool:
        if self.c.hover is None and self.c.drive is None:
            o = np.zeros(self.n)
            if s.air:
                self._root(d, 0.0, 0.0, 0.0, self._support(sim, d, 1.0))
                self._wings(o)
            else:
                self._still(sim, d)
            self._pose(o)
        return self.t >= s.seconds

    def _land(self, sim, d, dt, s: Step) -> bool:
        if self.c.hover is not None:
            p = d.xpos[self.h.root_body]
            self.c.hover.setpoint = np.array([p[0], p[1], ground(sim, p[0], p[1]) + 0.35])
            return self.t > 1.5
        p = d.xpos[self.h.root_body]
        g = ground(sim, p[0], p[1])
        self._root(d, 0.0, 0.0, 0.0, -0.6)
        o = np.zeros(self.n)
        self._wings(o)
        self._pose(o)
        return p[2] <= g + 1.1 * self.stand or self.t > 3.0

    def _spin(self, sim, d, dt, s: Step) -> bool:
        rate = 3.0 if s.turns >= 0 else -3.0
        if self.c.hover is not None:
            self.c.hover.yaw += rate * dt
        elif self.c.drive is None:
            self._root(d, 0.0, 0.0, rate, self._support(sim, d))
            self.phase += TAU * self.cfg["freq"] * dt
            o = self._gait(0.6)
            self._pose(o)
        return self.t >= abs(s.turns) * TAU / 3.0

    def _wave(self, sim, d, dt, s: Step) -> bool:
        k = math.sin(TAU * 1.6 * self.t)
        if self.c.hover is not None:
            p = self.c.hover.setpoint
            base = getattr(self, "_bob", None)
            if base is None:
                self._bob = base = p[2]
            self.c.hover.setpoint = np.array([p[0], p[1], base + 0.35 * k])
            if self.t >= s.seconds:
                self.c.hover.setpoint = np.array([p[0], p[1], base])
                self._bob = None
                return True
            return False
        if self.c.drive is not None:
            return self.t >= s.seconds
        self._still(sim, d)
        o = np.zeros(self.n)
        if self.key == "humanoid":
            self._set(o, "right_shoulder_roll_joint", -1.4)
            self._set(o, "right_shoulder_pitch_joint", -0.4)
            self._set(o, "right_elbow_joint", 0.5 * k)
        elif self.key == "dog":
            self._set(o, "FL_thigh", -0.9)
            self._set(o, "FL_calf", 0.35 * k)
            self._set(o, "RL_thigh", 0.25)
            self._set(o, "RR_thigh", 0.25)
        elif self.key == "fly":
            self._set(o, "coxa_T1_left", 0.6 + 0.4 * k)
            self._set(o, "coxa_T1_right", 0.6 - 0.4 * k)
        self._pose(o)
        return self.t >= s.seconds

    def _jump(self, sim, d, dt, s: Step) -> bool:
        if self.c.hover is not None:            # the drone pops up and settles back
            p = self.c.hover.setpoint
            if self.sub == 0:
                self._base_z = p[2]
                self.c.hover.setpoint = np.array([p[0], p[1], p[2] + 1.0])
                self.sub = 1
            if self.t > 1.2:
                self.c.hover.setpoint = np.array([p[0], p[1], self._base_z])
                self.sub = 0
                return True
            return False
        if self.c.drive is not None:
            return True
        p = d.xpos[self.h.root_body]
        g = ground(sim, p[0], p[1])
        h = self._heading(d)
        o = np.zeros(self.n)
        crouch = {"dog": [("FL_thigh", 0.35), ("FR_thigh", 0.35), ("RL_thigh", 0.35), ("RR_thigh", 0.35),
                          ("FL_calf", -0.5), ("FR_calf", -0.5), ("RL_calf", -0.5), ("RR_calf", -0.5)],
                  "humanoid": [("left_knee_joint", 0.7), ("right_knee_joint", 0.7),
                               ("left_hip_pitch_joint", -0.35), ("right_hip_pitch_joint", -0.35),
                               ("left_ankle_pitch_joint", -0.35), ("right_ankle_pitch_joint", -0.35)],
                  "fly": [(f"femur_{t}_{sd}", -0.3) for t in ("T1", "T2", "T3") for sd in ("left", "right")]}
        pose = crouch.get(self.key, [])
        if self.sub == 0:                                   # crouch
            for n, v in pose:
                self._set(o, n, v)
            self._root(d, 0.0, 0.0, 0.0, self._support(sim, d))
            if self.t > 0.3:
                self.sub, self._t0 = 1, self.t
        elif self.sub == 1:                                 # launch
            for n, v in pose:
                self._set(o, n, -0.6 * v)
            fwd = s.forward
            self._root(d, fwd * math.cos(h), fwd * math.sin(h), 0.0, self.cfg["jump"])
            self.sub = 2
        elif self.sub == 2:                                 # airborne
            for n, v in pose:
                self._set(o, n, -0.3 * v)
            self._root(d, s.forward * math.cos(h), s.forward * math.sin(h), 0.0)
            if (self.t - self._t0 > 0.25 and p[2] <= g + 1.05 * self.stand) or self.t - self._t0 > 1.4:
                self.sub, self._t0 = 3, self.t
        else:                                               # land and absorb
            for n, v in pose:
                self._set(o, n, 0.6 * v)
            self._root(d, 0.0, 0.0, 0.0, self._support(sim, d))
            if self.t - self._t0 > 0.35:
                self.sub = 0
                self._jumps = getattr(self, "_jumps", 0) + 1
                if self._jumps >= s.count:
                    self._jumps = 0
                    self._pose(np.zeros(self.n))
                    return True
                self.t = 0.0
        self._pose(o)
        return False

    def _grab(self, sim, d, dt, s: Step) -> bool:
        perf = sim.performer
        apple = d.xpos[sim.world.objects["apple"]]
        here = d.xpos[self.h.root_body]
        near = float(np.hypot(*(apple[:2] - here[:2]))) < 1.1 and abs(float(apple[2] - here[2])) < 1.6
        if perf.carrier is None and near:
            perf.pick_up(self.key)
            self.carry_pose = True
        elif perf.carrier != self.key:
            self.ok = False
            self.note = "couldn't reach the apple"
        return True

    def _drop(self, sim, d, dt, s: Step) -> bool:
        perf = sim.performer
        if perf.carrier == self.key:
            prev = self.steps[self.i - 1] if self.i > 0 else None
            if prev is not None and prev.kind == "go":
                tgt = prev.target
                where = (f"where the {self.h.spec.label.lower()} started" if tgt == "start" else
                         f"the {sim.world.bodies[tgt[1]].spec.label.lower()}" if isinstance(tgt, tuple) else "the target")
                perf.release(dest=self._resolve(sim, d, tgt), where=where)
            else:
                perf.release()
        self.carry_pose = False
        return True

    def _face(self, sim, d, dt, s: Step) -> bool:
        goal = self._resolve(sim, d, s.target)
        p = d.xpos[self.h.root_body]
        err = _wrap(math.atan2(goal[1] - p[1], goal[0] - p[0]) - self._heading(d))
        if self.c.hover is not None:
            self.c.hover.yaw += float(np.clip(2.0 * err, -2.0, 2.0)) * dt
        elif self.c.drive is None:
            rate = float(np.clip(3.0 * err, -2.5, 2.5))
            self._root(d, 0.0, 0.0, rate, self._support(sim, d))
            self.phase += TAU * self.cfg["freq"] * dt
            self._pose(self._gait(min(0.6, abs(rate) / 2.5)))
        return abs(err) < 0.12 or self.t > 4.0

    # pose name -> (actuator offsets, height as a share of standing, nose-up pitch in rad)
    POSES = {
        "dog": {
            "sit": ([("RL_thigh", 0.9), ("RR_thigh", 0.9), ("RL_calf", -0.7), ("RR_calf", -0.7)], 0.8, 0.45),
            "lie": ([(f"{l}_thigh", 0.6) for l in ("FL", "FR", "RL", "RR")] +
                    [(f"{l}_calf", -0.9) for l in ("FL", "FR", "RL", "RR")], 0.5, 0.0),
            "bow": ([("FL_thigh", 0.6), ("FR_thigh", 0.6), ("FL_calf", -0.6), ("FR_calf", -0.6)], 0.85, -0.3),
            "crouch": ([(f"{l}_thigh", 0.35) for l in ("FL", "FR", "RL", "RR")] +
                       [(f"{l}_calf", -0.5) for l in ("FL", "FR", "RL", "RR")], 0.75, 0.0),
            "tall": ([(f"{l}_thigh", -0.2) for l in ("FL", "FR", "RL", "RR")] +
                     [(f"{l}_calf", 0.25) for l in ("FL", "FR", "RL", "RR")], 1.08, 0.0),
        },
        "humanoid": {
            "sit": ([(f"{sd}_hip_pitch_joint", -1.1) for sd in ("left", "right")] +
                    [(f"{sd}_knee_joint", 1.3) for sd in ("left", "right")] +
                    [(f"{sd}_ankle_pitch_joint", -0.4) for sd in ("left", "right")], 0.68, 0.0),
            "crouch": ([(f"{sd}_hip_pitch_joint", -0.6) for sd in ("left", "right")] +
                       [(f"{sd}_knee_joint", 0.9) for sd in ("left", "right")] +
                       [(f"{sd}_ankle_pitch_joint", -0.4) for sd in ("left", "right")], 0.82, 0.0),
            "bow": ([(f"{sd}_hip_pitch_joint", -0.5) for sd in ("left", "right")] +
                    [(f"{sd}_shoulder_pitch_joint", 0.3) for sd in ("left", "right")], 0.97, -0.35),
            "lie": ([(f"{sd}_knee_joint", 1.3) for sd in ("left", "right")] +
                    [(f"{sd}_hip_pitch_joint", -1.1) for sd in ("left", "right")], 0.6, 0.0),
            "tall": ([(f"{sd}_shoulder_roll_joint", v) for sd, v in (("left", 1.2), ("right", -1.2))], 1.0, 0.0),
        },
        "fly": {
            "crouch": ([(f"femur_{t}_{sd}", -0.3) for t in ("T1", "T2", "T3") for sd in ("left", "right")], 0.75, 0.0),
            "lie": ([(f"femur_{t}_{sd}", -0.5) for t in ("T1", "T2", "T3") for sd in ("left", "right")], 0.55, 0.0),
            "sit": ([(f"femur_T3_{sd}", -0.5) for sd in ("left", "right")], 0.8, 0.3),
            "bow": ([(f"femur_T1_{sd}", -0.5) for sd in ("left", "right")], 0.85, -0.3),
            "tall": ([(f"femur_{t}_{sd}", 0.25) for t in ("T1", "T2", "T3") for sd in ("left", "right")], 1.1, 0.0),
        },
    }

    def _pose_step(self, sim, d, dt, s: Step) -> bool:
        if self.c.hover is not None:             # the drone: sit/lie lands it, others dip
            p = self.c.hover.setpoint
            if s.pose in ("sit", "lie"):
                self.c.hover.setpoint = np.array([p[0], p[1], ground(sim, p[0], p[1]) + 0.3])
            elif self.sub == 0:
                self._base_z, self.sub = p[2], 1
                self.c.hover.setpoint = np.array([p[0], p[1], p[2] - 0.4 if s.pose in ("bow", "crouch") else p[2] + 0.6])
            if self.t >= max(s.seconds, 1.5):
                if s.pose not in ("sit", "lie") and self.sub == 1:
                    self.c.hover.setpoint = np.array([p[0], p[1], self._base_z])
                return True
            return False
        if self.c.drive is not None:
            return True
        offs, hf, pitch = self.POSES.get(self.key, {}).get(s.pose, ([], 1.0, 0.0))
        ramp = min(1.0, self.t / 0.6)
        o = np.zeros(self.n)
        for n, v in offs:
            self._set(o, n, v * ramp)
        p = d.xpos[self.h.root_body]
        g = ground(sim, p[0], p[1])
        z_target = g + self.stand * (1.0 + (hf - 1.0) * ramp)
        self._root(d, 0.0, 0.0, 0.0, float(np.clip(3.0 * (z_target - p[2]), -1.0, 1.0)), pitch * ramp)
        self._pose(o)
        return self.t >= max(s.seconds, 1.0)

    # -- main -------------------------------------------------------------------------------
    def update(self, sim, d, dt: float) -> None:
        if self.c.mode != "hold":
            self.finish(ok=False, note="taken over by hand")
            return
        if self.t == 0.0:
            self.anchor = d.xpos[self.h.root_body].copy()
        self.t += dt
        self.clock += dt
        s = self.step
        if getattr(self, "_pose_step" if s.kind == "pose" else f"_{s.kind}")(sim, d, dt, s):
            self.i += 1
            self.t = 0.0
            self.sub = 0
            if self.i >= len(self.steps):
                self.finish()
        p = d.xpos[self.h.root_body][:2]
        self.dist += float(np.hypot(*(p - self.last)))
        self.last = p.copy()

    def finish(self, ok: bool = True, note: str = "") -> None:
        self.done = True
        self.ok = self.ok and ok
        self.note = self.note or note
        self.c.offset[:] = 0
        self.carry_pose = False
        if self.c.drive is not None:
            self.c.drive.target = None


class Performer:
    """One run at a time: a chosen option's per-body scripts."""

    def __init__(self, sim):
        self.sim = sim
        self.actors: dict[str, Actor] = {}
        self.run: dict | None = None
        self.carrier: str | None = None
        self.delivered: dict | None = None
        m = sim.m
        apple = sim.world.objects["apple"]
        self._apple_geoms = np.flatnonzero(m.geom_bodyid == apple)
        self._apple_contact = (m.geom_contype[self._apple_geoms].copy(), m.geom_conaffinity[self._apple_geoms].copy())

    def start(self, run_id: str, option: dict, scripts: dict[str, list[Step]]) -> None:
        sim = self.sim
        with sim.lock:
            self._clear()
            for key, steps in scripts.items():
                if key not in sim.world.bodies or not steps:
                    continue
                sim.controllers[key].set_mode("hold")
                self.actors[key] = Actor(sim, key, steps)
            self.delivered = None
            self.run = {"id": run_id, "option": option["id"], "title": option["title"],
                        "state": "running", "t0": float(sim.d.time), "elapsed": 0.0, "result": None}

    def stop(self, reason: str = "stopped") -> None:
        with self.sim.lock:
            if self.run and self.run["state"] == "running":
                self.run["state"] = "stopped"
                self.run["result"] = {"ok": False, "summary": f"Stopped ({reason}).", "seconds": self.run["elapsed"]}
            self._clear()

    def _clear(self) -> None:
        for a in self.actors.values():
            if not a.done:
                a.finish(ok=False)
        self.actors = {}
        if self.carrier is not None:
            self.release()

    def pick_up(self, key: str) -> None:
        # A carried apple must not collide with its carrier (it is held at a fixed point).
        self.carrier = key
        self.sim.m.geom_contype[self._apple_geoms] = 0
        self.sim.m.geom_conaffinity[self._apple_geoms] = 0

    def release(self, dest=None, where: str = "") -> None:
        if dest is not None:
            apple = self.sim.d.xpos[self.sim.world.objects["apple"]]
            self.delivered = {"gap": float(np.hypot(*(apple[:2] - np.asarray(dest)[:2]))), "where": where}
        self.carrier = None
        self.sim.m.geom_contype[self._apple_geoms] = self._apple_contact[0]
        self.sim.m.geom_conaffinity[self._apple_geoms] = self._apple_contact[1]

    def apply(self, d, dt: float) -> None:
        if not self.actors:
            return
        sim = self.sim
        for a in self.actors.values():
            if not a.done:
                a.update(sim, d, dt)
        if self.carrier is not None:
            a = self.actors.get(self.carrier)
            if a is None:
                self.carrier = None
            else:
                h = a.h
                R = d.xmat[h.root_body].reshape(3, 3)
                q, v = sim._apple_dofs()
                d.qpos[q:q + 3] = d.xpos[h.root_body] + R @ np.array(a.cfg["carry"])
                d.qvel[v:v + 6] = 0
        run = self.run
        run["elapsed"] = round(float(d.time) - run["t0"], 2)
        if all(a.done for a in self.actors.values()):
            self._finish_run()
        elif run["elapsed"] > TIMEOUT:
            for a in self.actors.values():
                if not a.done:
                    a.finish(ok=False, note="ran out of time")
            self._finish_run()

    def _finish_run(self) -> None:
        run = self.run
        if self.carrier is not None:
            self.release()
        ok = all(a.ok for a in self.actors.values())
        parts = [f"Done in {run['elapsed']:.1f} s." if ok else f"Finished in {run['elapsed']:.1f} s with a problem."]
        moved = [(a.h.spec.label, a.dist) for a in self.actors.values() if a.dist > 0.3]
        if moved:
            parts.append(" ".join(f"{label} covered {dist:.1f} m." for label, dist in moved))
        if self.delivered:
            parts.append(f"Apple delivered {self.delivered['gap']:.1f} m from {self.delivered['where']}.")
        notes = [f"{a.h.spec.label}: {a.note}." for a in self.actors.values() if a.note]
        parts += notes
        run["state"] = "done"
        run["result"] = {"ok": ok, "summary": " ".join(parts), "seconds": run["elapsed"],
                         "distance": {k: round(a.dist, 2) for k, a in self.actors.items()}}
        self.actors = {}

    def status(self) -> dict | None:
        run = self.run
        if run is None:
            return None
        bodies = {k: {"label": a.step.label, "index": min(a.i + 1, len(a.steps)), "of": len(a.steps),
                      "done": a.done} for k, a in self.actors.items()}
        return {k: v for k, v in run.items() if k != "t0"} | {"bodies": bodies, "carrier": self.carrier}
