"""Chat planner: a typed goal -> a short reasoning trace and three or four ways to do it.

Rule-based. It reads the live scene (where each body and the apple are, which way the
bodies face, what lies between them and the target), works out distances, headings and
who can do what, and turns each option into per-body step scripts for the Performer.
"""
from __future__ import annotations

import logging
import math
import re
import uuid
import zlib
from dataclasses import dataclass

import numpy as np

from . import language, prompt
from .performer import BODY, Step
from .sim import Simulation

INTENTS = [  # first match wins
    ("stop", ["stop", "freeze", "halt", "cancel", "abort"]),
    ("reset", ["reset", "restart", "start over"]),
    ("relax", ["relax", "go limp", "power off", "turn off", "sleep"]),
    ("fetch", ["fetch", "bring", "get the apple", "get me", "grab", "pick up", "retrieve", "carry"]),
    ("find", ["find", "search for", "search", "look for", "locate", "where is", "where's"]),
    ("jump", ["jump", "jumps", "jumping", "hop", "leap"]),
    ("trick", ["dance", "spin", "trick", "tricks", "show off", "twirl", "celebrate", "play"]),
    ("greet", ["wave", "greet", "hello", "hi", "say hi", "say hello"]),
    ("follow", ["follow", "chase", "stay with", "come with"]),
    ("patrol", ["patrol", "guard", "keep watch", "circle"]),
    ("race", ["race", "faster", "fast", "run", "sprint", "hurry", "quick", "quickly", "speed up"]),
    ("explore", ["explore", "wander", "look around", "roam", "babble", "discover"]),
    ("come", ["come here", "come back", "come to me", "come"]),
    ("go", ["go to", "walk to", "fly to", "move to", "head to", "drive to", "go", "walk", "move", "fly", "drive"]),
    ("stand", ["stand", "stay", "hold", "hover", "balance", "wait"]),
]

GOALS = {
    "fetch": "bring the apple back", "find": "find the apple", "jump": "jump",
    "trick": "do a trick", "greet": "say hello", "follow": "follow a partner",
    "patrol": "patrol the area", "race": "move faster", "explore": "explore",
    "come": "come to you", "go": "go somewhere",
}
BASE = {"dog": 0.9, "humanoid": 0.8, "drone": 0.88, "fly": 0.74, "car": 0.86}
PREFER = {
    "fetch": ["dog", "humanoid", "drone", "fly"],
    "find": ["drone", "dog", "humanoid", "fly"],
    "jump": ["dog", "humanoid", "fly"],
    "trick": ["dog", "humanoid", "drone", "fly"],
    "greet": ["humanoid", "dog", "drone", "fly"],
    "race": ["dog", "humanoid", "fly", "car"],
    "go": ["dog", "humanoid", "drone", "fly", "car"],
    "explore": ["dog", "humanoid", "drone", "fly"],
    "patrol": ["dog", "drone", "humanoid", "fly"],
}

PLANS: dict[str, dict] = {}
log = logging.getLogger("studio.planner")


# ---------------------------------------------------------------------------- scene
@dataclass
class Body:
    key: str
    label: str
    kind: str
    pos: np.ndarray
    heading: float


class Scene:
    def __init__(self, sim: Simulation, cam: tuple[float, float] | None):
        self.sim = sim
        with sim.lock:
            d = sim.d
            self.bodies = {}
            for k, h in sim.world.bodies.items():
                R = d.xmat[h.root_body].reshape(3, 3)
                self.bodies[k] = Body(k, h.spec.label, h.spec.kind, d.xpos[h.root_body].copy(),
                                      math.atan2(R[1, 0], R[0, 0]))
            self.apple = d.xpos[sim.world.objects["apple"]].copy()
        self.carrier = sim.performer.carrier
        self.map = sim.world.map
        self.cam = cam
        self.spot = sim.apple_spot

    def present(self, order: list[str]) -> list[str]:
        return [k for k in order if k in self.bodies]

    def dist(self, k: str, p) -> float:
        return float(np.hypot(*(np.asarray(p)[:2] - self.bodies[k].pos[:2])))

    def bearing(self, k: str, p) -> str:
        b = self.bodies[k]
        to = np.asarray(p)[:2] - b.pos[:2]
        err = math.degrees((math.atan2(to[1], to[0]) - b.heading + math.pi) % (2 * math.pi) - math.pi)
        a = abs(err)
        side = "left" if err > 0 else "right"
        if a < 20:
            return "straight ahead"
        if a > 150:
            return "behind it"
        return f"{a:.0f}° to its {side}"

    def crosses_water(self, a, b) -> bool:
        if not self.map or not self.map.water:
            return False
        t = np.linspace(0, 1, 40)
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t
        return any(bool(w.contains(x, y).any()) for w in self.map.water)


def _has(t: str, w: str) -> bool:
    return re.search(rf"\b{re.escape(w)}\b", t) is not None


FLY_BODY = re.compile(r"\b(the|a|my) fly\b|\bfly\s*,|\binsect\b|\bbug\b")
FLY_VERB = re.compile(r"\bfly\s+(to|over|up|around|high|away|back|down|in|across|into|toward|towards|off|ahead)\b")


def _named(t: str, present: list[str]) -> list[str]:
    named = [k for k in present if any(_has(t, w) for w in prompt.BODY_WORDS.get(k, []))]
    if "fly" in named and FLY_VERB.search(t) and not FLY_BODY.search(t):
        named.remove("fly")
    # "robot dog" names the dog, not the humanoid
    if "humanoid" in named and len(named) > 1 and not any(_has(t, w) for w in ("humanoid", "human", "g1", "person")):
        named.remove("humanoid")
    # word order matters for "X follow Y"
    return sorted(named, key=lambda k: min(m.start() for w in prompt.BODY_WORDS[k]
                                           for m in re.finditer(rf"\b{re.escape(w)}\b", t)))


def _intent(t: str) -> str | None:
    return next((i for i, words in INTENTS if any(_has(t, w) for w in words)), None)


# ---------------------------------------------------------------------------- scripts
def _fetch_steps(sc: Scene, k: str, speed: float = 1.0, home=None) -> list[Step]:
    back = home if home is not None else "start"
    back_label = "Carry it back" if home is None else "Bring it over"
    d = sc.dist(k, sc.apple)
    if sc.bodies[k].kind == "aerial":
        return [Step("go", "Fly over the apple", "apple", speed, height=1.4),
                Step("go", "Drop down to it", "apple", 0.5, height=0.32),
                Step("grab", "Pick it up"),
                Step("go", "Lift off", "here", 0.6, height=1.3),
                Step("go", "Fly back" if home is None else "Fly it over", back, speed, height=1.3),
                Step("go", "Lower it", back, 0.5, height=0.45),
                Step("drop", "Let go")]
    return [Step("go", f"Walk to the apple ({d:.1f} m)", "apple", speed),
            Step("grab", "Pick it up"),
            Step("go", back_label, back, speed, radius=0.7 if home is not None else None),
            Step("drop", "Put it down")]


def _forward_point(sc: Scene, k: str, metres: float) -> list[float]:
    b = sc.bodies[k]
    return [b.pos[0] + metres * math.cos(b.heading), b.pos[1] + metres * math.sin(b.heading), 0.0]


def _around(center, radius: float, n: int, start: float = 0.0) -> list[list[float]]:
    return [[center[0] + radius * math.cos(start + 2 * math.pi * i / n),
             center[1] + radius * math.sin(start + 2 * math.pi * i / n), 0.0] for i in range(n)]


def _wander(sc: Scene, k: str, n: int, radius: float, seed: int) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    p = sc.bodies[k].pos
    out = []
    for _ in range(n):
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.0) * radius
        out.append([p[0] + r * math.cos(a), p[1] + r * math.sin(a), 0.0])
    return out


def _eta(sc: Scene, scripts: dict[str, list[Step]]) -> float:
    """Rough time for the longest script: travel at cruise speed plus fixed costs per action."""
    worst = 0.0
    for k, steps in scripts.items():
        b = sc.bodies[k]
        cfg = BODY.get(k, BODY["dog"])
        pos, t, start = b.pos[:2].copy(), 0.0, b.pos[:2].copy()
        for s in steps:
            if s.kind in ("go", "follow"):
                if s.target == "apple":
                    p = sc.apple[:2]
                elif s.target == "here":
                    p = pos
                elif s.target == "start":
                    p = start
                elif isinstance(s.target, tuple):
                    p = sc.bodies[s.target[1]].pos[:2]
                else:
                    p = np.asarray(s.target, float)[:2]
                dd = float(np.hypot(*(p - pos)))
                t += dd / (cfg["speed"] * s.speed) + (0.8 if b.kind == "legged" else 0.5)
                pos = p.copy()
                if s.kind == "follow":
                    t = max(t, s.seconds)
            elif s.kind in ("wait", "wave", "pose"):
                t += s.seconds
            elif s.kind == "jump":
                t += 1.3 * s.count
            elif s.kind == "spin":
                t += abs(s.turns) * 2.1
            else:
                t += 0.4
        worst = max(worst, t)
    return round(worst, 1)


def _confidence(sc: Scene, title: str, keys: list[str], far: float, team: bool) -> float:
    base = min(BASE.get(k, 0.75) for k in keys)
    c = base - 0.012 * max(0.0, far - 3.0) + (0.04 if team else 0.0)
    c += ((zlib.crc32(title.encode()) % 100) / 100 - 0.5) * 0.04
    return round(float(np.clip(c, 0.55, 0.97)), 2)


def _option(sc: Scene, title: str, summary: str, scripts: dict[str, list[Step]], tag: str = "",
            far: float = 0.0, team: bool = False) -> dict:
    keys = list(scripts)
    return {"title": title, "summary": summary, "tag": tag, "bodies": keys,
            "steps": [f"{sc.bodies[k].label}: {s.label}" if len(keys) > 1 else s.label
                      for k in keys for s in scripts[k]][:7],
            "eta": _eta(sc, scripts), "confidence": _confidence(sc, title, keys, far, team),
            "_scripts": scripts}


# ---------------------------------------------------------------------------- intents
def _plan_fetch(sc: Scene, who: list[str]) -> list[dict]:
    if sc.spot == "" or "apple" not in sc.sim.world.objects:
        return []
    fetchers = who or sc.present(PREFER["fetch"])
    opts = []
    for k in fetchers[:2]:
        b = sc.bodies[k]
        how = "flies over, lands on it and airlifts it back" if b.kind == "aerial" else \
              "walks over, picks it up and carries it back"
        opts.append(_option(sc, f"The {b.label.lower()} fetches it", f"The {b.label.lower()} {how}.",
                            {k: _fetch_steps(sc, k)}, far=sc.dist(k, sc.apple)))
    ground_fetch = next((k for k in fetchers if sc.bodies[k].kind == "legged"), None)
    if "drone" in sc.bodies and ground_fetch and (not who or "drone" in who or len(who) == 1):
        opts.append(_option(
            sc, f"Drone spots, {sc.bodies[ground_fetch].label.lower()} retrieves",
            f"The drone climbs over the apple and hovers there as a marker while the "
            f"{sc.bodies[ground_fetch].label.lower()} walks in and brings it back.",
            {"drone": [Step("go", "Fly up over the apple", "apple", 1.0, height=1.8),
                       Step("wait", "Hover over it as a marker", seconds=6.0)],
             ground_fetch: [Step("wait", "Wait for the drone's view", seconds=1.5)] + _fetch_steps(sc, ground_fetch)},
            tag="Team", far=sc.dist(ground_fetch, sc.apple), team=True))
    if "dog" in sc.bodies and "humanoid" in sc.bodies and (not who or set(who) <= {"dog", "humanoid"}):
        opts.append(_option(
            sc, "Dog fetches, hands it to the humanoid",
            "The dog runs for the apple and delivers it to the humanoid, who waves it in.",
            {"dog": _fetch_steps(sc, "dog", 1.1, home=("body", "humanoid")),
             "humanoid": [Step("wait", "Watch the dog", seconds=2.0), Step("wave", "Wave the dog over", seconds=2.5)]},
            tag="Team", far=sc.dist("dog", sc.apple), team=True))
    if len(opts) < 3 and fetchers:
        k = fetchers[0]
        lab = sc.bodies[k].label.lower()
        opts.append(_option(sc, f"Quick dash by the {lab}", f"Same route at full speed: faster, a little less steady.",
                            {k: _fetch_steps(sc, k, 1.6)}, far=sc.dist(k, sc.apple) + 3))
        if len(opts) < 3:
            opts.append(_option(sc, f"Careful approach by the {lab}", "Slow and steady, so nothing gets knocked over.",
                                {k: _fetch_steps(sc, k, 0.6)}, far=max(0.0, sc.dist(k, sc.apple) - 2)))
    return opts


def _plan_find(sc: Scene, who: list[str]) -> list[dict]:
    a = sc.apple
    opts = []
    seekers = who or sc.present(PREFER["find"])
    if "drone" in seekers:
        p = sc.bodies["drone"].pos
        mid = (np.asarray(p[:2]) + a[:2]) / 2
        n = np.array([-(a[1] - p[1]), a[0] - p[0]])
        n = n / (np.linalg.norm(n) + 1e-9) * 2.0
        opts.append(_option(sc, "Aerial sweep by the drone",
                            "The drone climbs, sweeps the area from above and marks the apple by hovering over it.",
                            {"drone": [Step("go", "Climb and scan", [*(mid + n), 0.0], 1.0, height=2.6),
                                       Step("go", "Sweep across", [*(mid - n), 0.0], 1.0, height=2.6),
                                       Step("go", "Hover over the apple", "apple", 0.8, height=1.1),
                                       Step("wave", "Bob to mark it", seconds=2.0)]},
                            tag="Overview", far=sc.dist("drone", a)))
    for k in [k for k in seekers if sc.bodies[k].kind == "legged"][:2]:
        b = sc.bodies[k]
        to = a[:2] - b.pos[:2]
        side = np.array([-to[1], to[0]]) / (np.linalg.norm(to) + 1e-9)
        z1 = b.pos[:2] + to * 0.35 + side * 1.2
        z2 = b.pos[:2] + to * 0.7 - side * 1.2
        lab = b.label.lower()
        opts.append(_option(sc, f"Zig-zag search by the {lab}",
                            f"The {lab} sweeps left and right toward the most likely spot, then closes in.",
                            {k: [Step("go", "Search left", [*z1, 0.0], 1.0, radius=0.5),
                                 Step("go", "Search right", [*z2, 0.0], 1.0, radius=0.5),
                                 Step("go", "Close in on the apple", "apple", 0.8, radius=0.6),
                                 Step("wave", "Point it out", seconds=1.6)]},
                            far=sc.dist(k, a) + 2))
    legged = [k for k in sc.present(PREFER["find"]) if sc.bodies[k].kind == "legged"]
    if len(legged) >= 2 and not who:
        ring = _around(a, 2.2, len(legged), start=0.6)
        closest = min(legged, key=lambda k: sc.dist(k, a))
        scripts = {k: [Step("go", "Spread out", ring[i], 1.0, radius=0.5)] for i, k in enumerate(legged)}
        scripts[closest] += [Step("go", "Move in on the apple", "apple", 0.8, radius=0.6),
                             Step("wave", "Call the others", seconds=1.6)]
        opts.append(_option(sc, "Everyone spreads out", "All walking bodies fan out around the area; "
                            "whoever is nearest closes in.", scripts, tag="Team", far=sc.dist(closest, a), team=True))
    if "humanoid" in sc.bodies and (not who or "humanoid" in who) and len(opts) < 4:
        opts.append(_option(sc, "Humanoid looks around", "The humanoid turns on the spot to scan, then walks to the apple.",
                            {"humanoid": [Step("spin", "Turn and look around", turns=1.0),
                                          Step("go", "Walk to the apple", "apple", 1.0, radius=0.7),
                                          Step("wave", "Point it out", seconds=1.6)]},
                            far=sc.dist("humanoid", a)))
    return opts


def _plan_jump(sc: Scene, who: list[str]) -> list[dict]:
    jumpers = [k for k in (who or sc.present(PREFER["jump"])) if sc.bodies[k].kind == "legged"]
    if not jumpers:
        return []
    k = jumpers[0]
    lab = sc.bodies[k].label.lower()
    ahead = _forward_point(sc, k, 1.6)
    opts = [
        _option(sc, "Spring straight up", f"The {lab} crouches, loads its legs and springs up in place.",
                {k: [Step("jump", "Crouch and spring", count=1)]}),
        _option(sc, "Running leap", f"A short run-up, then a forward leap.",
                {k: [Step("go", "Run-up", ahead, 1.4, radius=0.3), Step("jump", "Leap forward", forward=1.2)]},
                far=4.0),
        _option(sc, "Three quick hops", f"Three short hops in a row, landing softly each time.",
                {k: [Step("jump", "Hop ×3", count=3)]}, far=3.5),
        _option(sc, "Spin jump", f"Half a turn on the spot, then a jump.",
                {k: [Step("spin", "Half turn", turns=0.5), Step("jump", "Jump")]}, far=5.0),
    ]
    if len(jumpers) > 1 and not who:
        opts[-1] = _option(sc, "Everyone jumps together", "All walking bodies jump at the same moment.",
                           {j: [Step("jump", "Jump together")] for j in jumpers}, tag="Team", team=True)
    return opts


def _plan_trick(sc: Scene, who: list[str]) -> list[dict]:
    bodies = who or sc.present(PREFER["trick"])
    opts = []
    for k in bodies[:2]:
        b = sc.bodies[k]
        if b.kind == "aerial":
            loop = _around(b.pos, 1.6, 6)
            opts.append(_option(sc, "Drone flies a loop", "A smooth circle in the air, then a bow.",
                                {k: [Step("go", "Fly a loop", p, 1.2, height=1.6) for p in loop + [loop[0]]]
                                 + [Step("wave", "Take a bow", seconds=1.5)]}))
        else:
            opts.append(_option(sc, f"The {b.label.lower()} spins twice", "Two full turns on the spot.",
                                {k: [Step("spin", "Spin twice", turns=2.0)]}))
    if "humanoid" in bodies:
        opts.append(_option(sc, "Wave and twirl", "The humanoid waves, then turns all the way round.",
                            {"humanoid": [Step("wave", "Wave", seconds=2.0), Step("spin", "Twirl", turns=1.0)]}))
    every = sc.present(PREFER["trick"])
    if len(every) > 1 and not who:
        opts.append(_option(sc, "Everyone together", "A little routine: all spin, then all wave.",
                            {k: [Step("spin", "Spin", turns=1.0), Step("wave", "Wave", seconds=2.0)] for k in every},
                            tag="Team", team=True))
    if len(opts) < 3 and bodies:
        k = bodies[0]
        opts.append(_option(sc, "Jump and spin", "A jump, then a turn.",
                            {k: [Step("jump", "Jump"), Step("spin", "Spin", turns=1.0)]}))
    return opts[:4]


def _plan_greet(sc: Scene, who: list[str]) -> list[dict]:
    bodies = who or sc.present(PREFER["greet"])
    words = {"humanoid": ("The humanoid waves", "Raises its right arm and waves."),
             "dog": ("The dog gives a paw", "Lifts a front paw and waves it."),
             "drone": ("The drone nods", "Bobs up and down in the air."),
             "fly": ("The fly waves its legs", "Waves its front legs.")}
    opts = [_option(sc, *words[k], {k: [Step("wave", words[k][0], seconds=3.0)]}) for k in bodies if k in words][:3]
    every = [k for k in sc.present(PREFER["greet"]) if k in words]
    if len(every) > 1:
        opts.append(_option(sc, "Everyone says hello", "All bodies wave at once.",
                            {k: [Step("wave", "Wave", seconds=3.0)] for k in every}, tag="Team", team=True))
    return opts


def _plan_follow(sc: Scene, who: list[str]) -> list[dict]:
    legged = [k for k in sc.present(["humanoid", "dog", "fly"])]
    if len(who) >= 2:
        follower, leader = who[0], who[1]
    elif len(who) == 1:
        follower = who[0]
        leader = next((k for k in ("humanoid", "dog", "fly") if k in sc.bodies and k != follower), None)
    else:
        follower, leader = ("dog", "humanoid") if {"dog", "humanoid"} <= set(sc.bodies) else (None, None)
    if follower is None or leader is None:
        return []
    route = _wander(sc, leader, 3, 3.0, seed=7) if sc.bodies[leader].kind != "aerial" else _around(sc.bodies[leader].pos, 2.5, 4)
    lead = [Step("go", f"Lead the way ({i + 1}/3)", p, 0.8, radius=0.5, height=1.5) for i, p in enumerate(route[:3])]
    secs = _eta(sc, {leader: lead}) + 2.0
    fl, ll = sc.bodies[follower].label.lower(), sc.bodies[leader].label.lower()
    hgt = 1.8 if sc.bodies[follower].kind == "aerial" else 1.2
    opts = [_option(sc, f"The {fl} follows the {ll}", f"The {ll} walks a short route; the {fl} keeps about a metre behind.",
                    {leader: lead, follower: [Step("follow", f"Follow the {ll}", ("body", leader), 1.2,
                                                    radius=1.1, seconds=secs, height=hgt)]}, team=True)]
    if "drone" in sc.bodies and follower != "drone" and leader != "drone":
        opts.append(_option(sc, f"Drone shadows the {ll} from above", f"The drone stays over the {ll} as it walks.",
                            {leader: lead, "drone": [Step("follow", f"Track the {ll}", ("body", leader), 1.2,
                                                          seconds=secs, height=2.0)]}, tag="Overview", team=True))
    chain = [k for k in legged if k != leader]
    if chain:
        scripts = {leader: lead}
        prev = leader
        for k in chain:
            scripts[k] = [Step("follow", f"Follow the {sc.bodies[prev].label.lower()}", ("body", prev), 1.2,
                               radius=1.0, seconds=secs)]
            prev = k
        if "drone" in sc.bodies and leader != "drone":
            scripts["drone"] = [Step("follow", "Watch from above", ("body", leader), 1.2, seconds=secs, height=2.2)]
        opts.append(_option(sc, "Everyone in a line", f"The whole team falls in behind the {ll}.", scripts,
                            tag="Team", team=True))
    opts.append(_option(sc, f"The {fl} follows at a distance", "Same route, but the follower keeps a 2 m gap.",
                        {leader: lead, follower: [Step("follow", f"Trail the {ll}", ("body", leader), 1.0,
                                                        radius=2.0, seconds=secs, height=hgt)]}, team=True))
    return opts[:4]


def _center(sc: Scene, target: str | None) -> list[float]:
    p = prompt._target_point(sc.sim, target) if target else None
    return [float(x) for x in p] if p is not None else [0.0, 0.0, 0.0]


def _plan_patrol(sc: Scene, who: list[str], target: str | None) -> list[dict]:
    c = _center(sc, target)
    opts = []
    bodies = who or sc.present(PREFER["patrol"])
    for k in bodies[:2]:
        b = sc.bodies[k]
        if b.kind == "aerial":
            ring = _around(c, 4.0, 6)
            opts.append(_option(sc, "High orbit by the drone", "The drone circles the area at 3 m, watching from above.",
                                {k: [Step("go", "Orbit", p, 1.0, height=3.0) for p in ring + [ring[0]]]}, tag="Overview"))
        else:
            ring = _around(c, 2.5, 4)
            opts.append(_option(sc, f"The {b.label.lower()} walks the perimeter", "One full lap around the area.",
                                {k: [Step("go", f"Corner {i + 1}", p, 1.0, radius=0.5) for i, p in enumerate(ring + [ring[0]])]},
                                far=10.0))
    legged = [k for k in bodies if sc.bodies[k].kind == "legged"]
    if len(legged) >= 1 and "drone" in sc.bodies:
        ring = _around(c, 2.5, 4)
        k = legged[0]
        opts.append(_option(sc, f"{sc.bodies[k].label} on the ground, drone above", "Two layers: one walks the lap, "
                            "the drone covers the opposite side from the air.",
                            {k: [Step("go", f"Corner {i + 1}", p, 1.0, radius=0.5) for i, p in enumerate(ring)],
                             "drone": [Step("go", "Cover the far side", p, 1.0, height=2.5) for p in ring[2:] + ring[:2]]},
                            tag="Team", team=True, far=10.0))
    if legged and len(opts) < 4:
        k = legged[0]
        ring = _around(c, 1.5, 4)
        opts.append(_option(sc, "Tight guard close in", "A small, quick loop close to the centre.",
                            {k: [Step("go", f"Point {i + 1}", p, 1.2, radius=0.4) for i, p in enumerate(ring + [ring[0]])]}))
    return opts[:4]


def _plan_race(sc: Scene, who: list[str], target: str | None) -> list[dict]:
    runners = [k for k in (who or sc.present(PREFER["race"])) if sc.bodies[k].kind in ("legged", "vehicle")]
    if not runners:
        return []
    k = runners[0]
    lab = sc.bodies[k].label.lower()
    goal = _center(sc, target) if target else _forward_point(sc, k, 6.0)
    where = f"to the {target}" if target else "6 m ahead"
    opts = [
        _option(sc, "Steady pace", f"The {lab} goes {where} at its normal pace.", {k: [Step("go", "Walk", goal, 1.0)]}),
        _option(sc, "Fast trot" if k == "dog" else "Quick march", f"Longer, quicker strides {where}.",
                {k: [Step("go", "Speed up", goal, 1.5)]}, far=5.0),
        _option(sc, "Full sprint", f"As fast as the gait allows {where}; less margin for balance.",
                {k: [Step("go", "Sprint", goal, 2.0)]}, far=8.0),
    ]
    others = [r for r in sc.present(PREFER["race"]) if sc.bodies[r].kind == "legged" and r != k]
    if others and not who:
        lanes = {r: [Step("go", "Race", [goal[0], goal[1] + 0.8 * (i + 1), 0.0], 1.6)] for i, r in enumerate(others)}
        opts.append(_option(sc, "Race everyone", f"All walking bodies race {where}.",
                            {k: [Step("go", "Race", goal, 1.6)], **lanes}, tag="Team", team=True, far=6.0))
    return opts


def _plan_go(sc: Scene, who: list[str], target: str | None, point=None) -> list[dict]:
    goal = point or (_center(sc, target) if target else None)
    movers = who or sc.present(PREFER["go"])
    movers = [k for k in movers if k != "car" or "car" in who]
    if not movers:
        return []
    if goal is None:
        k = movers[0]
        goal = _forward_point(sc, k, 4.0)
        where = "4 m ahead"
    else:
        where = f"to the {target}" if target else "to you"
    lead = min(movers, key=lambda k: sc.dist(k, goal))
    lab = sc.bodies[lead].label.lower()
    air = sc.bodies[lead].kind == "aerial"
    opts = [_option(sc, f"The {lab} {'flies' if air else 'walks'} there", f"Straight line {where}.",
                    {lead: [Step("go", f"{'Fly' if air else 'Walk'} {where}", goal, 1.0, height=1.5)]},
                    far=sc.dist(lead, goal))]
    if len(movers) > 1 or not who:
        group = movers if who else sc.present(PREFER["go"])
        group = [k for k in group if k != "car"]
        if len(group) > 1:
            ring = _around(goal, 1.2, len(group), start=0.3)
            opts.append(_option(sc, "Everyone goes together", f"The whole team heads {where} and gathers in a circle.",
                                {k: [Step("go", "Go together", ring[i], 1.0, radius=0.5, height=1.5)]
                                 for i, k in enumerate(group)}, tag="Team", team=True,
                                far=max(sc.dist(k, goal) for k in group)))
    if "drone" in sc.bodies and not air:
        opts.append(_option(sc, "Drone checks the way first", f"The drone flies ahead to look; the {lab} follows its path.",
                            {"drone": [Step("go", "Scout ahead", goal, 1.2, height=2.5), Step("wait", "Hold position", seconds=3.0)],
                             lead: [Step("wait", "Wait for the all-clear", seconds=2.5), Step("go", "Walk there", goal, 1.0)]},
                            tag="Safest", team=True, far=sc.dist(lead, goal)))
    if not air:
        b = sc.bodies[lead]
        to = np.asarray(goal[:2]) - b.pos[:2]
        side = np.array([-to[1], to[0]]) / (np.linalg.norm(to) + 1e-9)
        via = b.pos[:2] + to * 0.5 + side * min(2.5, 0.3 * float(np.linalg.norm(to)) + 0.8)
        opts.append(_option(sc, "Take the wide route", "A curved path that keeps away from obstacles.",
                            {lead: [Step("go", "Swing wide", [*via, 0.0], 1.0, radius=0.6), Step("go", "Arrive", goal, 1.0)]},
                            far=sc.dist(lead, goal) + 1.5))
    return opts[:4]


def _plan_explore(sc: Scene, who: list[str]) -> list[dict]:
    bodies = who or sc.present(PREFER["explore"])
    opts = []
    for i, k in enumerate(bodies[:3]):
        b = sc.bodies[k]
        pts = _wander(sc, k, 4, 4.0 if b.kind == "aerial" else 2.5, seed=11 + i)
        verb = {"dog": "sniffs around", "humanoid": "takes a stroll", "drone": "surveys from above",
                "fly": "scurries about"}.get(k, "wanders")
        opts.append(_option(sc, f"The {b.label.lower()} {verb}", "A few random spots nearby, chosen on the way.",
                            {k: [Step("go", f"Spot {j + 1}", p, 0.9, radius=0.5, height=2.0) for j, p in enumerate(pts)]}))
    every = sc.present(PREFER["explore"])
    if len(every) > 1 and not who:
        opts.append(_option(sc, "Everyone explores", "Each body heads off on its own little tour.",
                            {k: [Step("go", f"Spot {j + 1}", p, 0.9, radius=0.5, height=2.0)
                                 for j, p in enumerate(_wander(sc, k, 3, 3.0, seed=31 + i))]
                             for i, k in enumerate(every)}, tag="Team", team=True))
    return opts[:4]


# ---------------------------------------------------------------------------- trace
def _trace(sc: Scene, intent: str, who: list[str], target: str | None, opts: list[dict]) -> list[dict]:
    lines = []
    keys = [k for k in sc.bodies if k != "car" or "car" in who]
    if intent in ("fetch", "find"):
        near = sorted(keys, key=lambda k: sc.dist(k, sc.apple))
        where = f" ({sc.spot})" if sc.spot else ""
        lines.append(("Scene", 1, f"Apple located{where}: " + ", ".join(
            f"{sc.dist(k, sc.apple):.1f} m from the {sc.bodies[k].label.lower()}" for k in near[:3]) + "."))
    else:
        lines.append(("Scene", 1, "Body check: " + ", ".join(
            f"{sc.bodies[k].label.lower()} {'airborne' if sc.bodies[k].pos[2] > 0.6 and sc.bodies[k].kind == 'aerial' else 'ready'}"
            for k in keys[:4]) + "."))
    goal = GOALS.get(intent, intent)
    if target and intent in ("go", "patrol", "race"):
        goal += f" ({target})"
    lines.append(("Goal", -1, f"Goal recognised: {goal}" + (
        f", for the {', '.join(sc.bodies[k].label.lower() for k in who)}." if who else ".")))
    lead = opts[0]["bodies"][0]
    if intent in ("fetch", "find"):
        crosses = sc.crosses_water(sc.bodies[lead].pos, sc.apple)
        lines.append(("Route", 2, f"Heading: the apple is {sc.bearing(lead, sc.apple)} of the "
                      f"{sc.bodies[lead].label.lower()}; " + ("the straight line crosses water, so walkers must go round."
                                                             if crosses else "the ground between is clear.")))
    elif intent in ("go", "race", "patrol", "come") and opts:
        lines.append(("Route", 2, f"Route: {opts[0]['steps'][-1].lower()} for the "
                      f"{sc.bodies[lead].label.lower()}, about {opts[0]['eta']:.0f} s at its pace."))
    else:
        lines.append(("Route", 2, f"Balance and space check: room to move around the "
                      f"{sc.bodies[lead].label.lower()}."))
    fastest = min(opts, key=lambda o: o["eta"])
    surest = max(opts, key=lambda o: o["confidence"])
    cmp = f"{fastest['title']} is quickest (~{fastest['eta']:.0f} s)"
    if surest is not fastest:
        cmp += f"; {surest['title'].lower()} is the most reliable"
    lines.append(("Planner", 2, f"Compared {len(opts)} ways to do it: {cmp}."))
    names = sorted({k for o in opts for k in o["bodies"]})
    lines.append(("Motor commands", 3, "Ready to send the commands down to the "
                  + ", ".join(sc.bodies[k].label.lower() for k in names) + ". Pick one."))
    return [{"region": r, "group": g, "text": t} for r, g, t in lines]


# ---------------------------------------------------------------------------- language layer
KINDS = {"go", "follow", "face", "grab", "drop", "jump", "spin", "wave", "pose", "wait", "land"}
POSE_NAMES = {"sit", "lie", "bow", "crouch", "tall"}


def _scene_json(sc: Scene) -> dict:
    sim = sc.sim
    return {
        "map": sc.map.label if sc.map else "",
        "coordinates": "metres; x east, y north; facing_deg 0 = +x, 90 = +y",
        "bodies": {k: {"kind": b.kind, "position": [round(float(x), 2) for x in b.pos],
                       "facing_deg": round(math.degrees(b.heading)),
                       "distance_to_apple_m": round(sc.dist(k, sc.apple), 1)} for k, b in sc.bodies.items()},
        "apple": {"position": [round(float(x), 2) for x in sc.apple], "spot": sc.spot, "carried_by": sc.carrier},
        "apple_spots": list(sim.apple_spots),
        "places": [{"key": p.key, "label": p.label, "x": p.x, "y": p.y} for p in (sc.map.places if sc.map else [])],
        "furniture": [k for k in prompt.FURNITURE if prompt._target_point(sim, k) is not None],
    }


def _num(v, lo: float, hi: float, default):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, x)) if math.isfinite(x) else default


def _target(sc: Scene, t):
    if isinstance(t, str):
        t0 = t.strip().lower()
        if t0 in ("apple", "start", "here"):
            return t0
        key = t0.removeprefix("body:").strip()
        if key in sc.bodies:
            return ("body", key)
        p = prompt._target_point(sc.sim, t0)
        return [float(p[0]), float(p[1]), float(p[2])] if p is not None else None
    if isinstance(t, (list, tuple)) and len(t) >= 2:
        size = sc.map.size if sc.map else 20.0
        x, y = _num(t[0], -size, size, None), _num(t[1], -size, size, None)
        return None if x is None or y is None else [x, y, 0.0]
    return None


def _step(raw, key: str, sc: Scene) -> Step | None:
    if not isinstance(raw, dict):
        return None
    kind = str(raw.get("kind", "")).lower()
    if kind not in KINDS:
        return None
    if kind == "land" and not (sc.bodies[key].kind == "aerial" or key == "fly"):
        return None
    tgt = _target(sc, raw.get("target"))
    if kind in ("go", "follow", "face") and (tgt is None or tgt == ("body", key)):
        return None
    pose = str(raw.get("pose", "")).lower()
    if kind == "pose" and pose not in POSE_NAMES:
        return None
    timed = kind in ("wave", "pose", "wait", "follow")
    radius = raw.get("radius")
    if radius is None and isinstance(tgt, tuple):
        radius = 1.0                                       # stop beside another body, not inside it
    return Step(kind, str(raw.get("label") or kind.title())[:60], tgt,
                speed=_num(raw.get("speed"), 0.3, 2.2, 1.0), height=_num(raw.get("height"), 0.3, 6.0, 1.2),
                radius=None if radius is None else _num(radius, 0.2, 3.0, None),
                seconds=_num(raw.get("seconds"), 0.5 if timed else 0.0, 20.0, 3.0 if timed else 0.0),
                turns=_num(raw.get("turns"), -3.0, 3.0, 1.0), count=int(_num(raw.get("count"), 1, 5, 1)),
                forward=_num(raw.get("forward"), 0.0, 2.5, 0.0), air=bool(raw.get("air")) and key == "fly", pose=pose)


def _reach_before_grab(steps: list[Step], aerial: bool) -> list[Step]:
    """A grab only works next to the apple: add the approach the model may have left out."""
    out: list[Step] = []
    for s in steps:
        if s.kind == "grab":
            prev = out[-1] if out else None
            at_apple = prev is not None and prev.kind == "go" and prev.target == "apple"
            if aerial and not (at_apple and prev.height <= 0.5):
                out.append(Step("go", "Drop down to the apple", "apple", 0.5, height=0.32))
            elif not aerial and not at_apple:
                out.append(Step("go", "Go to the apple", "apple"))
        out.append(s)
    return out


def _llm_plan(sc: Scene, text: str, note: str) -> dict | None:
    data = language.draft(_scene_json(sc), text)
    opts, ids = [], {}
    for raw in data.get("options") or []:
        if not isinstance(raw, dict):
            continue
        scripts = {}
        for key, steps in (raw.get("scripts") or {}).items():
            key = str(key).lower()
            if key not in sc.bodies or not isinstance(steps, list):
                continue
            conv = [st for st in (_step(r, key, sc) for r in steps[:10]) if st is not None]
            conv = _reach_before_grab(conv, sc.bodies[key].kind == "aerial")
            if conv:
                scripts[key] = conv
        if not scripts:
            continue
        o = _option(sc, str(raw.get("title") or "Option")[:60], str(raw.get("summary") or "")[:200], scripts,
                    tag=str(raw.get("tag") or "")[:12].strip(" |()"),
                    far=max((sc.dist(k, sc.apple) for k in scripts), default=0.0))
        c = _num(raw.get("confidence"), 0.0, 1.0, None)
        if c is not None:
            o["confidence"] = round(min(0.97, max(0.55, (c + o["confidence"]) / 2)), 2)
        spot = raw.get("apple_spot")
        if isinstance(spot, str) and spot in sc.sim.apple_spots and spot != sc.spot:
            o["_apple_spot"] = spot
            o["steps"] = [f"Apple placed {spot}"] + o["steps"][:6]
        ids[str(raw.get("id"))] = len(opts)
        opts.append(o)
        if len(opts) == 4:
            break
    if len(opts) < 2:
        return None
    best = ids.get(str(data.get("recommended")),
                   max(range(len(opts)), key=lambda i: opts[i]["confidence"] * 100 - opts[i]["eta"] * 0.6))
    fastest = min(range(len(opts)), key=lambda i: opts[i]["eta"])
    for i, o in enumerate(opts):
        o["id"] = "ABCD"[i]
        o["recommended"] = i == best
        if not o["tag"] and i == fastest:
            o["tag"] = "Fastest"
    names = sorted({k for o in opts for k in o["bodies"]})
    uses_apple = any(st.target == "apple" or st.kind == "grab" for o in opts for ss in o["_scripts"].values() for st in ss)
    if uses_apple:
        near = sorted(names, key=lambda k: sc.dist(k, sc.apple))
        fact = f"Apple{f' ({sc.spot})' if sc.spot else ''}: " + ", ".join(
            f"{sc.dist(k, sc.apple):.1f} m from the {sc.bodies[k].label.lower()}" for k in near[:3]) + "."
    else:
        fact = "Bodies involved: " + ", ".join(sc.bodies[k].label.lower() for k in names) + "."
    reasoning = [str(r)[:220] for r in (data.get("reasoning") or []) if str(r).strip()][:2]
    trace = ([("Language layer", -1, str(data.get("reply") or "Request understood.")[:220]),
              ("Scene", 1, fact)] +
             [("Planner", 2, r) for r in reasoning] +
             [("Motor commands", 3, "Ready to send the commands to the " +
               ", ".join(sc.bodies[k].label.lower() for k in names) + ". Pick one.")])
    plan_id = uuid.uuid4().hex[:8]
    PLANS[plan_id] = {"text": text, "options": {o["id"]: o for o in opts}}
    while len(PLANS) > 30:
        PLANS.pop(next(iter(PLANS)))
    return {"kind": "plan", "id": plan_id, "intent": "language", "source": "language",
            "reply": str(data.get("reply") or "Here are some ways to do it.")[:220] + note,
            "trace": [{"region": r, "group": g, "text": t} for r, g, t in trace],
            "options": [{k: v for k, v in o.items() if not k.startswith("_")} for o in opts],
            "recommended": opts[best]["id"]}


# ---------------------------------------------------------------------------- entry points
def _direct(sim: Simulation, intent: str, who: list[str]) -> str:
    keys = who or list(sim.world.bodies)
    sim.performer.stop("new instruction")
    if intent == "reset":
        sim.reset()
        return "World reset. Everyone is back at the start."
    mode = {"relax": "off", "stand": "hold", "stop": "hold"}[intent]
    for k in keys:
        sim.set_mode(k, mode)
    labels = ", ".join(sim.world.bodies[k].spec.label for k in keys)
    return {"off": f"{labels}: relaxing.", "hold": f"{labels}: holding still."}[mode]


def think(sim: Simulation, text: str, cam: tuple[float, float] | None = None) -> dict:
    t = text.lower().strip()
    sc = Scene(sim, cam)
    present = list(sc.bodies)
    who = _named(t, present)
    missing = [k for k in _named(t, list(prompt.BODY_WORDS)) if k not in present]
    intent = _intent(t)
    target = prompt.parse(text, present, list(sim.apple_spots))["target"]
    if target == "apple" and intent in (None, "go") and any(_has(t, w) for w in ("get", "take")):
        intent = "fetch"
    elif target == "apple" and intent is None:
        intent = "find"
    notes = []
    if missing:
        notes.append(f"{', '.join(m.title() for m in missing)} isn't in this scene; add it from the body bar.")
    if target and target != "apple" and prompt._target_point(sim, target) is None:
        notes.append(f"There's no {target} on this map, so I planned without it.")
        target = None
    note = (" (" + " ".join(notes) + ")") if notes else ""

    if intent in ("stop", "reset", "relax", "stand") and len(t.split()) <= 4:
        return {"kind": "direct", "reply": _direct(sim, intent, who) + note, "intent": intent}
    if language.available():
        try:
            plan = _llm_plan(sc, text, (" (" + notes[0] + ")") if missing else "")
            if plan is not None:
                return plan
            log.warning("language layer gave fewer than two usable options; using the rule planner")
        except Exception as e:  # noqa: BLE001 - any model/CLI failure falls back to the rules
            log.warning("language layer failed (%s); using the rule planner", e)
    if intent in ("stop", "reset", "relax", "stand"):
        return {"kind": "direct", "reply": _direct(sim, intent, who) + note, "intent": intent}
    understood = intent is not None
    intent = intent or "explore"
    if intent == "come":
        point = [cam[0], cam[1], 0.0] if cam else [0.0, 0.0, 0.0]
        opts = _plan_go(sc, who, None, point=point)
    elif intent == "go":
        opts = _plan_go(sc, who, target)
    elif intent == "race":
        opts = _plan_race(sc, who, target)
    elif intent == "patrol":
        opts = _plan_patrol(sc, who, target)
    else:
        opts = {"fetch": _plan_fetch, "find": _plan_find, "jump": _plan_jump, "trick": _plan_trick,
                "greet": _plan_greet, "follow": _plan_follow, "explore": _plan_explore}[intent](sc, who)
    if not opts:
        return {"kind": "direct", "intent": intent,
                "reply": "None of the bodies in this scene can do that yet. Try adding the dog or the humanoid." + note}

    opts = opts[:4]
    best = max(range(len(opts)), key=lambda i: opts[i]["confidence"] * 100 - opts[i]["eta"] * 0.6)
    fastest = min(range(len(opts)), key=lambda i: opts[i]["eta"])
    for i, o in enumerate(opts):
        o["id"] = "ABCD"[i]
        o["recommended"] = i == best
        if not o["tag"] and i == fastest:
            o["tag"] = "Fastest"
    trace = _trace(sc, intent, who, target, opts)
    plan_id = uuid.uuid4().hex[:8]
    PLANS[plan_id] = {"text": text, "options": {o["id"]: o for o in opts}}
    while len(PLANS) > 30:
        PLANS.pop(next(iter(PLANS)))
    intro = (f"Goal: {GOALS.get(intent, intent)}." if understood
             else "I wasn't sure what you meant, so here are some ways to explore.")
    return {"kind": "plan", "id": plan_id, "intent": intent, "reply": intro + note, "trace": trace,
            "options": [{k: v for k, v in o.items() if not k.startswith("_")} for o in opts],
            "recommended": opts[best]["id"]}


def act(sim: Simulation, plan_id: str, option_id: str) -> dict:
    plan = PLANS.get(plan_id)
    if plan is None or option_id not in plan["options"]:
        raise KeyError("that plan has expired; send the instruction again")
    o = plan["options"][option_id]
    missing = [k for k in o["_scripts"] if k not in sim.world.bodies]
    if missing:
        raise ValueError(f"{', '.join(missing)} isn't in this scene any more")
    run_id = f"{plan_id}-{option_id}"
    if o.get("_apple_spot"):
        sim.place_apple(o["_apple_spot"])
    sim.performer.start(run_id, o, o["_scripts"])
    return {"run": run_id, "title": o["title"], "bodies": o["bodies"]}
