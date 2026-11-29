# Embodiogenesis test cases (future evaluation, 29 Nov 2026)

These are tests to run once the brain is further trained. None is the final application. Each one compares the
existing way of solving the problem with ours.

The "expected advantage" lines are **hypotheses, not results**. They say where this approach should win once fully
trained, and each test also says what would prove that wrong.

## Where things stand today

| | measured today |
|---|---|
| Body maps | Learned for the dog, the G1 humanoid, the fly and the drone (100% correct link and direction). |
| Earlier bodies after learning a new one | Bit-identical. |
| Dog skills | Stands, tilts on request, turns on request both ways. Does not walk. |
| G1 skills | Balances with a quarter of a parent's help; about 4–5 s alone. |
| Fly, drone skills | None practised. |
| Four bodies at once | One brain runs all four. Interference is fixed by attention (10% gain on the others' senses), at a cost to the dimmed bodies. |
| Fly wiring vs random wiring | No advantage shown yet (body maps equal; skills inconclusive). |

## How to read each case

| field | meaning |
|---|---|
| **Test** | what happens and what is measured |
| **Existing methods** | how it is done today |
| **Ours** | how this brain would do it |
| **Expected advantage** | why ours should be better once trained (hypothesis) |
| **Where existing methods stay ahead** | honest limits |
| **Needs first** | what must be learned before the test is possible |
| **Pass / fails if** | the measurement that decides it |

Every test runs on fresh lives not used for training, against a random-walk floor and a randomly rewired brain of the
same size, and reports k/n with intervals.

---

## 1. Find the apple and get it

- **Test:** an apple is placed somewhere in the open-world map, out of sight. The body must find it, go to it, and
  take it (the dog: nose touches it and picks it up; the humanoid: grasps it; the fly: lands on it). Measured:
  success rate, time to the apple, distance travelled, falls.
- **Existing methods:**
  - Deep RL (PPO) per robot, with a shaped reward (distance to target) and millions of simulated steps.
  - A navigation stack (SLAM + path planner) plus a scripted grasp.
  - A vision-language-action model (RT-2, OpenVLA) trained on large teleoperation datasets.
- **Ours:**
  - The brain sees through the agreed fly-acuity eye and smells the apple (the agreed nose).
  - Hunger and curiosity act as drives; dopamine comes from getting closer to what it wants.
  - No path planner, no hand-written grasp, no reward that names distance.
- **Expected advantage:**
  1. One brain does it in every body. A new body needs minutes of babbling, not a new training run.
  2. It keeps learning on the job (lifelong plasticity), so a moved apple, a new room or a damaged leg is adapted to
     within the episode, not by retraining.
  3. Runs on a CPU with local learning rules.
- **Where existing methods stay ahead:** raw success and speed. A planner plus a trained policy will find apples
  faster for a long time. Our claim is generality and adaptation, not speed.
- **Needs first:**
  - walking (dog), standing alone (G1), flight (drone, fly);
  - the eye and the nose wired in;
  - the owner's go-ahead for goal tasks (body first, 17 Nov).
- **Pass:** success ≥ 80% on fresh layouts, beating the random walk and a same-size random brain.
- **Fails if:** the random brain does as well (the wiring adds nothing), or success needs per-layout retraining.

## 2. Agentic robotics: multi-step goals

- **Test:** "bring the apple to the kitchen", "check the garden, then come back".
  - Several steps, a changing environment, no step-by-step instructions.
  - Measured: task completion, recovery from an interruption (apple moved mid-task), number of steps.
- **Existing methods:**
  - An LLM planner over a library of hand-built skills (SayCan, Code-as-Policies).
  - A VLA that maps language to actions.
  - A behaviour tree written by an engineer.
- **Ours:**
  - The fly brain itself is the decision layer (AGENTS.md: no external LLM, no hand-written controller).
  - Goals, memory and plans come from its own activity, learned from reward.
  - Words arrive as senses (the agreed voice and ears).
- **Expected advantage:**
  - Decisions are grounded in the body it actually has, not in an abstract skill list.
  - When a skill fails (the leg slips), the same brain that plans also feels the slip, with no hand-off between a planner
    and a controller.
  - No skill library to write per robot.
- **Where existing methods stay ahead:** language understanding and long-horizon reasoning. An LLM planner is far
  ahead and will stay so for complex instructions.
- **Needs first:** test 1, working memory, and the naming and voice stages of DogMind.md.
- **Pass:** two-goal tasks done in the right order on new layouts; recovers when interrupted.
- **Fails if:** behaviour only works because of scripted sequences.

## 3. Team of bodies, one brain: the drone scouts, the dog fetches

- **Test:**
  - The drone and the dog are plugged into the same brain at the same time.
  - The drone flies up to find the apple; the dog goes and gets it. The brain must share what one body sees with what
    the other body does.
  - Measured: time to the apple versus the dog alone, and whether attention moves to the body that needs it.
- **Existing methods:**
  - Multi-agent RL (MAPPO, QMIX): separate policies plus a learned or designed communication channel.
  - A central planner that assigns tasks to robots running their own controllers.
- **Ours:**
  - One brain drives both bodies; there is no message passing between robots, because there is only one mind.
  - The attention gate (§6.73) decides which body's senses get through.
- **Expected advantage:**
  - No communication protocol to design.
  - What the drone sees is immediately in the same brain that moves the dog.
  - Attention, not a scheduler, shares the brain's capacity.
- **Where existing methods stay ahead:** scale. Fleets of hundreds of robots, and robustness when one body loses its
  link.
- **Needs first:** drone flight, dog walking, an attention that moves on its own (not a fixed dial), and the eye.
- **Pass:** the pair finds the apple faster than either body alone; the dog does not fall while the drone is busy.
- **Fails if:** the two bodies interfere (as at full gain, §6.71) or the shared brain is slower than two separate
  brains.

## 4. A new body, zero data: onboarding

- **Test:**
  - Plug the brain into a body it has never seen: the go-kart already in the world, a procedurally generated robot, or
    a body with a novel sense.
  - Measured: time until its body map is correct, and whether every earlier body is unchanged.
- **Existing methods:**
  - Cross-embodiment policies (CrossFormer, URMA) need that kind of body in their training data or a description of
    it.
  - A new robot means new data or fine-tuning.
- **Ours:**
  - Grow its periphery by copying neurons, then babble.
  - Today: the dog in about 10 min, the G1 and fly in 5 min, the drone in 30 min, with earlier bodies bit-identical.
- **Expected advantage:**
  - No data, no description of the body, no retraining of anything already learned.
  - The brain is told nothing about which line is which.
- **Where existing methods stay ahead:** what the new body can *do* after onboarding. A trained policy walks on day
  one; ours has only its map.
- **Needs first:** nothing; **this test can run now** (the go-kart, procedural bodies).
- **Pass:** a correct map within 30 min and bit-identical earlier bodies, for each new body.
- **Fails if:** an unusual body (wheels, a single tentacle) never maps.

## 5. Damage and change: adapting a body in the field

- **Test:** mid-life, swap two motors, weaken a leg, block a joint, or add sensor noise. Measured: how fast the body
  map and the skills recover, and whether other bodies are unaffected.
- **Existing methods:**
  - Domain randomisation during training.
  - Rapid Motor Adaptation (an adaptation module trained in simulation).
  - Evolved Hebbian rules (Najarro & Risi 2020).
  - Usually the robot must have seen similar damage in training.
- **Ours:** keep babbling and practising. The Hebbian map and the reward-gated skills keep learning for life.
- **Expected advantage:** adapts to changes it never saw in training, with no simulator, because learning never
  stops. Damage to one body stays in that body's periphery.
- **Where existing methods stay ahead:** speed of recovery for damage they *did* train for (milliseconds vs minutes).
- **Needs first:** nothing for the map; **testable now**. Skill recovery needs the skills.
- **Pass:** after a motor swap, the map is correct again within 10 min, and skills recover within one practice run.
- **Fails if:** the brain keeps the old map (it cannot unlearn).

## 6. Which body am I in? Self-recognition

- **Test:** plug the brain into one of its bodies without saying which. Measured: how quickly its own activity
  identifies the body and switches to that body's skills. Then: detect a swap mid-life.
- **Existing methods:** system identification, or the body declared by the engineer (a URDF / config). Cross-embodiment
  policies infer the body from proprioception history.
- **Ours:** the shared centre's activity already differs by body (probe: 100%, §6.72). The test is whether the brain
  *uses* it: picks the right periphery by itself instead of `brain.use()`.
- **Expected advantage:** self-recognition is an emergent property of one brain with many bodies, the project's
  research question. It also gives a measurable "self" signal.
- **Where existing methods stay ahead:** when the body is known in advance, declaring it is simpler and perfect.
- **Needs first:** a learned routing from central activity to the active periphery (Phase 2 central plasticity).
- **Pass:** correct body within 1 s, unaided, on fresh lives; a swap detected within 2 s.
- **Fails if:** it only works because the periphery is chosen by code.

## 7. Never forgetting: lifelong learning across bodies

- **Test:** teach body after body, and skill after skill. After each, retest everything learned before.
- **Existing methods:**
  - Experience replay, Elastic Weight Consolidation, progressive networks (a new column per task).
  - Large models are retrained on everything at once.
- **Ours:** append-only growth (new neurons per body); earlier learned parts are never written by a new body's learning.
- **Expected advantage:** zero forgetting *by construction*, verified bit for bit (§6.59–6.70), with no replay
  buffer and no retraining.
- **Where existing methods stay ahead:** transfer. Shared weights let one task help another; ours cannot transfer yet
  (§6.74).
- **Needs first:** nothing; **already shown for body maps**. The next step is to show it for skills.
- **Pass:** every earlier skill stays within noise after each new body and skill.
- **Fails if:** central plasticity (Phase 2) brings forgetting back.

## 8. Transfer: a skill learned in one body helps another

- **Test:** teach the dog to turn on request; then measure how fast the humanoid and the fly learn turning, against a
  fresh brain.
- **Existing methods:** cross-embodiment pre-training shows positive transfer at scale (shared weights, backprop).
- **Ours:** needs plasticity in the shared centre (Phase 2). Today transfer is impossible by construction.
- **Expected advantage (if it works):** transfer through a shared biological circuit, with local learning only. That
  would be the strongest novel result.
- **Where existing methods stay ahead:** today, entirely.
- **Needs first:** central plasticity, and the same skill learnable in two bodies.
- **Pass:** the second body learns ≥ 2 SE faster than with a fresh brain.
- **Fails if:** no speed-up, or the first body forgets.

## 9. Divided attention and task switching

- **Test:** two or more bodies run at once, and requests switch between them (the dog turns, then the humanoid
  balances, then the fly walks). Measured: how fast attention moves, and the cost to the unattended bodies.
- **Existing methods:** separate controllers per robot (no shared capacity, so no trade-off), or a scheduler.
- **Ours:** the attention gate. The measured trade-off (§6.73) is a clean dose–response, like divided attention in
  animals.
- **Expected advantage:** a single brain with a measurable, animal-like attention limit. It is a model of attention,
  and the gate could later be learned.
- **Where existing methods stay ahead:** if you simply want each robot to work, separate controllers have no
  interference at all.
- **Needs first:** an attention that moves on request (not a fixed dial); skills in at least two bodies.
- **Pass:** the requested body performs as if alone within one second of a switch.
- **Fails if:** switching causes falls.

## 10. The fly in its own body

- **Test:** the fly connectome learning the fly body: walking (tripod gait), turning, grooming. Compare against a
  randomly rewired brain of the same size.
- **Existing methods:** FlyGM (connectome as a fixed graph, imitation + PPO; better than rewired on turning),
  NeuroMechFly with hand-mapped descending neurons.
- **Ours:** the same local learning as for every body, no imitation data.
- **Expected advantage:** if the wiring matters anywhere, it should be here, in the body it evolved for. FlyGM's
  turning result points that way. This is the cleanest test of whether the fly's wiring is worth anything.
- **Where existing methods stay ahead:** gait quality today (FlyGM imitates a trained expert).
- **Needs first:** fly skills (rhythm synapses for the fly).
- **Pass:** the fly wiring learns the gait ≥ 2 SE faster than random wiring on fresh lives.
- **Fails if:** no difference (as for body maps, §6.73).

## 11. Reaction and dodging

- **Test:** a ball is thrown at the body. Measured: dodge success and reaction time (floor: one brain step, 20 ms).
- **Existing methods:** RL policies with privileged state, or a fast hand-coded reflex.
- **Ours:** learned reflexes through the body map and skill synapses, with no hand-set reflex (AGENTS.md).
- **Expected advantage:** reflexes learned from the body, so a damaged leg changes the dodge automatically.
- **Where existing methods stay ahead:** latency and reliability of hand-tuned reflexes.
- **Needs first:** vision and walking.
- **Pass:** dodges ≥ 70% with a reaction time under 150 ms.
- **Fails if:** reactions are slower than a random policy's hits.

## 12. Real robot and real compute

- **Test:**
  - Run the learned brain on a real Go2 (and later a G1).
  - Separately, measure compute: watts and CPU time per control step, against a transformer policy.
- **Existing methods:** sim-to-real RL with domain randomisation; GPU-heavy VLA models.
- **Ours:** a 14,385-neuron rate model, sparse, CPU-only, learning on the robot itself.
- **Expected advantage:** small, cheap compute; keeps learning on the real robot to close the simulation gap.
- **Where existing methods stay ahead:** robustness of current sim-to-real locomotion is far ahead.
- **Needs first:** real locomotion, a safety fence (Requirements.md), robot access.
- **Pass:** stands and turns on the real robot; less than 5 W of compute.
- **Fails if:** what was learned in simulation breaks on hardware and cannot relearn there.

---

## Order to run them

1. **Now, with what exists:** 4 (new body onboarding: the go-kart, procedural bodies), 5 (damage: motor swap → map
   relearning), 7 (forgetting, extended to skills).
2. **After movement skills:** 10 (the fly's own gait, the key wiring test), 9, 1.
3. **After Phase 2 central plasticity:** 6 (self-recognition), 8 (transfer), 3 (team of bodies).
4. **Last:** 2 (agentic goals), 11 (dodging), 12 (real robot).
