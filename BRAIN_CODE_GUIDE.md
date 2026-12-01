# Brain Code Guide: the brain, its training and its weights

This guide maps the code behind the Embodiogenesis brain: a fruit-fly connectome that learns robot bodies by
itself, with local learning rules only (no backpropagation). Every link opens the file, or the exact line, that
does each job. The simulator and the studio app are not covered here.

---

## 1. The idea in one paragraph

The brain is the wiring of a real fruit fly's nervous system (the male *Drosophila* CNS connectome), reduced
to **7,019 units** (one unit per cell type and body side) and run as a rate model. Each robot body is plugged
in through **anonymous lines**. A fixed random "genome" decides which sensory neurons each nerve reaches and
which motor neurons drive each motor, and the brain is never told which is which. The brain then learns:

1. **Body map:** Hebbian learning while it babbles (moves at random).
2. **Reflexes:** read straight off that map.
3. **Skills:** from a dopamine-like reward signal.
4. **New bodies:** it grows new neurons, append-only, without changing anything it already knows.

---

## 2. From the connectome data to the brain's wiring

| File | What it does |
|---|---|
| [`brain/graph.py`](brain/graph.py) | Reads the MaleCNS connectome tables (166,700 neurons) and builds one signed graph. It reads the neuron annotations, connection weights and neurotransmitters, and turns each neurotransmitter into a sign (acetylcholine = excitatory +1; glutamate, GABA and histamine = inhibitory −1). [`build()`](brain/graph.py#L66) makes the cached graph and [`load()`](brain/graph.py#L129) reads it back. Output: `data/malecns/graph_v1.npz`. |
| [`brain/core.py`](brain/core.py) | Compresses the full graph into the trainable **core**: one unit per cell type, with the synapse counts and signs between types preserved. [`build()`](brain/core.py#L49) makes core v1 (2,500 units). [`build_v2()`](brain/core.py#L146) makes **core v2, the one used now**: 7,019 units, with left and right sides kept apart. It keeps the senses, motor neurons, neck (descending and ascending), nerve cord, mushroom body (learning) and central complex (navigation). [`load_core_v2()`](brain/core.py#L225) reads it. Output: `data/malecns/core_v2.npz`. |
| [`brain/runtime.py`](brain/runtime.py) | A live, untrained version of the full graph on the Mac GPU (MLX), used only to visualise activity in the studio. Training does not use it. |

**Source data:** Berg *et al.*, MaleCNS connectome v1.0 (Janelia FlyEM, CC-BY 4.0), downloaded to `data/malecns/`.

---

## 3. The brain itself: `train/babble.py`

All current brain and training code is in one file, [`train/babble.py`](train/babble.py). It's a single file
because each Kaggle job ships one script. The [module docstring](train/babble.py#L1) explains the idea in plain words.

### 3.1 The `Brain` class: [line 533](train/babble.py#L533)

| Part | Line | What it does |
|---|---|---|
| Connectome weights `W` | [L547](train/babble.py#L547) | Weight from unit *j* to unit *i* = sign(*j*) × synapses(*j*→*i*) / (total synapses into *i* + 1) × `GAIN`. Stored as a sparse matrix. **Fixed: never trained.** |
| Genome (body wiring) | [L553–L562](train/babble.py#L553) | `drives` / `push`: each motor neuron drives one motor, pushing one way. `fibre_neuron` / `fibre_gain`: each nerve reaches 16 sensory neurons, half excited by a rise and half by a fall. All drawn once from a fixed seed ([`GENOME`](train/babble.py#L43)). |
| Neuron dynamics | [`integrate()` L789](train/babble.py#L789), [L795](train/babble.py#L795) | Rate model: `v ← v + α(−v + W·r + I)`, with rates `r = tanh(max(v, 0))`. One step = 20 ms ([`BRAIN_DT`](train/babble.py#L44)), α = 0.5 ([`ALPHA`](train/babble.py#L45)). |
| Senses in | [`body_input()` L743](train/babble.py#L743) | Each nerve's reading is standardised against what it usually reports (sensory adaptation), then fed into its sensory neurons. The same function adds the reflexes, the learned skill synapses `Q` and the rhythm generator's output. |
| Commands out | [`command()` L817](train/babble.py#L817) | Sums each motor's motor neurons (with their push signs) into one command per motor. A slow baseline is adapted away, as the senses do. |
| Rhythm generator | [`cpg_step()` L663](train/babble.py#L663) | Four grown neurons with mutual inhibition and fatigue that cycle at about 1.6 Hz while the brain asks for a turn. Settings: [L136–L147](train/babble.py#L136). |
| Growing a new body | [`grow_body()` L605](train/babble.py#L605) | A new body gets new sensory and motor neurons **copied from the fly's own cell types** (synapses × (1 + 0.1·noise)), **appended** after all existing neurons. Nothing that exists is changed. |
| Switching bodies | [`use()` L649](train/babble.py#L649) | Each body has its own "slot" (its wiring, map, skills). `use(name)` makes that body's slot active. |
| Several bodies at once | [`step_multi()` L732](train/babble.py#L732) | All plugged-in bodies feed one shared brain step. Their inputs are summed, with an attention gain per body (`input_gain`). |

---

## 4. Training: the learning rules

There is no backpropagation and no gradient through the network. Every rule is local, using only what the two
connected neurons and a global reward signal can know.

| Stage | Where | Rule |
|---|---|---|
| **1. Body map (babbling)** | [`babble()` L827](train/babble.py#L827), update at [L864](train/babble.py#L864), trace at [L879](train/babble.py#L879) | Random motor bursts move the body. **Hebbian rule:** `map += η · trace(motor activity) ⊗ (change in sensory activity)`, with η = [`HEBB_RATE`](train/babble.py#L49) = 1e-3. A motor neuron becomes linked to the sensory neurons that change right after it fires. No reward, no target. |
| Map accuracy | [`map_accuracy()` L905](train/babble.py#L905) | For testing only: does each motor neuron's strongest learned link go to the joint it really moves, in the right direction? Reached **100%** for all four bodies. |
| **2. Reflexes + muscle tone** | in [`body_input()`](train/babble.py#L743); leak at [L74](train/babble.py#L74) | Reflexes are the map used in reverse: a felt change drives the motor neurons that oppose it. Motor output moves each joint's **set point**, which relaxes back with τ = 0.5 s ([`TONE_LEAK_S`](train/babble.py#L74)), like a muscle. This took standing from **0/24 to 22/24**. |
| **3. Skills from dopamine** | [`practice_skills()` L1646](train/babble.py#L1646); eligibility [L1723](train/babble.py#L1723); update [L1752](train/babble.py#L1752) | A request ("lean left", "turn right") shifts what the brain should feel. The **dopamine-like signal** is progress toward that feeling ([`skill_score()` L1620](train/babble.py#L1620)). **Node-perturbation rule:** each motor neuron's own variation that came before dopamine is reinforced: `e ← λe + ξ ⊗ (sensory − rest)`, `Q += η · dopamine · e`. Settings: [L127–L131](train/babble.py#L127). Every session mixes all earlier skills, so they are rehearsed. |
| **4. Turning rhythm** | update at [L1754](train/babble.py#L1754) | Same rule, applied to the synapses from the rhythm generator to the motor neurons (`Qc`): one set per direction. Result: turning on request, **+25% / +35%** of the asked turn. |
| **5. Humanoid balance** | [`practice_g1_balance()` L2355](train/babble.py#L2355) | Reward learning with a "parent's hands" support that fades as the G1 succeeds: from half the support down to a quarter, with **18–19 / 20** lives upright. |
| **6. Four bodies + attention** | [`step_multi()`](train/babble.py#L732), [`MULTI_GATE` L58](train/babble.py#L58) | One brain runs dog, humanoid, fly and drone at once. The gain on the other bodies' senses works as an attention dial: at 0.1 the dog performs as if alone (**97%** upright). |
| Evaluation | [`turn_eval()` L2091](train/babble.py#L2091), [`identify_bodies()` L1949](train/babble.py#L1949) | Fresh test lives the brain never trained on. A brain is promoted only if it beats its parent by at least 2 standard errors. |
| Entry point | [`main()` L2562](train/babble.py#L2562) | Parses the run's flags, builds or loads the brain, grows bodies in a fixed order (G1, fly, drone), runs the chosen stages and saves the brain. |

---

## 5. The weights

### 5.1 What is learned and what is fixed

| Kind | Arrays | Trained? |
|---|---|---|
| Connectome wiring `W` | 502,438 core connections, plus copied synapses for each grown body | **Fixed.** It isn't saved: it's rebuilt exactly from `core_v2.npz` and the fixed genome seeds ([L36–L43](train/babble.py#L36)) |
| Body wiring (genome) | `drives`, `push`, `fibre_neuron`, `fibre_gain` | **Fixed**, but saved so a continued run can check it is the same brain |
| Body map | `map` (motor × sensory) | **Learned** (Hebbian) |
| Skill synapses | `Q` (motor × sensory) | **Learned** (dopamine) |
| Rhythm synapses | `Qc` (motor × rhythm) | **Learned** (dopamine) |
| Sensory adaptation | `mean`, `var`, `seen`, `rest_mean`, `rest_sense` | Adapted online |
| Motor baselines | `motor_baseline`, `rest_baseline`, `reflex_scale` | Adapted online |

The saved list is [`BRAIN_KEYS` L228](train/babble.py#L228). Saving is [`save_brain()` L232](train/babble.py#L232). Loading,
[`load_brain()` L265](train/babble.py#L265) and [`load_body_parts()` L248](train/babble.py#L248), **refuses to continue** if the
wiring differs or a learned part is missing, so a brain can never be silently mixed up.

### 5.2 The latest brain files (all four bodies)

[`results/babble-dronegrowB/brain_dog1.npz`](results/babble-dronegrowB/brain_dog1.npz) and
[`brain_dog2.npz`](results/babble-dronegrowB/brain_dog2.npz): two brains from the same genome, about 30 MB each.
Kaggle source: `karang1908/bio-bot-babble-dronegrowb`. Contents of `brain_dog1.npz`:

| Body | Map (learned) | Skills (learned) | Nerves × fibres | Motors |
|---|---|---|---|---|
| Dog (Go2), plain names | `map` 370 × 1,219 | `Q` 370 × 1,219, `Qc` 370 × 8 | 61 × 16 | 12 |
| Humanoid (G1), `g1_…` | `g1_map` 370 × 2,032 | `g1_Q` 370 × 2,032 | 127 × 16 | 29 |
| Fly, `fly_…` | `fly_map` 370 × 3,824 | — | 239 × 16 | 56 |
| Drone (X2), `drone_…` | `drone_map` 370 × 400 | — | 25 × 16 | 4 rotors |

Rows are the 370 motor neurons of each body; columns are its sensory neurons. Growth took the brain from
7,019 to **14,385 units**, and every earlier body's results stayed bit-identical.

Other files:
- **Connectome core:** [`data/malecns/core_v2.npz`](data/malecns/core_v2.npz), 1.7 MB.
- **Run logs and metrics:** in each `results/babble-*/` folder (`log.txt`, `babble.json`).

`data/` and `results/` aren't in git because of their size; they are on this machine and on Kaggle.

---

## 6. How training is run

| File | What it does |
|---|---|
| [`scripts/kaggle_job.py`](scripts/kaggle_job.py) | Sends a training script to **free Kaggle CPU** as one job, waits for it and fetches its outputs into `results/`. Example: `scripts/kaggle_job.py push babble --machine CPU --dataset bio-bot-cores`. Run settings go in with `--set KEY=VALUE`; a run continues an earlier brain with `--resume --kernel-source <earlier job>`. |
| [`Embodiogenesis.md`](Embodiogenesis.md) | The plan: why the brain learns the body first, the stages, and the rules (nothing hard-coded, append-only growth). |
| [`LOGBOOK.md`](LOGBOOK.md) | Every experiment: settings, seeds, measured results and sources (§6.x). |
| [`HANDOFF.md`](HANDOFF.md) | The current state and the exact checkpoints. |

All training ran on free Kaggle CPUs, at no cost. A 30-minute babbling session for one dog takes about 6.7 minutes of CPU.

---

## 7. Earlier code (first phase, Sep–Oct 2026)

These files are from the first phase, which trained the dog with deep reinforcement learning, a teacher and real
dog motion capture. That phase was replaced by the design above on 2 Nov. The files are kept for reference.

| File | What it was |
|---|---|
| [`train/baby_dog.py`](train/baby_dog.py) | The staged "baby dog" curriculum (PPO with a fading teacher). |
| [`train/brain_dog.py`](train/brain_dog.py) | Stage 1 of that phase: the brain plugged into the dog with lines shuffled every life. |
| [`train/dog_world.py`](train/dog_world.py) | The park world and the dog's senses for thousands of dogs at once (MJX). |
| [`train/dog_mocap.py`](train/dog_mocap.py) | Real dog motion capture (Zhang *et al.*, SIGGRAPH 2018) retargeted to the Go2 for the teacher. |
| [`train/dog_preflight.py`](train/dog_preflight.py), [`train/tpu_check.py`](train/tpu_check.py) | Remote checks run on Kaggle before using GPU or TPU time. |
