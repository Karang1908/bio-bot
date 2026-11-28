# CHECK-BETA

A frozen checkpoint, taken on 28 Nov 2026 at the owner's request. One brain (the fly connectome plus the
neurons it grew) has learned the body maps of **four bodies**: the Go2 dog, the G1 humanoid, the fly and the drone.
Learning each body left every earlier body exactly as it was. The brain can also run all four bodies at the same
moment.

Repository state: git commit `02ccf5b` (`main`, committed locally, not pushed).
Previous checkpoint: `CHECK-ALPHA/` (the dog brain before any other body).

## What is in this folder

| path | what it is |
|---|---|
| `code/train/babble.py` | the training and evaluation script: bodies, brain, growth, babbling, skills, tests, several bodies at once |
| `code/scripts/kaggle_job.py` | pushes `babble.py` to Kaggle, checks status, fetches outputs |
| `code/world/scale.py` | the dimensional scaling that enlarges the fly 100× (shipped into jobs with `--embed`) |
| `code/pyproject.toml` | Python dependencies |
| `connectome/core_v2.npz` | the fly connectome core the brain is built from (7,019 neurons, 502,438 synapses) |
| `weights/four-bodies/brain_dog{1,2}.npz` | **the CHECK-BETA brains** (two brains from the same genome; output of `babble-dronegrowB`) |
| `evidence/*.babble_log.txt` | the logs of the runs that grew, taught and verified them |

The `.npz` files are git-ignored, so they exist on disk here. They are also hosted as the Kaggle output
`karang1908/bio-bot-babble-dronegrowb`.

## SHA-256

```
153c8285349429872c407a5192b4a67430931c3137eca9c041e4f3e1c8cf4240  weights/four-bodies/brain_dog1.npz
93f8b48ec8bae001c928ea4dbb78742b27f9dfb36628f8cf7914677df17c529c  weights/four-bodies/brain_dog2.npz
af939468e3fb156a74e5b5ca44b67d81d0cea2ae2c94e4543875c934ff5e2d8f  connectome/core_v2.npz
bf33cedd3b2bb6e79ea05d9ea2a9c0791552f764b5cf435131d55421331833b4  code/train/babble.py
a3b359c7fe10f3aca7568a919c02699e7043e2f4a57d6352d55028cf2320478a  code/scripts/kaggle_job.py
b050a78fdf6e0bf7f561886efd20c3a786b65df58815078136d8f5a6548b0ae8  code/world/scale.py
```

## The brain

The brain is the fly connectome (`core_v2`) run as a rate model. For each new body it grew its own sensory and motor
neurons by copying fly neurons, appended after all existing ones (Embodiogenesis §2.4).
- **Sensory copies** keep only their template's outgoing synapses; the new body's nerves feed them.
- **Motor copies** keep only their template's incoming synapses; they drive the new body's motors.

| body | sensory neurons | motor neurons | nerves | motors | brain size after growth | genome |
|---|---|---|---|---|---|---|
| dog (Go2) | 1,219 (the fly's own) | 370 (the fly's own) | 61 | 12 joints | 7,019 | 20261117 |
| humanoid (G1) | +2,032 copies | +370 copies | 127 | 29 joints | 9,421 | 20261127 |
| fly (flybody ×100) | +3,824 copies | +370 copies | 239 | 56 joints | 13,615 | 20261128 |
| drone (Skydio X2) | +400 copies | +370 copies | 25 | 4 rotors | **14,385** | 20261129 |

- **Per-body learned parts:** each body has its own body map, skill synapses, rhythm synapses, sense calibration and
  rest references. They are saved under the plain names for the dog and as `g1_*`, `fly_*` and `drone_*` for the
  others. The central connectome and the pattern generator are shared.
- **Growth order is fixed:** G1, then fly, then drone. Resuming regrows each periphery from its genome and fails loudly
  if the saved wiring differs.

## What was verified (LOGBOOK §6.59–6.71)

| claim | evidence |
|---|---|
| The dog keeps everything when the brain grows for the G1 | dog evaluation bit-identical, every number, both brains (§6.59) |
| Learning the G1's body leaves the dog untouched | bit-identical again after 30 min of G1 babbling (§6.60) |
| Learning the fly leaves the dog and the G1 untouched | G1 and dog results bit-identical with/without the fly (0 of 97 entries differ) (§6.69) |
| Learning the drone leaves the dog, the G1 and the fly untouched | G1 and dog bit-identical; saved fly arrays identical (§6.70) |
| G1 body map | 100% right joint and direction within 10 min (chance 3% / 2%) |
| Fly body map | 100% / 100% within 5 min (chance 2% / 1%) |
| Drone body map | 100% / 100% by 30 min (chance 25% / 12%); an easier test (thrust nerve ≈ command) |
| G1 balance learned by reward | with ¼ of a parent's help: 0/20 → 15–19/20 up; unhelped 1.3 → about 4–5 s |
| One brain runs all four bodies at once | G1 up 98–99% (¼ help), fly 97%, drone 100% (idle) while the dog is tested (§6.71) |

## What it cannot do yet

- **Dog:** stands, tilts and turns on request; does not walk (parked, §6.65).
- **G1:** balances only with some help (about 4–5 s alone).
- **Fly:** stands; no skills practised.
- **Drone:** no hover or flight.
- **Several bodies at once:** the other bodies' signals disrupt the dog's learned skills. Dog up 97% → 53% (brain 1)
  and 93% → 3% (brain 2). The bodies are not yet kept apart in the shared centre.
- **Telling the bodies apart:** the brain does not tell which body it is in by itself; the body is switched with
  `brain.use()`.

## How to continue this brain

From the repo root (Kaggle CPU, free):

```
.venv/bin/python scripts/kaggle_job.py push babble --job NAME --machine CPU --dataset bio-bot-cores \
  --embed world/scale.py --kernel-source karang1908/bio-bot-babble-dronegrowb \
  --set resume=1 --set dogs=2 --set ground=1 --set tone=1 --set leak=1 --set leak_s=0.5 --set set_speed=9 \
  --set reflex=1 --set reflex_gains=0.125 --set skill_noise=0.05 --set accel=1 \
  --set grow_g1=1 --set grow_fly=1 --set grow_drone=1  [then what to do, e.g.]  \
  --set cpg=1 --set turn_eval=1 --set eval_seed=9100 --set multi=g1,fly,drone
```

- **Other settings:**
  - `--g1_balance N --g1_trial_s 5 --g1_support`: G1 balance practice.
  - `--fly_babble N`, `--drone_babble N`: more babbling.
  - `--body g1|fly|drone --g1_stand`: a no-brain physics check of one body.
- **Muscle speeds:** the G1's set points move at 4 rad/s inside these runs (`G1_SET_SPEED`), the fly's at
  `--set_speed`, the drone's thrust at 26 N/s.
