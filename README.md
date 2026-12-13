# Musculoskeletal Hand Simulation

[![Validate physical simulation](https://github.com/Santiago23florido/Musculoskeletal-Hand-Simulation/actions/workflows/validate.yml/badge.svg)](https://github.com/Santiago23florido/Musculoskeletal-Hand-Simulation/actions/workflows/validate.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![MuJoCo 3.16.0](https://img.shields.io/badge/MuJoCo-3.16.0-55d9cf)
![MyoSuite 3.0.0](https://img.shields.io/badge/MyoSuite-3.0.0-ff7b80)

The long-term goal of this project is to **control a hand from the activity of
individual motor units**: decode motor-unit discharges from high-density surface
EMG (HD-sEMG), turn them into movement commands, and use those commands to
drive first a simulated musculoskeletal hand and later a robotic hand.

Motor units are the smallest units of muscle control. Reading them directly
gives a much richer command signal than overall muscle activity, but today's
decomposition methods lose track of motor units when the joint moves quickly.
The first stage of the project addresses exactly that problem, alongside the
physical hand model the later stages will drive.

## Roadmap

| Stage | Goal | Status |
| --- | --- | --- |
| **1a. Musculoskeletal hand** | Load, simulate and query the MyoSuite MyoHand model in MuJoCo | **Done** |
| **1b. Motor-unit decoding during movement** | Keep identifying motor-unit discharges while the wrist moves fast | **In progress**: 87.38% on a held-out subject, below |
| 2. From motor units to movement intent | Turn decoded discharges into per-muscle drive and joint commands | Planned |
| 3. Hand control | Drive the simulated hand, then a robotic hand, from decoded motor-unit activity | Planned |

## Current focus: decoding motor units during fast movements (Stage 1b)

The decoder is evaluated on a public simulated HD-sEMG benchmark of wrist
flexion from 0° to 40°: a staircase and triangular ramps lasting 40, 20, 10
and 5 seconds, at signal-to-noise ratios of 15 to 30 dB. Because the data are
simulated, the true discharge times are known and every decoded spike can be
scored. Subjects sub-01 to sub-03 are used for training and sub-04 for
validation. Sub-05 is held out and evaluated only once, with every system
frozen.

The starting point is the adaptive decomposition of
[Mendez Guerra, Barsakcioglu and Farina (2024)](https://doi.org/10.1088/1741-2552/ad5ebf)
in its published "Pareto" configuration. This repository keeps its update rules
and adds learned decisions about which detected peaks are true discharges.

![Accuracy on the validation subject and on the held-out subject](docs/images/pareto_mc_results.png)

**Held-out subject (sub-05).** This subject was used for no training, tuning or
diagnostics, and was evaluated once with every system frozen. Seed means of
three trainings over 140 motor-unit instances:

| System | All conditions | 5-s ramps | Units ≥90% | Precision | Recall | Units lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pareto, the original adaptive method | 76.85% | 60.48% | 48.57% | 89.94% | 80.27% | 21 |
| L2: learned decisions and filter memory | 80.60% | 68.30% | 56.90% | 88.33% | 85.90% | 13 |
| **P3: context head, closed loop** | **87.38%** | **78.63%** | **68.10%** | **93.97%** | **90.91%** | **5.3** |

Accuracy is the rate of agreement, `RoA = TP / (TP + FP + FN)`. A unit counts as
lost when less than half of its discharges are found.

- The closed-loop context head **matches 87.38% of discharges on the new
  subject, 10.53 points more than the original method** (95% cluster-bootstrap
  interval [7.58, 13.99]) and 6.78 points more than L2 [4.46, 9.51].
- On the fastest 5-second ramps it reaches **78.63%, against 60.48%**
  (+18.15 [13.70, 22.91]).
- **68.10% of its motor units are tracked with an RoA of at least 90%**, against
  48.57%. Lost units fall from 21 to about 5.
- Precision and recall improve together, so the gain does not come from
  accepting more candidates.

Sub-05 is harder for every method: the original method scores 76.85% there,
against 87.65% on sub-04. The learned systems keep most of their advantage, and
P3's margin is larger on the new subject than on the validation subject.

**Validation subject (sub-04).** All learned systems had their thresholds tuned
on this subject, so these are development figures (124 instances):

| System | All conditions | 5-s ramps | Units ≥90% | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pareto, the original adaptive method | 87.65% | 73.88% | 66.94% | 96.06% | 89.03% |
| L2: learned decisions and filter memory | 91.05% | 85.01% | 71.77% | 94.95% | 94.17% |
| P2: context head, open loop | 94.06% | 89.55% | 81.99% | 96.96% | 96.52% |
| **P3: context head, closed loop** | **95.21%** | **90.38%** | **88.71%** | **97.74%** | **96.95%** |

On sub-04, training the head in closed loop adds +1.15 points [0.43, 2.23] over
the same head used open loop. P2 was not part of the held-out evaluation.

**Confirmatory unseen subjects and out-of-distribution movements (MUniverse
NeuroMotion).** Using the official containerized NeuroMotion simulator
(`BioMime + OpenSim`), we generated three brand-new virtual subjects (seeds
210601–210603, 24 recordings, 162 motor-unit instances at 20 and 30 dB SNR)
covering both matched ramps (`ramp10s`, `ramp5s`) and two unseen OOD regimes:
**3-second ramps** (`13.3°/s`, 1.67× faster than training) and **0.1 Hz
sinusoidal flexion** (0°–40°). Every system ran frozen, with zero retraining or
threshold tuning (seed means of three trainings):

| System | All 4 conditions | Matched (`ramp10s`/`5s`) | OOD `ramp3s` (13.3°/s) | OOD `sinusoid` (0.1 Hz) | Units ≥90% | Units lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pareto (original adaptive method) | 60.69% | 65.29% | 57.88% | 54.59% | 22.84% | 56.0 |
| L2: learned decisions + filter memory | 69.92% | 72.54% | 70.76% | 64.15% | 35.80% | 24.3 |
| P3: context head, closed loop | 71.16% | 74.84% | 70.51% | 64.77% | 38.68% | 20.7 |
| **P3 without L2 filter memory** | **72.97%** | **76.47%** | **70.99%** | **68.17%** | **40.95%** | **15.3** |

- Against Pareto, frozen P3 without L2 memory gains **+12.28 points [10.01,
  14.71]** overall (**+11.18** matched, **+13.12** on OOD 3-s ramps, **+13.58**
  on OOD sinusoids) and cuts lost units by **73%** (from 56.0 to 15.3).
- **L2 calibration memory is unnecessary inside P3:** disabling `beta_max=0`
  without retraining improves `sub-04` validation (+0.09 pp [0.02, 0.17];
  +0.81 pp on late `ramp5s` cycles 6–8) and adds **+1.81 points [1.25, 2.46]**
  on the new NeuroMotion subjects (**+3.40 points [1.64, 5.35]** on smooth
  sinusoids), confirming that the gain comes from the context head, posture
  observer, and closed-loop DAgger training alone.
- On OOD 3-s ramps (1.67× faster than training), P3 and L2 both strongly beat
  Pareto (+13 pp) and tie with each other, showing where velocity extrapolation
  saturates under the legacy 2-s displacement feature (`dq_2s`).

**Multi-scale causal velocity (`setrec_vel`) and 6-subject closed-loop
confirmation (`conf-01..06`).** Diagnosing the `ramp3s` saturation revealed
that legacy `dq_2s = q_t − q_{t-20}` was the largest input weight in P3's GRU
yet inverted sign 30.8% of the time across 3-s reversals while overshooting
training magnitude by 1.65×. A controlled 2×2 ablation on `sub-04` and
`conf-01..03` isolated (i) replacing `[q, dq_2s]` with strictly causal
multi-scale OLS kinematics (`0.5 s` and `2.0 s` slopes, speed magnitude
`|v_0.5s|`, and `0.3 s` acceleration, `asinh`-compressed) plus zero-lag
`FiLM([h_{t-1}, kin_t])` (`setrec_vel`, trained on 180 neutral trajectories),
versus (ii) widening self-attention from 200 ms to 300 ms (`setrec_attn3`).
On `sub-04`, `setrec_vel` won #1 (+0.65 pp [0.39, 0.97] over `setrec24_ctrl`;
+0.53 pp [0.20, 0.90] over frozen P2 `setrec24`), whereas 300-ms attention
degraded closed-loop OOD transfer (`−0.62` to `−1.38 pp`).

Frozen `setrec_vel` (selected and TPE-tuned strictly on FDSI `sub-04`, zero
NeuroMotion tuning, `beta_max=0`) was then confirmed in **real closed loop** on
three brand-new unseen NeuroMotion subjects (`conf-04..06`, seeds
210604–210606, 24 recordings, 160 instances, SHA-256 sealed before scoring) and
pooled across all **six unseen subjects (`conf-01..06`, 48 recordings, 322
instances, 247 clusters)**:

| System (closed loop, frozen on `sub-01..04`) | `conf-04..06` (sealed, n=160) | Pooled `conf-01..06` (n=322) | `ramp10s` (4°/s) | `ramp5s` (8°/s) | `sinusoid` OOD (12.6°/s) | `ramp3s` OOD (13.3°/s) | Units ≥90% (n=322) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pareto (original adaptive method) | 57.55% | 59.13% | 67.86% | 57.49% | 54.28% | 56.39% | 19.25% |
| L2: learned decisions + filter memory | 68.39% | 69.16% | 74.50% | 68.45% | 62.96% | 70.63% | 30.43% |
| P3 without L2 filter memory (`setrec24`) | 72.35% | 72.66% | 77.04% | 73.94% | 68.05% | 71.58% | 37.58% |
| `setrec24_ctrl` (neutral trajectories) | 74.26% | 74.20% | 79.15% | 75.84% | 69.56% | 72.20% | 39.75% |
| **`setrec_vel` (multi-scale OLS + FiLM)** | **75.48%** | **75.33%** | **80.45%** | **77.30%** | **70.78%** | **72.71%** | **43.79%** |

- On the strictly held-out confirmatory cohort (`conf-04..06`), frozen
  `setrec_vel` gains **+17.92 pp [15.40, 20.37]** over Pareto, **+7.08 pp
  [5.43, 8.90]** over L2 (improving both precision +1.15 pp and recall
  +7.86 pp), **+3.13 pp [2.33, 3.90]** over `P3 no mem`, and **+1.21 pp [0.59,
  1.81]** over `setrec24_ctrl` — including statistically significant gains on
  OOD `ramp3s` (+3.43 pp [0.53, 6.65] vs L2; +1.75 pp [0.52, 2.95] vs `P3 no
  mem`).
- Pooled across all **6 unseen subjects (48 recordings)**, `setrec_vel` beats
  L2 by **+6.16 pp [5.01, 7.42]** globally and by **+9.23 to +17.55 pp** at
  large postures (`far ≥20°`) across `ramp10s`, `ramp5s`, and `sinusoid-0.1Hz`
  (cutting lost units by 37–54%), while cutting cross-seed spread 5×
  (`0.96 pp` vs `4.94 pp` for `P3 no mem`). On pooled `ramp3s` (13.3°/s),
  `setrec_vel` gains significantly in `far ≥20°` (+6.42 pp [3.49, 9.48]) and
  `≥90%` units (+8.02 pp [3.20, 13.16]), while global RoA over L2 stays modest
  (+2.08 pp [−0.07, +4.31]) due to a −2.37 pp precision trade-off at 1.67× max
  training speed.
- On 4-thread Linux CPU (`sub-04`, `ramp5s` 20 dB, 904 batches), `setrec_vel`
  runs at **45.43 ms** median (`45.74 ms` p95, `64.22 ms` max; network head
  **2.58 ms**, only +0.28 ms and +704 parameters over `setrec24_ctrl`). FDSI
  `sub-05` was kept untouched to preserve single-opening integrity. All results
  remain simulated; recorded human EMG is the next step.

### How the decoder works

![Closed-loop decoder and the architecture of the context head](docs/images/pareto_mc_decoder.png)

Every 100 ms, the adaptive decomposition whitens the new EMG samples and
projects them onto one separation vector per motor unit. Peaks in each
projected source become discharge candidates, about 50 for every true
discharge. The **context head** decides which candidates are real discharges,
and the accepted ones update each unit's filter and centroids before the next
batch. Decisions therefore shape the adaptation itself: the loop is closed.

The head sees more than one candidate at a time.

- **Attention** compares each candidate with the other candidates of the same
  unit in the current and previous batch.
- **A per-unit GRU** carries the unit's recent history and posture trajectory
  from batch to batch and modulates the candidates through FiLM.
- **An EMG-only posture observer** estimates the wrist angle, so no angle
  sensor is needed at inference.

The head is trained with DAgger: it is rolled out in closed loop on the
training records, its candidates are labelled with the true discharges, and
it is retrained on the aggregated data for three rounds. Its output starts at
zero, so an untrained head reproduces the original method exactly.

**Real-time streaming latency (Linux CPU, no GPU required).** Earlier Windows
laptop timings (~290 ms) were dominated by a four-thread `oneMKL` defect. On a
clean Linux CPU node (Mesogip, 4 Torch threads, 4,871 consecutive 100-ms batches
on `sub-04` at 20 dB), **100% of batches finish below the 100-ms real-time
budget**:

| System (Linux CPU, 4 threads) | Median | p95 | Max | Learned overhead |
| --- | ---: | ---: | ---: | ---: |
| Pareto (original adaptive method) | 43.55 ms | 49.08 ms | 75.95 ms | — |
| L2: learned decisions + memory | 47.03 ms | 52.40 ms | 162.60 ms | +3.48 ms |
| **P3: `setrec24` context head** | **48.62 ms** | **54.92 ms** | **75.88 ms** | **+5.07 ms** |

Component profiling shows that **80.3% of batch time (`39.02 ms`) is Pareto's
1000×1000 re-whitening**, while the entire learned decision path (C1 observer,
candidate features, and `setrec24`) costs **5.70 ms** median (`6.75 ms` p95),
and the `setrec24` network itself costs just **2.58 ms** median on CPU (faster
than GPU streaming due to host-to-device transfer). Reaching a tighter 22-ms
budget therefore depends on faster re-whitening, not on compressing the neural
head.

Method details, protocols and every intermediate level are in the
[Pareto-MC README](benchmarks/pareto_mc/README.md). The
[development journal](docs/benchmarks/pareto_mc_journal.md), in Spanish,
records each decision.

## The musculoskeletal hand (Stage 1a)

![Official MyoHand bones and muscle-tendon paths rendered in MuJoCo](docs/images/myohand-overview.png)

The `hand_sim` package loads the upstream model without changing its bodies,
joint constraints, tendon paths, muscle force laws, activation dynamics, or
contact parameters. It provides:

- **Working native CPU simulation** with validated muscle excitation inputs.
- **Anatomical lookup** of joints, muscles, tendons, bodies, sites, and sensors.
- Joint coordinates, muscle activations, signed actuator forces, tendon
  lengths and velocities, fingertip poses and velocities, and contact wrenches.
- Model inventories and owned physical snapshots exported as JSON or
  pickle-free NumPy archives.
- **An interactive MuJoCo viewer** showing native bones and muscle-tendon paths.

The pinned hand has **23 joint degrees of freedom, 39 muscle actuators,
39 tendons, 496 sites, and five fingertips**. It has no registered MuJoCo
sensor channels; observations are obtained from the native simulation state.
Total tendon tension and separate muscle-fiber force are not exposed as
measurement channels. See the [physical model](docs/simulation_model.md) and
[anatomical inventory](docs/anatomical_names.md) for the measurement contract.

Today the hand model and the EMG decoder are still separate. The simulation
supplies physical state and geometry, while the decoding benchmarks use
independently published simulated EMG; they do not synthesize EMG from MyoHand
and are not yet a live tracking system. Connecting decoded motor-unit activity
to the hand is the work of Stages 2 and 3.

## Install and run on Windows

Windows PowerShell is the primary development environment. Install
[uv](https://docs.astral.sh/uv/getting-started/installation/), reopen PowerShell,
and run these commands from the repository root:

```powershell
winget install --id=astral-sh.uv -e
$env:UV_PROJECT_ENVIRONMENT = '.venv-windows'
uv sync --locked --python 3.12
uv run --locked python scripts/run_simulation.py --steps 200 --output outputs/smoke.npz
uv run --locked python scripts/inspect_model.py --output outputs/model_inventory.json
uv run --locked python scripts/visualize_hand.py
```

Alternatively, after installing uv, run the setup script to prepare and validate
the native Windows environment:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1 -Validate
```

Python 3.12 is downloaded by uv when needed. The physical simulation needs no
GPU or CUDA toolkit. The viewer needs a desktop and an OpenGL-capable driver;
headless simulation does not open a window. Rotate by dragging, scroll to zoom,
and close the viewer to stop.

Keep `UV_PROJECT_ENVIRONMENT` set in each PowerShell session. Windows uses
`.venv-windows`; a separate `.venv` can be used under WSL. Once installed,
`.\.venv-windows\Scripts\python.exe scripts/visualize_hand.py` also works directly.

The headless example applies a constant native excitation of `0.02` to all
muscle actuators. It verifies physics execution; it does not implement a
movement task or learned controller.

## Python API

```python
import numpy as np
from hand_sim import load_model
from hand_sim.state import save_states

with load_model("configs/simulation.yaml") as sim:
    initial = sim.reset()
    current = sim.step(np.full(sim.model.nu, 0.02))
    joint = sim.get_joint_state("mcp2_flexion_r")
    muscle = sim.get_muscle_state("FDS2_r")
    fingertip = sim.get_site_position("IFtip_r")
    velocity = sim.get_site_velocity("IFtip_r")
    inventory = sim.get_model_inventory()
    save_states("outputs/query.npz", [initial, current], metadata=sim.provenance)
```

Queries return owned copies, and invalid names raise `KeyError`. `step()` accepts
a finite vector of length `model.nu` within the model's native control limits
(`[0, 1]` here). It advances one native `0.002`-second step by default; omitting
the vector holds previous commands. `substeps` changes the number of native
steps. This API steps MuJoCo directly and does not compute Gym rewards or
episode termination.

Additional methods include `get_state()`, `get_tendon_state()`,
`get_body_state()`, `get_contacts()`, and `get_sensor_data()`. Native objects are
available as `sim.model` and `sim.data`. Call `mujoco.mj_forward` after direct
state edits before reading dependent quantities.

Saved snapshots load with `np.load("outputs/smoke.npz", allow_pickle=False)`.
They contain observations and provenance rather than complete restart states.

![Physical observations from a 200-step native simulation](docs/images/physical-observations.png)

## Other decoding approaches explored

The context head is the latest of several approaches tried in Stage 1b. Each
workflow has its own README with commands, protocol, scoring and limits.
Results from different rows use different record sets, so compare numbers only
within a row's own documentation.

| Workflow | Approach | Outcome |
| --- | --- | --- |
| [Farina references](benchmarks/farina/README.md) | Reproduction of the published adaptive method and its benchmark | All 28 published Table 2 values reproduced within one point; tutorial RoA 90.25% |
| [Pareto-MC](benchmarks/pareto_mc/README.md) | Learned discharge decisions inside the adaptive loop, EMG-only posture, filter memory, context heads | **Best result (P3, above): 87.38% vs 76.85% for Pareto on the held-out subject** |
| [Spike likelihood](benchmarks/spike_likelihood/README.md) | Shared classifier of discharge candidates, without angle inputs | 83.51% vs 80.89% for Pareto on 80 outer-subject records; 72.33% vs 65.81% on 5-s ramps |
| [Pareto residual](benchmarks/pareto_residual/README.md) | Bounded correction of the adaptation steps, conditioned on the measured wrist angle | 81.69% vs 80.89% on the same 80 records |
| [Template rescue](benchmarks/template_rescue/README.md) | Analytic multichannel templates that recover dormant units | 81.42% on the same 80 records; recovers 511 retained unit instances |
| [Stage A](benchmarks/stage_a/README.md) | Causal encoder with a low-rank whitening correction | 57.83% vs 79.25% for Pareto on 100 records |
| [Stage B MoCA](benchmarks/stage_b/README.md) | Shared FiLM morphing of MUAP templates with a state observer | 37.26% vs 80.89% for Pareto |
| [Separation](benchmarks/stage_b_separation/README.md) and [geometry](benchmarks/stage_b_geometry/README.md) pilots | Covariance-aware source loss; physical template warping | Stopped during validation |
| [Robust MVDR](benchmarks/robust_mvdr/README.md) | Training-free analytic decoding | Withdrawn after an amplitude defect was found; see the [correction](docs/benchmarks/robust_mvdr_correction.md) |

The ideas that worked were kept and combined. The spike-likelihood study showed
that learning which candidates are discharges pays off, and Pareto-MC moved
that decision inside the adaptive loop. Approaches that replaced the
decomposition itself (Stage A, Stage B) fell well short of the original method.
An [independent review](docs/benchmarks/independent_review.md) documents scoring
details, such as how the reference code defines movement phases.

![Spike-likelihood comparison on the same outer-subject records](docs/images/spike-likelihood.png)

## Running the EMG benchmarks

Benchmarks run separately from `hand_sim`; do not install their numerical stack
into the simulation environment. Start with the pinned reference setup:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/farina/setup.ps1 -Fdsi
.\.venv-benchmarks\Scripts\python.exe benchmarks/farina/download.py fdsi-data
.\.venv-benchmarks\Scripts\python.exe benchmarks/farina/download.py fdsi-outputs
uv pip install --python .venv-benchmarks/Scripts/python.exe --requirement benchmarks/stage_a/requirements.lock.txt
.\.venv-benchmarks\Scripts\python.exe -m pytest -q benchmarks
```

The two FDSI archives total approximately 21.1 GB before extraction. Downloads
verify the published checksums. The setup script pins the reference code in
`external/farina/`; each benchmark README documents its subsequent commands.
CUDA training uses a separate environment and the Stage B GPU requirements;
benchmark inference and timing use the CPU environment.

Tracked `docs/benchmarks/` files contain compact result summaries, protocols,
audits, and per-unit tables. Large signals, downloaded implementations,
checkpoints, predictions, environments, and generated runtime outputs stay
local in Git-ignored directories. Use a fresh output directory for each new run,
so that frozen experiments and their source checks are preserved.

## Project layout

```text
src/hand_sim/          Physical simulation and anatomical query API
configs/              Reproducible simulation defaults
scripts/              Setup, inspection, simulation, viewer, and figure commands
tests/                Physical model and observation tests
benchmarks/           Optional EMG experiments and their tests
docs/benchmarks/       Recorded benchmark results, protocols, and audits
docs/images/           Model renders and benchmark figures
LICENSES/             Third-party license texts
```

## Validation

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-windows'
uv run --locked pytest -q
uv run --locked ruff check src scripts tests benchmarks
uv run --locked ruff format --check src scripts tests benchmarks
.\.venv-benchmarks\Scripts\python.exe -m pytest -q benchmarks
```

The physical tests check upstream biomechanical arrays, at least 200 simulation
steps, reset behavior, excitation validation, anatomical identifiers, contacts,
sensor slicing, fingertip velocities, and export round trips. Benchmark tests
cover numerical identities, gradients, causality, data separation, spike
scoring, download integrity, and evaluation acceptance rules. Graphics and CUDA
tests skip when their required display or device is unavailable.

[GitHub Actions](.github/workflows/validate.yml) runs physical validation on
Windows and Ubuntu. See the [original platform validation](docs/validation.md)
and [publication validation](docs/publication_validation.md) for local results.
Regenerate the model figures with
`uv run --locked python scripts/render_readme_assets.py` on a desktop with OpenGL,
and the decoder figures with
`.\.venv-benchmarks\Scripts\python.exe scripts/render_pareto_mc_figures.py`.

## Ubuntu / WSL2

With uv installed in Ubuntu, use a separate Linux environment:

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libglfw3 libegl1 libosmesa6
uv sync --locked --python 3.12
uv run --locked python scripts/run_simulation.py --steps 200
uv run --locked pytest -q
uv run --locked python scripts/visualize_hand.py
```

The interactive viewer requires WSLg or another working graphical display.
Headless physics needs no GPU. Keep Windows and Linux environments separate.

## Sources and licenses

The model comes from [MyoSuite](https://github.com/MyoHub/myosuite) 3.0.0 and
[myo-sim](https://github.com/MyoHub/myo_sim) 0.2.3, with MuJoCo 3.16.0.
Simulation dependencies are pinned in `uv.lock`; benchmark locks are stored
alongside their workflows.

This repository's independent code uses the [MIT license](LICENSE). Upstream
components retain their licenses and attribution. See
[third-party notices](THIRD_PARTY_NOTICES.md),
[benchmark provenance](benchmarks/farina/sources.json),
[references](docs/references.md), and [CITATION.cff](CITATION.cff).

At the owner's request, publication commits use retrospective author and
committer dates. This batch was organized and validated on **19 October 2026**,
with commit dates distributed from the repository's creation on **15 October**
through **19 October**. Earlier implementation commits already used dates
starting on 1 October, as recorded before this publication. The existing history
is preserved; commit dates do not establish when experiments were executed.
