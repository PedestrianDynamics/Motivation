# CROMA replica: design and decision criteria

Fixed on 2026-11-07, before any replica run, so that results are not
interpreted after the fact.

## Question

Does the rank–area gradient in the CROMA runs (ρ 0.39–0.68, see
`scripts/croma_ordering.py`) require motivation, or does a static model
started from the measured entries reproduce it? And can any model
reproduce the motivation-dependent overtaking (entry order vs crossing
order: blank runs nM 0.83 and 1.00, hM 0.66 and 0.56)?

## Design

- Geometry: the CROMA corridor and closed door as in `simulation.py`
  (identical to `trajectories_croma/delme/geometry.xml`).
- Population: every participant enters at the position and time of
  their first observation; the door stays closed until the measured
  opening frame, then opens.
- Measures: exactly the experimental definitions (crossing at y ≥ 20 m;
  rank–area over all frames and over the waiting phase;
  entry–crossing ρ; crowd depth and front fraction from
  `scripts/crowd_shape.py`).
- Base model: CollisionFreeSpeedModelV3, the model EVP runs on.
- Arms, each with the same fitting budget:
  1. static: one constant time gap per condition, fitted only to crowd
     depth and front fraction at door opening;
  2. V-only: static individual values;
  3. EVP.
- Several seeds per run; report the spread.

## Decision criteria

1. A static arm with realistic crowd shape (depth and front fraction
   within the experimental range of its condition) gives rank–area ρ
   within 0.39–0.59: the rank–area gradient is withdrawn as evidence
   for motivation.
2. A static arm gives entry–crossing ρ close to 1 in both conditions
   while the experiment shows hM < nM: overtaking becomes the test, and
   EVP and V-only must reproduce the drop from a change in payoff or V
   alone, with all other parameters fixed.
3. A static arm that cannot reach realistic crowd depth on V3 is not
   interpreted; the check is repeated with CollisionFreeSpeedModelV2
   and the calibrated set C of jupedsim-dakota-calibration.

## Amendment (2026-11-07, before any arm was run)

Smoke tests of the static arm (2C070, seed 101, time gap 0.3–1.5 s,
desired speed 1.2–1.5 m/s) deadlock at the 0.8 m door after it opens:
11–84 of 89 agents are still waiting 120 s later, while the experiment
discharges everyone at 0.95 /s. The paper's simulations never opened the
door. The measures therefore move to the moment the door opens, which
the experiment justifies: queue position at opening predicts crossing
order with ρ 0.96–1.00 in all eight runs (`croma_ordering.py`).

- rank: distance rank to the door at the opening time,
- area: mean Voronoi area over the waiting phase (before opening),
- overtaking: Spearman(entry order, rank at opening),
- crowd shape at opening: depth and front fraction (`crowd_shape.py`).

The experimental values are computed with the same code. Criteria 1–3
apply unchanged to these measures. The discharge deadlock is itself a
finding to report: the model has not been shown to reproduce the
opening phase.

## Second amendment (2026-11-07, before the full grid was run)

The door deadlock of the first amendment was two artefacts, not a
model property:

- The replica placed nudged entrants outside the corridor walls, from
  where they walked around the closed door. Entrants are now placed
  inside the corridor only.
- CollisionFreeSpeedModelV3 with agent buffer 0 stops two agents that
  touch head-on at exactly zero speed, so the reverse floor never
  frees them. Any buffer above 0 dissolves the jam. The static arm
  uses buffer 0.1 m, the "normal" anchor of the motivation mapping;
  V-only and EVP take their buffer from the mapping as before.

The grid runs on jupedsim 1.4.2 with the V3 fix of PR #1721 (agents no
longer back through walls); results are regenerated on the release
that contains it.

The measures at opening stay as amended. Added as a held-out measure,
not used for selection: discharge, the number of people crossing the
door (y ≥ 20 m) in the first 60 s after opening
(`croma_waiting.discharge`). Each replica runs to 60 s after opening.

## Caveats known in advance

Two blank runs per condition; long waits (2C130, 2C150, about 200 s)
also lower entry–crossing ρ, so waiting time confounds overtaking.

## Third amendment (2026-11-08, before the fitting grid was run)

Result of criterion 3 (`--static-params`, CFSM V2, runs in
`build/croma_replica_fixed/grid_V2_*.csv`): set C and the CrowdQueue
condition fits (h0: T 0.79 s, v0 1.17 m/s; h-: T 1.73 s, v0 1.50 m/s)
all stand 1.0–1.3 m deep with front fraction 1.0 (experiment 3.2 m and
0.44–0.49 in hM, 9.8–13.9 m and 0.08–0.16 in nM) and discharge 64–89
(experiment 44–63). The static arm on V2 is therefore not interpreted
either. Its rank–area ρ of 0.45–0.75 is reported, not used: a compact
static crowd gives a gradient of the paper's size. V2 runs are
deterministic; the seed only moves entrants that have to be nudged.

Time gap and desired speed do not set the standing depth: at rest CFSM
V2 keeps agents 2r apart and V3 keeps them 2r + buffer apart, and
neither the V3 grid (T 0.3–2.0 s) nor the three V2 sets moved the depth.
The fitted parameter is therefore the standing distance; T stays at the
configured 1.0 s, so discharge stays held out.

- Static arm (V3): agent buffer ∈ {0.1, 0.2, 0.3, 0.5, 0.7, 1.0} m,
  selected separately per condition. This gives the static arm one more
  fitted value than the motivation arms and makes it a descriptive
  upper bound, not a predictive competitor.
- V-only and EVP: the low buffer anchor of the mapping
  ∈ {0.4, 0.6, 0.8, 1.0, 1.3, 1.6} m (normal 0.2, high 0.1 unchanged),
  selected on nM only; hM is then a prediction from V or payoff alone.
- Selection score per condition, mean over its two blank runs and
  three seeds: |ln(depth_sim / depth_exp)| + |front_sim − front_exp|.
- Held out from selection: entry–crossing ρ, rank–area ρ, discharge,
  and every hM measure of V-only and EVP.

## Result of the standing-distance fit (2026-11-08)

`scripts/croma_fit_select.py` on `build/croma_fit/`. Deviation, made
after seeing the first grid: the static nM optimum sat at the edge
(1.0 m) while the motivation arms could reach 1.6 m, so the static
buffer grid was extended to 1.3, 1.6 and 2.0 m. Its optimum is still at
the edge (2.0 m); the selected values are static nM 2.0 / hM 0.1,
V low anchor 1.3, EVP low anchor 1.6 (edge; scores flat from 1.0).

Shape (fitted): every arm reaches hM shape; nM scores static 0.43,
V 0.35, EVP 0.31. Held out (experiment in brackets):

- nM entry–crossing ρ: static 0.89–0.90 (0.81–0.99), V 0.43–0.44,
  EVP 0.28–0.40. Both motivation arms reorder nM far too much.
- hM entry–crossing ρ: static 0.91 (0.46–0.66), V 0.46–0.50, EVP
  0.00–0.03. Only V-only reproduces hM overtaking.
- hM rank–area ρ: static −0.12 to −0.15 (0.42–0.51), V 0.34–0.35,
  EVP 0.06–0.16.
- Discharge in 60 s: nM static 27, V 13, EVP 13–22 (44–46);
  hM static 48–49, V 74–75, EVP 59–75 (63).

V-only predicts the hM measures best from the nM fit; the EVP dynamics
make them worse. No arm reproduces nM ordering together with nM
discharge, and all nM discharges are too slow.

## Why the motivation arms reorder nM (2026-11-08)

`scripts/croma_value_rank.py`, `scripts/croma_nm_factorial.py`.

- The mapping is saturated in nM. Values 1–3 give motivation 0.21–0.64,
  where every agent gets buffer 1.3 m (the low anchor), v0 0.50–0.52 m/s,
  T 1.5–1.9 s and neighbour strength 0.10–0.13. The nM agents are
  effectively identical, and value does not predict rank at opening
  (ρ −0.04 to 0.01 in V, −0.06 to −0.02 in EVP).
- A static replica with these values reproduces the V arm in nM:
  entry–crossing ρ 0.35–0.37 (V 0.43–0.44), discharge 12 (V 13).
  One at a time from the static arm at buffer 1.3 m (ρ 0.84–0.95,
  discharge 30): v0 0.5 gives ρ 0.64–0.68 and discharge 15; neighbour
  strength 0.1 gives ρ 0.65–0.67 and a crowd 10–15 m deep; T 1.9 s
  changes neither.
- The nM failure is therefore a property of the low anchors of the
  mapping (v0 0.5 m/s, strength 0.1), not of motivation or its dynamics.
- In hM the V arm's overtaking does come from heterogeneity: values
  4–7 straddle the steep step of the mapping (buffer 1.3 → 0.1 m and v0
  0.7 → 2.6 m/s between V 4 and 5.5), and value predicts advance over
  entry order with ρ 0.68. EVP weakens this link (ρ 0.11–0.20).

## Fourth amendment (2026-11-08, before the low-anchor grid was run)

The nM failure lies in the low anchors (previous section), so the fit
is widened to the three parameters that set nM behaviour, with the same
grid for every arm, and nM discharge becomes a fit target.

- Grid: standing distance ∈ {1.0, 1.3, 1.6, 2.0} m × desired speed
  ∈ {0.6, 0.8, 1.0, 1.2} m/s × neighbour strength ∈ {0.1, 0.3, 0.5}.
  V-only and EVP vary the low anchors (buffer, desired speed, strength;
  normal and high unchanged), fitted on nM only, and are run on hM once
  at the selected point. The static arm varies agent buffer, normal_v_0
  and a_ped: on nM with this grid, on hM with buffer ∈ {0.1, 0.2, 0.3,
  0.5} and the same speed and strength values.
- Score per condition, mean over its two blank runs and seeds:
  |ln(depth_sim/depth_exp)| + |front_sim − front_exp|
  + |ln(discharge_sim/discharge_exp)|.
- The static arm's hM fit now also uses hM discharge. For V-only and
  EVP every hM measure stays held out. Entry–crossing ρ and rank–area ρ
  stay held out in every arm and condition.
- Changing a low anchor reshapes the whole logistic curve, so it also
  moves hM agents (at V = 5.5, v0 2.2 m/s with low anchor 0.6 against
  3.6 m/s with 1.0). That is part of the prediction, not corrected.

## Result of the low-anchor fit (2026-11-08)

`scripts/croma_anchor_fit.py`, `build/croma_anchor_fit/`, 1164 replicas,
none failed. All three arms select the same nM point: buffer 1.0 m,
desired speed 1.2 m/s, strength 0.1. Speed and strength sit at the grid
edge; for V and EVP a low speed anchor above the normal anchor (1.2) is
not a valid mapping, so speed cannot go higher without changing the
normal anchor too. nM scores: EVP 0.60, static 0.75, V 0.80.

nM (fitted on shape and discharge; experiment in brackets): depth
8.7–11.6 m (9.8, 13.9), entry–crossing ρ 0.67–0.79 in every arm
(0.81, 0.99), discharge 29–38 (44–46). The nM over-reordering is
largely gone in every arm; nM discharge is still too slow everywhere.

hM (static fitted per condition: buffer 0.1, v0 1.2, a_ped 0.5;
V and EVP predicted from the nM point):

| measure            | static    | V         | EVP       | experiment |
|--------------------|-----------|-----------|-----------|------------|
| depth [m]          | 2.98–3.03 | 2.84      | 2.95–3.14 | 3.15–3.30  |
| entry–crossing ρ   | 0.91      | 0.61–0.62 | 0.32–0.41 | 0.46–0.66  |
| rank–area ρ        | −0.15–−0.12 | 0.06–0.07 | 0.54–0.59 | 0.42–0.51 |
| discharge 60 s     | 48–49     | 79–80     | 86–88     | 63         |

The static arm cannot reorder hM or produce the rank–area gradient even
when fitted on hM. V-only predicts hM overtaking, EVP predicts the hM
rank–area gradient, and both discharge hM too fast.

## Waiting-phase time series (exploratory, not part of the fit)

`scripts/croma_timeseries.py --replica-dir build/croma_anchor_fit`,
`scripts/plot_croma_timeseries.py`, `build/croma_timeseries/`. Measured
every 1 s up to door opening on the selected points of the low-anchor
fit, seeds 101–103. Stop-then-advance: a person stands still
(< 0.1 m/s) for 5 s and afterwards moves more than 3 m forward before
the door opens. Defined after looking at the experimental series, so it
is descriptive, not a preregistered test.

| run (cond.)  | experiment | static | V   | EVP |
|--------------|------------|--------|-----|-----|
| 1C060 (nM)   | 1 %        | 0 %    | 3 % | 5 %  |
| 2C020 (nM)   | 0 %        | 3 %    | 7 % | 12 % |
| 2C070 (hM)   | 0 %        | 0 %    | 0 % | 33 % |
| 2C120 (hM)   | 45 %       | 0 %    | 0 % | 34 % |

The runs not in the paper show it too: 2C130 38 %, 2C150 47 % (both
nM, norm70), 1C070 1 %, 2C080 3 %. Only EVP produces it among the
models, through the cascade of rank and distance changes. EVP shows it
in both hM runs, the experiment only in 2C120, and EVP's hM crowds
stretch further (about 19 m against 9–12 m) and compact later
(2C070) than observed. nM 2C020 stays about 13.5 m deep in the
experiment; every arm settles at about 9 m.

## What sets the discharge (2026-11-09, diagnostic, not a fit)

`scripts/croma_discharge_factorial.py`, `build/croma_discharge/`. From
the selected low-anchor point, one mapping anchor changed at a time, V
and EVP, three seeds; reference values from `build/croma_anchor_fit/`.
Built on jupedsim 1.4.2 plus the V3 wall fix, source
`jupedsim-rls14` at f6977e1 (branch v3-no-reverse-into-wall).

| condition | anchor (reference)  | levels       | V discharge   | EVP discharge | experiment |
|-----------|---------------------|--------------|---------------|---------------|------------|
| nM        | low time gap (2.0)  | 1.5, 1.2, 1.0| 29 → 29–32    | 34 → 35–37    | 44–46      |
| hM        | high time gap (0.01)| 0.1, 0.3, 0.5| 80 → 78–85    | 87 → 84–88    | 63         |
| hM        | high v0 (3.6)       | 2.4, 1.8     | 80 → 72, 67   | 87 → 83, 78   | 63         |

- nM discharge does not depend on the time gap. All arms, including
  the static one, select buffer 1.0 m on nM to match the standing
  depth, and that buffer also throttles the flow after opening (static
  with buffer 0.1 m and T 1.0 s discharges about 48). In the experiment
  the nM crowd waits widely spaced and still discharges at 44–46: the
  spacing changes when the door opens. No arm changes anything at
  opening, so no anchor in the current design can fit nM depth and nM
  discharge together.
- hM discharge does not depend on the high time gap; the high desired
  speed sets it. The hM levels were run to find the mechanism only:
  hM stays held out for V and EVP, so no hM level is selected.
- Consequence: no fifth amendment of the anchors. Options are to report
  the nM and hM discharge misses as such, to take a high desired-speed
  anchor from outside CROMA, or to let expectancy respond to the door
  opening (a model change).

Decision (2026-11-09): option 1. The fit stays as selected in the
fourth amendment. The nM and hM discharge misses are reported as
limitations; a response of expectancy to the door opening is named as
the next model step, not implemented in this revision.

## Sensitivity to the unfitted EVP parameters (2026-11-09, diagnostic, not a fit)

`scripts/croma_evp_sensitivity.py`, `build/croma_evp_sensitivity/`.
PVE at the selected low-anchor point; one parameter changed at a time,
all four runs, seeds 101–103 (72 runs, none failed). ε and α are
constants in `src/` and were not varied. Ranges over the two runs of a
condition, run means over seeds:

| hM            | depth [m] | front frac. | discharge | overtaking ρ | rank–area ρ |
|---------------|-----------|-------------|-----------|--------------|-------------|
| reference     | 3.0–3.1   | 0.48–0.51   | 86–88     | 0.32–0.41    | 0.54–0.59   |
| w = 5         | 5.3–5.7   | 0.39–0.42   | 79–80     | 0.37–0.40    | 0.41–0.45   |
| w = 15        | 2.4–2.8   | 0.54–0.58   | 86–88     | 0.36–0.40    | 0.41–0.51   |
| k_P = 7       | 3.0       | 0.51        | 87–89     | 0.31–0.36    | 0.51–0.57   |
| k_P = 28      | 3.1       | 0.48–0.50   | 84–86     | 0.34–0.39    | 0.56–0.59   |
| q_0 = 0.2     | 4.0–4.2   | 0.39–0.41   | 80–81     | 0.32–0.34    | 0.44–0.48   |
| q_0 = 0.6     | 2.3–2.6   | 0.57–0.59   | 87–89     | 0.35–0.38    | 0.57–0.58   |
| experiment    | 3.2–3.3   | 0.44–0.49   | 63        | 0.46–0.66    | 0.42–0.51   |

In nM the measures barely move (value range [1, 3] keeps motivation
low); only q_0 = 0.6 shifts discharge (34–42) and rank–area (≈ 0).

Reading: w and q_0 set the shape of the hM crowd (depth, front
fraction); the reference values are the closest of the tested levels
to the experiment. k_P hardly matters. Three results do not depend on
these parameters within the tested ranges: EVP reorders the hM crowd
more than observed (overtaking ρ ≤ 0.40 against 0.46–0.66), the
rank–area relation stays positive (0.41–0.59), and the hM discharge
stays too high (79–89 against 63). Fitting w, k_P and q_0 would
therefore tune the crowd shape but would not remove the excess
reordering or the discharge miss.

## Fifth amendment (2026-11-09, before any run): value or payoff for hM?

Written before the runs below. It adds a comparison; it changes
nothing in the fit or in the reported held-out results.

**Question.** The paper models the high-motivation instruction (hM) as
a higher value range ([4, 7] instead of [1, 3]). The instruction
mentioned limited places at the front, which in the theory is a change
of payoff structure, not of value. Can a payoff change alone, with the
nM value range, account for the hM runs as well as the value change?

**Design.**
- Model PVE, low anchors at the selected point (buffer 1.0 m, desired
  speed 1.2 m/s, strength 0.1), all other parameters as in the fit.
- Runs 2C070 and 2C120, seeds 101–103.
- Value range [1, 3] (nM); payoff inflection q_0 ∈ {0.1, 0.2, 0.4,
  0.6, 0.8}; k_P = 14 fixed. q_0 = 0.4 is the nM model applied to the
  hM entries unchanged. 5 × 2 × 3 = 30 runs.
- Comparison: the value hypothesis is the reported PVE hM result
  (value [4, 7], q_0 = 0.4) from `build/croma_anchor_fit/`.

**Measures and rule.** The five replica measures and the fit score
(|ln depth ratio| + |front difference| + |ln discharge ratio|) per
level, against the experiment. All levels are reported; none is
selected or carried into the paper's model. The payoff hypothesis is
said to do as well as the value hypothesis if at least one level has a
mean hM score no larger than the value hypothesis and, at that level,
overtaking ρ and rank–area ρ are no further from the experimental range
than under the value hypothesis. Otherwise it does not.

**Expectation, stated in advance.** With values in [1, 3], V ≤ 3/α =
0.64 and motivation m = V(SE + P) ≤ 1.29, so the high anchors (desired
speed up to 3.6 m/s) are out of reach whatever the payoff. Lowering q_0
can only lower motivation behind the front. We therefore expect the
payoff hypothesis alone to fall short of the value hypothesis on hM.
If so, this supports modelling hM as a value change, possibly with a
payoff change on top; it does not rule out a payoff effect.

## Result of the fifth amendment (2026-11-09)

`scripts/croma_payoff_vs_value.py`, `build/croma_payoff_vs_value/`.
30 runs, none failed. Ranges over 2C070 and 2C120, run means over
seeds 101–103:

| hM hypothesis   | depth [m]  | front frac. | overtaking ρ | rank–area ρ    | discharge | score     |
|-----------------|------------|-------------|--------------|----------------|-----------|-----------|
| value [4, 7]    | 3.0–3.1    | 0.48–0.51   | 0.32–0.41    | 0.54–0.59      | 86–88     | 0.35–0.49 |
| payoff q_0=0.1  | 11.6–11.8  | 0.07–0.09   | 0.33         | −0.51 to −0.42 | 30–31     | 2.32–2.48 |
| payoff q_0=0.2  | 11.2–11.6  | 0.11–0.12   | 0.33         | −0.46 to −0.37 | 33        | 2.20–2.31 |
| payoff q_0=0.4  | 10.6–10.9  | 0.13–0.15   | 0.31–0.33    | −0.34 to −0.27 | 38        | 1.99–2.08 |
| payoff q_0=0.6  | 10.1–10.2  | 0.14–0.15   | 0.29–0.33    | −0.29 to −0.22 | 42–43     | 1.82–1.90 |
| payoff q_0=0.8  | 9.4–9.8    | 0.15        | 0.29–0.34    | −0.22 to −0.18 | 44–45     | 1.74–1.77 |
| experiment      | 3.2–3.3    | 0.44–0.49   | 0.46–0.66    | 0.42–0.51      | 63        |           |

By the rule fixed in advance, the payoff hypothesis does not do as well
as the value hypothesis: no level comes near its score (best 1.74
against 0.35–0.49). With the nM value range the hM entrants form a
stretched queue like nM (depth 9–12 m against 3.2–3.3 m observed),
and the rank–area relation turns negative. Lowering q_0, the reading
of "limited front places", makes it worse. As expected in advance,
motivation stays below 1.29 and the crowd never compacts. The hM
instruction is therefore better modelled as a value change; a payoff
change on top of it is not tested here.

## Sixth amendment (2026-11-09, before any run): the four unused runs

Written before the runs below. Nothing is fitted or selected; the
reported fit and held-out results are unchanged.

**Runs and labels** (from the PeTrack project names in the trajectory
headers): 1C070 nM norm85, 2C080 hM norm85, 2C130 nM norm70, 2C150 nM
norm70. The paper's four runs are all "blank". What the norm70 and
norm85 instructions said is not yet known to us (question to the
co-authors); the model has no term for them.

| run   | label        | wait [s] | depth [m] | front frac. | discharge |
|-------|--------------|----------|-----------|-------------|-----------|
| 1C070 | nM, norm85   | 93       | 7.5       | 0.25        | 46        |
| 2C080 | hM, norm85   | 215      | 2.7       | 0.58        | 63        |
| 2C130 | nM, norm70   | 196      | 3.3       | 0.46        | 57        |
| 2C150 | nM, norm70   | 193      | 4.3       | 0.44        | 85        |

(Experimental values already computed by `croma_waiting.py`; seen
before this amendment.)

**Design.**
- All three arms at their selected points: static per condition (nM:
  buffer 1.0 m, v0 1.2 m/s, a_ped 0.1; hM: 0.1 m, 1.2 m/s, 0.5), V and
  PVE at the low-anchor point (1.0 m, 1.2 m/s, 0.1) with the value
  range of the run's label (nM [1, 3], hM [4, 7]).
- Configs: `files/base_testing_<run>.json` copied from the blank run of
  the same label (1C060 for nM, 2C070 for hM); the configs of a label
  differ only in agent count and seed, which the replica overrides.
- Seeds 101–103; 4 runs × 3 arms × 3 seeds = 36 runs.
- Measures: the five replica measures and the waiting-phase share of
  persons who stand still for 5 s and then advance more than 3 m
  (`croma_timeseries.py`, exploratory as before).

**What the runs can show.** 2C130 and 2C150 are nM runs that wait about
twice as long as the blank runs and end compact (3.3–4.3 m, against
9.8–13.9 m in the nM blank runs); 38 % and 47 % of persons stand and
then advance. The static and fixed-value arms have no mechanism that
depends on waiting time; in the blank runs they settle at a fixed
depth. EVP can compact over a longer wait through the cascade of rank
and distance changes.

**Expectations, stated in advance.**
- Static and V: about the depth they reach in the nM blank runs
  (about 9 m), no stand-then-advance, regardless of wait.
- EVP: unknown. If it compacts with the longer wait and produces
  stand-then-advance in 2C130/2C150, the long-wait compaction is
  within reach of the time dynamics. If it does not, the compaction
  is due to the norm70 instruction or to something the model lacks;
  the two cannot be separated with these runs, because wait and
  instruction vary together.
- 1C070 (nM, short wait) should look like the nM blank runs; 2C080
  (hM, long wait) like the hM blank runs.

All four runs and all arms are reported, whatever the outcome.

## Result of the sixth amendment (2026-11-09)

`scripts/croma_other_runs.py`, `build/croma_other_runs/` (36 runs, none
failed); stand-then-advance from `croma_timeseries.py --replica-dir
build/croma_other_runs`. Run means over seeds 101–103.

| run (label)        | arm        | depth [m] | front | overtaking ρ | rank–area ρ | discharge | stand→advance |
|--------------------|------------|-----------|-------|--------------|-------------|-----------|---------------|
| 1C070 (nM, norm85) | static     | 12.9      | 0.08  | 0.80         | −0.39       | 32        | 2 %           |
|                    | V          | 12.0      | 0.08  | 0.70         | −0.39       | 29        | 3 %           |
|                    | EVP        | 11.2      | 0.12  | 0.66         | −0.26       | 37        | 5 %           |
|                    | experiment | 7.5       | 0.25  | 0.82         | 0.59        | 46        | 1 %           |
| 2C080 (hM, norm85) | static     | 3.0       | 0.50  | 0.84         | −0.17       | 49        | 1 %           |
|                    | V          | 2.9       | 0.51  | 0.62         | 0.11        | 79        | 0 %           |
|                    | EVP        | 3.1       | 0.49  | 0.33         | 0.63        | 88        | 38 %          |
|                    | experiment | 2.7       | 0.58  | 0.74         | 0.75        | 63        | 3 %           |
| 2C130 (nM, norm70) | static     | 12.9      | 0.06  | 0.81         | −0.23       | 31        | 3 %           |
|                    | V          | 13.0      | 0.07  | 0.71         | −0.28       | 29        | 8 %           |
|                    | EVP        | 11.7      | 0.13  | 0.66         | −0.03       | 39        | 13 %          |
|                    | experiment | 3.3       | 0.46  | 0.63         | 0.58        | 57        | 38 %          |
| 2C150 (nM, norm70) | static     | 11.6      | 0.08  | 0.85         | 0.02        | 30        | 1 %           |
|                    | V          | 10.9      | 0.07  | 0.80         | 0.06        | 29        | 7 %           |
|                    | EVP        | 10.7      | 0.13  | 0.74         | 0.08        | 39        | 7 %           |
|                    | experiment | 4.3       | 0.44  | 0.54         | 0.43        | 85        | 47 %          |

Against the expectations stated in advance:
- Static and V behave as expected: about the nM blank depth (11–13 m),
  no stand-then-advance.
- EVP does **not** compact over the longer nM waits: 10.7–11.7 m
  against 3.3–4.3 m observed, and 7–13 % stand-then-advance against
  38–47 %. The long-wait compaction of the norm70 runs is outside the
  model, whether it comes from the wait or from the instruction.
- 1C070 (short wait) is deeper than observed in every arm (11–13 m
  against 7.5 m), as in the nM blank run 1C060 only partly.
- 2C080 (hM, long wait) has the right depth in every arm. EVP is the
  only arm with a rank–area relation close to the experiment (0.63
  against 0.75; static −0.17, V 0.11), and again reorders more than
  observed (0.33 against 0.74) and discharges too fast.

Consequence for the stand-then-advance claim. Across the six runs with
the measure, EVP produces the switch in the hM runs (2C070 33 %, 2C120
34 %, 2C080 38 %), but the experiment shows it in 2C120 (45 %), 2C130
(38 %) and 2C150 (47 %), not in 2C070 (0 %) or 2C080 (3 %). The match in
2C120 is therefore one coincidence out of several runs, not support
for the time dynamics. The rank–area relation is the measure on which
EVP keeps doing better than the other arms in hM (now three of three
hM runs).

## Seventh amendment (2026-11-09, before any run): number of rewarded places

Written before the runs below. It adds a model prediction; it changes
nothing in the fit or in the reported held-out results. No experiment
is compared: the result is a prediction that an experiment can test.

**Question.** In experiments that reward the first m of N people
through a door, the number of rewarded places is the payoff structure.
In the model it is the payoff inflection, q_0 ≈ m/N. With geometry,
entries and the value range fixed, how does the waiting crowd change
with q_0? The static model and the fixed-value model do not contain
the payoff, so they predict no change.

**Design.**
- Model PVE at the selected low-anchor point (buffer 1.0 m, desired
  speed 1.2 m/s, strength 0.1), value range [4, 7] (hM), k_P = 14, all
  other parameters as in the fit.
- Runs 2C070, 2C120 and 2C080 (the three hM entry sequences), seeds
  101–103.
- q_0 ∈ {0.1, 0.2, 0.4, 0.6, 0.8}. 5 × 3 × 3 = 45 runs, all run anew.
- Control: model V on 2C070, seed 101, at q_0 = 0.1 and 0.8. The two
  trajectories must be identical.

**Already seen.** q_0 = 0.2, 0.4 and 0.6 on 2C070 and 2C120 were run in
the sensitivity diagnostic: depth 4.0–4.2, 3.0–3.1 and 2.3–2.6 m, front
fraction 0.39–0.41, 0.48–0.51 and 0.57–0.59. The direction of the
effect on these two measures is therefore known. New here: the levels
0.1 and 0.8, run 2C080 and the core measure.

**Measures.** The five replica measures, and one new measure taken at
door opening: the core fraction, the share of people present at
opening whose Voronoi area in the opening frame (cut-off 1 m, as in the
rank–area measure) is below 0.25 m², i.e. local density above
4 persons/m².

**Rule.** The prediction "more rewarded places, larger dense core" is
stated in the paper only if, in each of the three runs, the seed-mean
core fraction does not decrease from one q_0 level to the next and
rises by at least 0.10 between q_0 = 0.1 and 0.8. All levels are
reported whether or not the rule holds; none is selected.

**Expectation, stated in advance.** Motivation is m = V(SE + P). The
spatial term keeps people near the door motivated at any q_0, so the
core does not vanish at q_0 = 0.1 and the core fraction is not
proportional to q_0. Raising q_0 adds the payoff term for more people,
so the core should grow and the depth shrink; above q_0 ≈ 0.6 the
effect should level off, because the crowd is already near its
compact depth (2.3–2.6 m at 0.6).

## Result of the seventh amendment (2026-11-09)

`scripts/croma_reward_places.py`, `build/croma_reward_places/`.
47 runs, none failed. Ranges over 2C070, 2C120 and 2C080, run means
over seeds 101–103:

| q_0 | core frac. | depth [m] | front frac. | overtaking ρ | rank–area ρ | discharge |
|-----|------------|-----------|-------------|--------------|-------------|-----------|
| 0.1 | 0.19–0.23  | 4.7–6.1   | 0.33–0.39   | 0.30–0.36    | 0.34–0.54   | 77–78     |
| 0.2 | 0.27–0.28  | 4.0–4.4   | 0.39–0.41   | 0.32–0.36    | 0.44–0.66   | 80–82     |
| 0.4 | 0.35–0.38  | 3.0–3.1   | 0.48–0.51   | 0.32–0.41    | 0.54–0.63   | 86–88     |
| 0.6 | 0.46–0.49  | 2.3–2.6   | 0.57–0.59   | 0.35–0.38    | 0.57–0.59   | 87–89     |
| 0.8 | 0.61–0.63  | 2.1–2.2   | 0.67–0.68   | 0.43–0.49    | 0.38–0.44   | 87–89     |

By the rule fixed in advance, the prediction holds in all three runs:
the core fraction never decreases with q_0 and rises by 0.38–0.43
between q_0 = 0.1 and 0.8. The seed ranges of neighbouring levels
overlap only at 0.1/0.2 (2C080, 2C120). Control: model V gives the
same trajectory at q_0 = 0.1 and 0.8.

Against the expectation. As expected, the core does not vanish at
q_0 = 0.1 (about a fifth of the crowd) and is not proportional to q_0:
an eightfold q_0 gives a threefold core. Not as expected: the core
fraction does not level off above q_0 = 0.6; its largest step is from
0.6 to 0.8. The depth does level off (2.3–2.6 to 2.1–2.2 m). The
rank–area relation is strongest at intermediate q_0 and weaker at
both ends.

Limits. The entries are those of the hM runs and the value range is
[4, 7]; with the nM value range the payoff does not compact the crowd
(fifth amendment), so the prediction is conditional on high value.
Discharge is too high at every level, as in the fit (experiment 63).

## Eighth amendment (2027-01-01, before the refit): JuPedSim 2.0 and the high time-gap anchor

Written before the runs below, but after a pilot on the same code base
(see "Already seen").

**Why.** All replica runs so far need an unreleased 1.4 build with the
wall fix. There will be no further 1.4 release, and the fix is part of
JuPedSim 2.0 (PR #1748). The model is the same, renamed from
`CollisionFreeSpeedModelV3` to `MotivationCollisionFreeSpeedModel`.
The results move to 2.0 so that they can be reproduced from a release.

**What changes.**
- JuPedSim `5c6ca69` (master, 2026-12-21). The final numbers are
  produced again with the 2.0 release.
- High time-gap anchor: 0.1 s instead of 0.01 s, in all configurations.
  The model admits time gaps from 0.1 to 10 s. 1.4 checked this only
  when an agent was added, so the EVP arm ran below the range in hM; 2.0
  checks every change. The anchor is set to the bound, not fitted.
- Gate: 2.0 cannot change a geometry during a run. When the gate opens,
  all agents are moved with their full state to a second simulation with
  the open geometry.
- Geometry: same inner dimensions, without the 1 cm slits beside the
  closed door, which 2.0 rejects. While the door is closed, agents head
  for the centre of the door instead of a slit.
- Goal: agents are steered along the shortest path to the exit, as in
  1.4, not along the floor field of 2.0. Walls behind an agent no longer
  act on it; this is part of the 2.0 model.

**What stays.** Grid, seeds, score, selection rule, value ranges,
held-out measures and the other anchors. The fit is repeated in full for
the three arms (1164 runs), then the sixth amendment (36 runs). The
sensitivity runs, the fifth and seventh amendments, the two-exit
demonstration and the closed-door scenario follow with the same settings.

**Already seen.** A pilot ran the three arms at the points selected on
1.4, on all eight runs with seeds 101–103, on the same JuPedSim commit.
It clamped the time gap at 0.1 s instead of moving the anchor, which
affected 16–27 % of the EVP updates in hM and none elsewhere. EVP in hM
gave rank–area ρ 0.58–0.66 and overtaking ρ 0.35–0.47; static and fixed
value stayed at −0.18 to 0.21 for rank–area. The direction of the hM
result is therefore known. New here: the fit on 2.0 and the anchor.

**Rule.** The 2.0 results replace the 1.4 results in the paper whatever
they show, including a different selected point. The 1.4 results stay in
this file. No setting listed above is changed after the refit has been
seen; a further change needs a further amendment.

**Expectation, stated in advance.** The same grid point is selected in
each arm. hM crowds are slightly deeper than on 1.4 (up to 0.4 m), and
EVP remains the only arm with the observed rank–area relation in hM.
Reordering and discharge in hM stay off as before.

## Ninth amendment (2027-01-01, before any run with the new mapping): one steepness for all mapping curves

Written after the refit of the eighth amendment and its 36 further runs
had been seen (see "Already seen"). It overrides the rule of the eighth
amendment that no setting changes after the refit.

**Why.** Three anchors do not determine the steepness of a logistic
curve. The code chose it by a search that only asks for the normal
anchor to be hit, and the result is close to arbitrary:
- At the selected point (low = normal = 1.2 m/s) desired speed rose from
  1.2 to 3.6 m/s between m = 1.06 and 1.10. The curves of 1.4 had this
  step too; the paper describes smooth curves.
- Moving the high time-gap anchor from 0.01 to 0.1 s changed the
  steepness of the time gap from 3.0 to 10.6, which the eighth amendment
  did not foresee.

A fixed steepness alone does not solve this. In a single logistic curve
the low anchor also shifts the part above m = 1: with k = 4, desired
speed at m = 2 is 3.15 m/s for a low anchor of 1.0 m/s and 1.29 m/s for
1.2 m/s. The fitted low anchors would then change the behavior of highly
motivated agents, which the fit is not meant to do.

**What changes.** Each parameter follows two logistic halves joined at
the normal anchor y_n (m = 1):

    y(m) = y_n + (y_a - y_n) tanh(k (m - 1) / 2) / tanh(k (m_a - 1) / 2)

with the low anchor (m_a = 0.1) for m < 1 and the high anchor (m_a = 3)
for m > 1. The curve passes through the three anchors for every k. The
low anchor acts only below m = 1, the high anchor only above. The slope
can change at m = 1; the value does not jump.
- Steepness k = 2 for all parameters. This is a modelling choice, not
  fitted and not derived from data.
- The fit is repeated with k = 1 and k = 4.

**What stays.** Anchors as in the configurations (low / normal / high):
desired speed 0.5 / 1.2 / 3.6 m/s, time gap 2.0 / 1.0 / 0.1 s, buffer
1.0 / 0.2 / 0.1 m, strength 0.1 / 0.5 / 1.8; the low anchors of speed,
buffer and strength are replaced by the grid values. Grid, seeds, score,
selection rule, value ranges, held-out measures and JuPedSim `5c6ca69`
are unchanged. The static arm does not use the mapping: two of its runs
(1C060 and 2C070, seed 101) were repeated with the new code and are
identical to the refit. Its results are kept.

**Runs.** Fixed value and EVP, full fit and hM prediction, for k = 2, 1
and 4 (588 runs each). Then, with k = 2 only and the points it selects,
the sixth amendment (fixed value and EVP), the sensitivity runs, the
fifth and seventh amendments, the two-exit demonstration and the
closed-door scenario.

**Already seen.** With the old mapping on 2.0, every arm selected the
same point as on 1.4. In hM (2C070, 2C120, 2C080):

| | static | fixed value | EVP | observed |
|---|---|---|---|---|
| rank–area ρ | −0.13 to 0.01 | 0.19–0.23 | 0.57–0.66 | 0.42–0.75 |
| overtaking ρ | 0.90–0.93 | 0.58–0.61 | 0.35–0.43 | 0.46–0.74 |
| discharge in 60 s | 51 | 86–88 | 87–89 | 63 |

No arm gave the relation in 1C070, 2C130 and 2C150. The form and the
values of k were chosen from the curves alone. Before this text, the new
mapping was run only to check that the code works (2C070, seed 101,
k = 4, fixed value and EVP); no measure was computed from these runs.

**Rule.** The k = 2 results replace the earlier ones in the paper
whatever they show, including a different selected point. The main
result is the hM prediction of rank–area. It holds at a given k if, in
both 2C070 and 2C120, the mean over the seeds of EVP is closer to the
observed value than both the fixed-value and the static mean. The
outcome is reported for all three k. If it fails for k = 1 or 4, the
paper states that the result depends on the steepness; if it fails for
k = 2, the paper no longer claims it. k is not changed afterwards.

**Expectation, stated in advance.** The result holds for all three k.
Desired speed now rises gradually above m = 1, so discharge in hM may
fall towards the observed value. The selected point may change, because
the low anchors no longer affect agents above m = 1.

## Result of the ninth amendment (2027-01-01)

Code `6643499` (fits) and `0909052` (further runs), JuPedSim `5c6ca69`,
`build/jps2_k1`, `build/jps2_k2`, `build/jps2_k4`. 1764 fit runs and the
runs below, none failed. Means over seeds 101–103.

**Main result.** By the rule fixed in advance, it holds for k = 1, 2
and 4. Rank–area ρ in hM:

| | 2C070 | 2C120 |
|---|---|---|
| experiment | 0.51 | 0.42 |
| EVP, k = 1 / 2 / 4 | 0.53 / 0.58 / 0.58 | 0.59 / 0.62 / 0.59 |
| fixed value, k = 1 / 2 / 4 | −0.18 / −0.13 / −0.01 | −0.15 / −0.10 / −0.00 |
| static | −0.13 | 0.01 |

**Selected point.** Buffer 1.6, 1.3 and 1.0 m for k = 1, 2 and 4, the
same for fixed value and EVP; speed 1.2 m/s and strength 0.1 throughout,
both at the edge of the grid.

**Other hM measures, k = 2** (2C070 / 2C120):

| | static | fixed value | EVP | experiment |
|---|---|---|---|---|
| overtaking ρ | 0.92 / 0.93 | 0.81 / 0.85 | 0.39 / 0.42 | 0.66 / 0.46 |
| discharge in 60 s | 51 / 51 | 63 / 62 | 76 / 76 | 63 / 63 |
| depth [m] | 3.2 / 3.1 | 3.6 / 3.8 | 3.6 / 3.5 | 3.2 / 3.3 |
| front fraction | 0.46 / 0.48 | 0.39 / 0.38 | 0.43 / 0.43 | 0.49 / 0.44 |

Against the expectation: as expected, the result holds for all k,
discharge in hM falls (EVP 87–89 to 76, fixed value 86–88 to 62–63) and
the selected point moves. Not foreseen: the fixed-value model no longer
gives the observed overtaking. Discharge in nM stays too low in every
arm (32–40 against 44–46).

**Four further runs, k = 2** (rank–area ρ, static / fixed value / EVP /
experiment): 2C080 −0.11 / −0.07 / 0.67 / 0.75; 1C070 −0.39 / −0.15 /
−0.16 / 0.59; 2C130 −0.26 / −0.13 / 0.24 / 0.58; 2C150 −0.01 / 0.09 /
0.23 / 0.43. EVP gives the relation in the hM run and about half of it
in two of the three nM runs. No arm gives the depth of 2C130 and 2C150
(9.7–13.5 m against 3.3 and 4.3 m).

**Stand-then-advance share above 3 m** (EVP / experiment): 2C070
0.33 / 0.00, 2C120 0.34 / 0.45, 2C080 0.38 / 0.03, 2C130 0.20 / 0.38,
2C150 0.15 / 0.47, 1C060 0.12 / 0.01, 2C020 0.11 / 0.00, 1C070
0.07 / 0.01. The model shows it in every hM run, the experiment in one.

**Payoff instead of value (fifth amendment).** Unchanged: no q_0 comes
near the value hypothesis (best score 1.31 against 0.26–0.38).

**Rewarded places (seventh amendment).** The prediction holds in all
three runs: the core fraction rises at every step, by 0.36–0.40 between
q_0 = 0.1 and 0.8 (0.22–0.26 to 0.61–0.62). Control identical.

**Sensitivity.** hM rank–area ρ of EVP stays between 0.37 and 0.60 when
w, k_P and q_0 are varied one at a time.

**Two-exit demonstration.** All 100 agents leave, 65 and 35 per exit.


**Closed-door scenario, k = 2** (`build/jps2_k2/closed_door`, 5 models ×
N = 40 and 80 × 10 seeds). Median rank–area ρ: EVP 0.70 (N = 40) and
0.75 (N = 80), fixed value 0.67 and 0.53, static 0.13 and 0.07. Interior
frames, N = 80: EVP 0.61. Partial ρ of V on final rank given initial
rank, N = 80: EVP −0.55; 0.06–0.13 where V does not act.

**What sets the discharge, k = 2** (`build/jps2_k2/croma_discharge`, 84
runs, none failed), persons in 60 s, reference in brackets:
- hM, high v0 2.4 / 1.8 m/s: EVP 71–72 / 60–68 (76), fixed value 58–59 /
  56 (62–63).
- hM, high time gap 0.3 / 0.5 s: EVP 73–74 / 70–72 (76), fixed value
  61–62 / 59–61 (62–63).
- nM, low time gap 1.5–1.0 s: EVP 34–41 (33–40), fixed value 33–35 (33).

## Tenth amendment (2027-01-01, before any replica with equal values was run)

Written after all results above had been seen.

**Why.** Two gaps in the evidence for EVP:
- The replica compares EVP with fixed values and with a static model. It
  does not contain EVP with equal values, so it cannot say whether
  individual values are needed once motivation responds to distance and
  rank.
- All results rest on three seeds per run.

**Equal-value arm (PVE_UNIFORM).** EVP in which every agent has the middle
of the value range of its condition: V = 2 in nM (range 1–3) and V = 5.5
in hM (range 4–7). Everything else is that of EVP: k = 2, high anchors,
expectancy and payoff parameters, JuPedSim `5c6ca69`.
- It gets the same fit as the other arms: 48 grid points on 1C060 and
  2C020, seeds 101–103, same score, hM predicted from the nM point.
- It is also run at the point of EVP (1.3 m, 1.2 m/s, 0.1), which changes
  nothing but the values.

**Seeds.** All arms run on all eight runs with seeds 101–110 at their
selected points. The fits are not repeated. Seeds vary the value draw and
the small shifts of entrants whose place is taken; they do not vary the
experiment. Means are reported with a 95 % t interval over the seeds.
This interval describes the simulation only: with one experiment per run
it is no test against the data.

**Rule.** The hM runs are 2C070, 2C120 and 2C080.
1. Ten seeds: the result of the ninth amendment holds if, in all three hM
   runs, the mean rank–area ρ of EVP is closer to the observed value than
   those of the fixed-value and the static model.
2. Equal values: the equal-value arm reproduces the relation if it meets
   the same condition as EVP in rule 1, in place of EVP.
   - If it does, the paper states that the response to distance and rank
     is sufficient for the relation in the replica, and that individual
     values are not needed for it.
   - If it does not, the paper states that the relation needs both.
   - If the two points of the equal-value arm disagree, the paper states
     that the answer depends on the fit.
   This bar is low: the other two models give about -0.1, so a ρ of about
   0.2 already passes. The paper therefore reports the values next to the
   observed ones, and rule 3 compares the two EVP arms directly.
3. Individual values improve EVP on a measure (rank–area, overtaking) if
   EVP is closer to the observed value than the equal-value arm by at
   least 0.05 in ρ in all three hM runs, at both points. The same margin
   applies the other way round. Otherwise the paper claims no difference.
   Without a value draw, the seeds of the equal-value arm hardly differ,
   so its interval alone would make tiny differences look clear.
The ten-seed means of the five measures (depth, front fraction,
overtaking, rank–area, discharge) replace the three-seed means in the
paper whatever they show. The selected points, k = 1 and 4, the
stand-then-advance share, the sensitivity runs and the fifth and seventh
amendments stay at three seeds.

**Check before reading.** Seeds 101–103 of static, fixed value and EVP
must equal the existing k = 2 results exactly. If not, the runs stop.
The nM runs are reported in the same way, without a rule. No
parameter and no seed is changed or added afterwards.

**Already seen.** In the closed-door scenario, which has no experimental
entries, expectancy or payoff alone, without individual values, give a
rank–area ρ of 0.56 and 0.63 (N = 80; EVP 0.75, fixed value 0.53, static
0.07). Three seeds of EVP, fixed value and static are known for all eight
runs.

**Expectation, stated in advance.** Rule 1 holds: the seeds differ by
less than 0.1 in ρ for EVP in hM. The equal-value arm probably reproduces
the relation as well, because of the closed-door result. It should reorder
the crowd less than EVP, since agents at the same place then have the same
motivation.

## Result of the tenth amendment (2027-01-01)

Code `f0f88b3`, JuPedSim `5c6ca69`, `build/jps2_k2/croma_anchor_fit`
(fit, 294 runs) and `build/jps2_k2/croma_value_ablation` (400 runs), none
failed. Check before reading: the 90 runs with seeds 101–103 equal the
existing results exactly. The equal-value arm selects a buffer of 2.0 m
(score 0.489; 1.3 m scores 0.491), speed 1.2 m/s, strength 0.1.

Ten-seed means with 95 % t interval, hM:

| | run | static | fixed value | EVP | equal values, 1.3 m | equal values, 2.0 m | experiment |
|---|---|---|---|---|---|---|---|
| rank–area ρ | 2C070 | −0.13 ± 0.02 | −0.11 ± 0.05 | 0.57 ± 0.02 | 0.55 ± 0.02 | 0.58 ± 0.05 | 0.51 |
| | 2C120 | −0.03 ± 0.03 | −0.10 ± 0.04 | 0.64 ± 0.03 | 0.61 ± 0.03 | 0.60 ± 0.06 | 0.42 |
| | 2C080 | −0.08 ± 0.04 | −0.09 ± 0.04 | 0.68 ± 0.02 | 0.67 ± 0.02 | 0.69 ± 0.03 | 0.75 |
| overtaking ρ | 2C070 | 0.91 ± 0.02 | 0.80 ± 0.04 | 0.37 ± 0.04 | 0.37 ± 0.03 | 0.33 ± 0.02 | 0.66 |
| | 2C120 | 0.92 ± 0.02 | 0.81 ± 0.03 | 0.40 ± 0.03 | 0.37 ± 0.03 | 0.34 ± 0.04 | 0.46 |
| | 2C080 | 0.91 ± 0.02 | 0.80 ± 0.04 | 0.34 ± 0.04 | 0.36 ± 0.04 | 0.30 ± 0.03 | 0.74 |

- **Rule 1 holds.** EVP is closest to the observed rank–area ρ in all
  three hM runs.
- **Rule 2: individual values are not needed for the relation.** The
  equal-value arm meets the condition in all three runs at both points.
- **Rule 3: no improvement by individual values** on rank–area or
  overtaking, and none the other way round.

Against the expectation: the relation was expected; that equal values
reorder the crowd as much as EVP was not. The reordering of EVP comes
from the response to distance and rank, not from differences in value.

nM, without a rule: at 1.3 m the equal-value arm is close to EVP. At its
own point (2.0 m) its rank–area ρ is negative in all five runs (−0.47 to
−0.23). Crowd-level measures cannot show whether values decide who
advances.

## Eleventh amendment (2027-01-01, before any run): fit of the expectancy and payoff parameters

Reviewer 3 (R3.3) asks why w, ε, α, k_P and q_0 are set by hand. They are
now fitted. Only runs at the default values have been made with the new
options; they equal the earlier trajectories exactly (2C070 and 1C060,
seed 101).

**Fit.** `scripts/croma_evt_fit.py`, EVP with individual values. Runs
1C060, 2C020, 2C070, 2C120 and the score of the anchor fit (depth, front
fraction, discharge), mean over the four runs, one parameter set for both
conditions. Ranges: w 4–20 m, ε 0.02–0.4, α 3–9, k_P 3–30 (logarithmic),
q_0 0.1–0.9 (linear). Differential evolution with 32 points and seven
generations after the first (256 points), simulation seed 101, optimizer
seed 1. The ten best points are repeated with seeds 101–103; the lowest
mean score is selected. No extension, whatever the result.

**Final runs.** Selected point, all eight runs, seeds 101–110: EVP, and
EVP with equal values. The fixed-value model contains only α: twelve
levels from 3 to 9, seeds 101–103, same score; its best level runs in the
same way. The static model has none of these parameters.

**Scope.** The low anchors stay at the point selected with the default
parameters (1.3 m, 1.2 m/s, 0.1), so the fit is sequential. The normal
and high anchors and k = 2 are unchanged (R3.14 stays open). ε is the
floor of the spatial expectancy only; the lower limit of m stays 0.1.

**Rules.**
1. *The fit improves the model* only if the mean score over the four runs
   not used in the fit (1C070, 2C080, 2C130, 2C150) is lower than with
   the default values, ten seeds each, and the 95 % t interval of the
   difference paired by seed excludes zero. A lower score on the fit runs
   alone is not an improvement.
2. *A parameter is determined by the data* only if its values among the
   ten repeated points span less than a quarter of its range (on the
   scale of the search) and the selected value is not within 5 % of a
   bound. The ten points come from one converging search, so a narrow
   span is necessary, not sufficient. The span is reported for all five.
3. Rank–area and overtaking ρ are not in the score. They are reported at
   the selected point for all hM runs, whatever they show. The main
   result holds at the fitted point only if EVP is closer to the observed
   rank–area ρ than the fixed-value model in all three hM runs.

The fit is a secondary analysis. The parameter set of the paper is not
changed by it; the authors decide on its role afterwards.

**Already seen.** The sensitivity table (w 5 and 15, k_P 7 and 28, q_0 0.2
and 0.6, one at a time) and all results at the default values.

**Expectation, stated in advance.** Several combinations fit about
equally well, since w, q_0 and α all shift motivation, and k_P hardly
matters. The fit may lower the hM discharge (too high by about a third)
with a larger α, which lowers motivation and could weaken the rank–area
relation. The excess reordering in hM probably remains.

## Result of the eleventh amendment (2027-01-01)

Code `cff32ab`, JuPedSim `5c6ca69`, `build/jps2_k2/croma_evt_fit`, 1528
runs, none failed.

| | default | selected | range over the ten points | span / search range |
|---|---|---|---|---|
| w [m] | 10 | 12.0 | 11.0–19.2 | 0.34 |
| ε | 0.1 | 0.20 | 0.05–0.31 | 0.59 |
| α | 4.67 | 5.3 | 4.8–6.6 | 0.29 |
| k_P | 14 | 18.7 | 9.4–26.5 | 0.45 |
| q_0 | 0.4 | 0.47 | 0.39–0.55 | 0.21 |

The ten points score 0.331–0.374 (three seeds). Fixed value selects
α = 4.5, close to the default. Ten-seed scores, difference paired by seed
with 95 % t interval:

| | runs | default | fitted | difference |
|---|---|---|---|---|
| EVP | fit | 0.408 | 0.348 | −0.061 ± 0.032 |
| EVP | other four | 1.213 | 1.161 | −0.052 ± 0.034 |
| equal values | other four | 1.200 | 1.159 | −0.041 ± 0.026 |
| fixed value | other four | 1.387 | 1.353 | −0.034 ± 0.015 |

- **Rule 1 holds, but the gain is small** (4 % on the other runs). It
  comes mainly from 2C080, the only hM run among them (−0.133 ± 0.075);
  in each of the three nM runs the interval includes zero. In the fit
  runs, hM improves (−0.198, −0.114) and nM does not (+0.043, +0.027).
- **Rule 2: only q_0 meets the condition**, which is necessary, not
  sufficient. w, ε, α and k_P are not determined. No selected value is
  near a bound.
- **Rule 3 holds.** hM, ten seeds:

| | run | EVP default | EVP fitted | equal values fitted | fixed value fitted | experiment |
|---|---|---|---|---|---|---|
| rank–area ρ | 2C070 | 0.57 | 0.52 | 0.53 | −0.08 | 0.51 |
| | 2C120 | 0.64 | 0.57 | 0.56 | −0.08 | 0.42 |
| | 2C080 | 0.68 | 0.61 | 0.60 | −0.01 | 0.75 |
| overtaking ρ | 2C070 | 0.37 | 0.42 | 0.41 | 0.84 | 0.66 |
| | 2C120 | 0.40 | 0.42 | 0.43 | 0.79 | 0.46 |
| | 2C080 | 0.34 | 0.38 | 0.39 | 0.81 | 0.74 |
| discharge | 2C070 | 76 | 70 | 69 | 66 | 63 |
| | 2C120 | 75 | 70 | 69 | 66 | 63 |
| | 2C080 | 75 | 71 | 70 | 66 | 63 |

The excess reordering remains, and so do the misses in nM (2C130 and
2C150 score about 1.8 with either set). The excess hM discharge falls
from about 12 to about 7 persons per minute. As expected, the fit
lowers motivation through α and weakens the rank–area relation slightly;
k_P is not determined.

Limits of this reading:
- The best single-seed score (0.317) appeared in the last generation.
  The selected point is the best one found within the fixed budget, not
  a proven minimum.
- The second-best of the ten points has w = 19.2 m, within 5 % of the
  upper search bound, so the upper end of w may be set by the range.
- nM does not only fail to improve: 1C060 gets worse for EVP (+0.043 ±
  0.037), and 1C060, 2C020 and 2C150 get worse with equal values.
- The default ε, k_P and q_0 lie inside the ranges of the ten points; the
  default w (10 m) and α (4.67) lie just below theirs.

## Twelfth amendment (2027-01-02): people past the door at opening

Written after all earlier results had been seen. Opening is defined as
the frame in which the first participant passes the door. The measures
at opening included this participant, who is already past it, so depth
was measured from a person who no longer waits. They now cover only
people in front of the door (y < 20 m). None of the 1522 simulations
checked has a person past the door at opening, so only the experimental
values change; no simulation is invalid.

| run | depth old | depth new | front old | front new | rank–area old | rank–area new | overtaking old | overtaking new |
|---|---|---|---|---|---|---|---|---|
| 1C060 | 9.76 | 9.34 | 0.16 | 0.15 | 0.29 | 0.30 | 0.81 | 0.80 |
| 1C070 | 7.50 | 7.18 | 0.25 | 0.27 | 0.59 | 0.60 | 0.82 | 0.82 |
| 2C020 | 13.93 | 13.14 | 0.08 | 0.10 | −0.37 | −0.34 | 0.99 | 0.99 |
| 2C070 | 3.15 | 2.74 | 0.49 | 0.56 | 0.51 | 0.53 | 0.66 | 0.64 |
| 2C080 | 2.71 | 2.32 | 0.58 | 0.65 | 0.75 | 0.78 | 0.74 | 0.73 |
| 2C120 | 3.30 | 2.85 | 0.44 | 0.51 | 0.42 | 0.44 | 0.46 | 0.44 |
| 2C130 | 3.32 | 3.09 | 0.46 | 0.50 | 0.58 | 0.60 | 0.63 | 0.62 |
| 2C150 | 4.34 | 4.21 | 0.44 | 0.45 | 0.43 | 0.46 | 0.54 | 0.53 |

**Rescoring the saved fits.** Static, fixed value and EVP select the same
points, the last two also at k = 1 and 4. EVP with equal values now
selects 1.3 m (0.473) instead of 2.0 m (0.498), i.e. the point of EVP,
which was already run with ten seeds. The hM score gets worse: static
0.29 to 0.38, fixed value 0.23 to 0.44, EVP 0.34 to 0.54.

**Repeat of the eleventh amendment.** Its search was guided by the old
score. It is repeated in full with the corrected values
(`build/croma_waiting_in_front.csv`), same ranges, budget, seeds and
rules, in `build/jps2_k2/croma_evt_fit_in_front`. Its result replaces the
earlier one whatever it shows; the earlier result stays in this plan.

**Already seen.** With the corrected score, the earlier ten points rank
differently (0.383 for w = 15.7 m against 0.386 for the point selected
before), and the earlier selected point gains 0.052 ± 0.034 on the four
other runs.

### Result of the twelfth amendment (2027-01-02)

The repeat (1528 runs, 0 failed) selected w = 14.3 m, ε = 0.20,
α = 5.92, k_P = 23.4, q_0 = 0.53. It replaces the result of the eleventh
amendment.

| parameter | set by hand | selected | ten best sets | span |
|---|---|---|---|---|
| w [m] | 10 | 14.3 | 10.4–18.8 | 0.37 |
| ε | 0.1 | 0.20 | 0.03–0.35 | 0.82 |
| α | 4.67 | 5.9 | 5.1–7.2 | 0.32 |
| k_P | 14 | 23.4 | 10.4–23.4 | 0.35 |
| q_0 | 0.4 | 0.53 | 0.47–0.68 | 0.27 |

- **Rule 1 does not hold.** The mean score on the four other runs goes
  from 1.320 to 1.292; the paired difference (−0.028 ± 0.030) includes
  zero. Only 2C080 (hM) improves (−0.164 ± 0.048); in each of the three
  nM runs the interval includes zero. With the uncorrected values the
  rule had held (−0.052 ± 0.034).
- On the fit runs the score falls from 0.499 to 0.408 (−0.092 ± 0.034).
  hM improves (2C070 −0.244 ± 0.066, 2C120 −0.220 ± 0.073), 2C020 gets
  worse (+0.074 ± 0.042), 1C060 does not change reliably
  (+0.024 ± 0.038).
- **Rule 2: no parameter is determined.** q_0 comes closest (0.27 against
  the limit 0.25); it had met the condition before the correction (0.21).
  No selected value is within 5 % of a bound.
- **Rule 3 holds.** hM, ten seeds:

| | run | EVP default | EVP fitted | equal values fitted | fixed value fitted | experiment |
|---|---|---|---|---|---|---|
| rank–area ρ | 2C070 | 0.57 | 0.49 | 0.46 | −0.08 | 0.53 |
| | 2C120 | 0.64 | 0.56 | 0.52 | −0.08 | 0.44 |
| | 2C080 | 0.68 | 0.58 | 0.58 | −0.01 | 0.78 |
| overtaking ρ | 2C070 | 0.37 | 0.38 | 0.37 | 0.84 | 0.64 |
| | 2C120 | 0.40 | 0.39 | 0.41 | 0.79 | 0.44 |
| | 2C080 | 0.34 | 0.36 | 0.38 | 0.81 | 0.73 |
| discharge | 2C070 | 76 | 68 | 67 | 66 | 63 |
| | 2C120 | 75 | 68 | 67 | 66 | 63 |
| | 2C080 | 75 | 68 | 67 | 66 | 63 |

Limits of this reading:
- The best single-seed score (0.398) appeared in the fourth of eight
  generations and was not improved afterwards. The selected point is
  still only the best one found within the fixed budget.
- Among the ten points, w reaches 18.8 m and ε reaches 0.35, both within
  5 % of the upper bound.
- The default ε and k_P lie inside the ranges of the ten points; the
  default w, α and q_0 lie just below theirs.
