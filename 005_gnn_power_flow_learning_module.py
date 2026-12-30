"""
## Author: Awase Khirni Syed
# Copyright 2025 Beta ORI Inc. Canada. All Rights Reserved.
#
# (ELI5)

Imagine a city where every neighbourhood either makes electricity (a little
power station) or uses it (a block of homes), and neighbourhoods are joined
by streets (power lines). The power company's slow-but-correct calculator
("power flow solver") walks street by street to figure out the voltage at
every neighbourhood — it can take a while. A Graph Convolutional Network
(GCN) plays a guessing game instead: every neighbourhood writes two numbers
on its own card (what it makes/uses, or the voltage it holds), then each
neighbourhood looks at its own card AND its neighbours' cards and writes a
new summary card. After two or three rounds of "looking at neighbours", every
neighbourhood can guess the two numbers the company actually cares about
(how much power flows and at what voltage) in milliseconds instead of
solver-time. In this module the GCN learns to imitate the power-flow solver
on a famous 9-bus test grid, entirely from examples.

# Purpose:
    Educational, self-contained implementation of "Graph Neural Networks
    (GCN) for power-flow prediction", refactored from the technical card
    (a PyTorch-Geometric Colab notebook that trains a 3-layer GCN on a
    100-sample, 9-bus power-flow dataset). This file turns that notebook
    into a tested, documented, beginner-friendly learning module:

    * a Newton-Raphson power-flow "physics engine" that synthesises the
      dataset (the notebook's gnn_dataset.xlsx is not public),
    * the graph dataset builder, normalizer, from-scratch GCN layers,
      trainer and evaluator as small, documented classes,
    * input validation, edge cases, ELI5 walkthrough, visualisations,
      self-checks, and reproducible seeds throughout.

    Installation environment
    ------------------------
    Python 3.10+ (tested on 3.12) and:

        pip3 install numpy pandas matplotlib torch pydantic
        # optional, for the cross-check against the reference library:
        pip3 install torch-geometric          # tested: torch 2.5.1 + pyg 2.6.1

    The module runs WITHOUT torch-geometric: it contains its own
    from-scratch GCN layer. If torch-geometric is importable it is used only
    to cross-validate the from-scratch layer (they must agree to 1e-5).

    Design principles
    -----------------
    - DRY - one `NewtonRaphsonSolver` powers dataset generation, one
      `FeatureNormalizer` powers x and y, one `normalized_adjacency`
      powers the model, the ELI5 demo and the self-checks, one
      `GraphDataset` feeds training, evaluation and every exercise.
    - Pydantic for *vocabulary*, dataclasses/nn.Modules for *algorithms* -
      buses, branches, grid cases and hyper-parameters are validated pydantic
      models (validation belongs at boundaries); the solver, trainer and
      network are plain classes (speed belongs inside).
    - Fail fast, fail loud - every public entry point validates its input
      and raises with a message that names the offending value.
    - Reproducibility - one seed constant (42) drives NumPy and PyTorch.
    - Full documentation - module/class/method docstrings; inline comments
      explain the *why*, not just the what.

    Usage
    -----
        python3 005_gnn_power_flow_learning_module.py

    Saves figures fig_005_a1_input_network.png, fig_005_b1_message_passing.png,
    fig_005_b2_training_curves.png, fig_005_c1_predictions.png in the
    current working directory. Typical runtime: ~7-10 s on 2 CPU cores.
    Companion file: 005_gnn_power_flow_exercises.py (exercise solutions).

# =============================================================================
# 1. CONCEPT SUMMARY (ELI5)
# =============================================================================
(see the top of this docstring). One-paragraph technical version: a power
grid is a graph (buses = nodes, lines/transformers = edges). Each bus has a
role: the SLACK bus fixes the reference angle and absorbs the imbalance,
PV buses (generators) hold a voltage setpoint, PQ buses (loads) just
consume. The power-flow equations say: given the P/Q injections and voltage
setpoints, find every bus's voltage magnitude V and angle delta. A GCN
learns this mapping from solved examples: each layer averages every node's
features with its neighbours' (weighted by a normalised adjacency matrix),
so after 3 layers each bus "feels" its electrical neighbourhood.

# =============================================================================
# 2. USE CASES (GNN surrogates for power flow - where this is used for real)
# =============================================================================
1. Real-time contingency screening (N-1) in control rooms. A transmission
   operator must continuously answer the question "what if this line trips
   right now?" - so-called N-1 security analysis. Every few minutes the
   energy-management system re-solves the full AC power flow for each of
   hundreds or thousands of credible outages, because each outage
   redistributes power and can push a voltage or a line loading over its
   limit. Classical Newton-Raphson is accurate but costs tens of
   milliseconds to seconds per solve at scale, and the budgets multiply:
   one thousand contingencies times a rolling refresh is why industrial
   tools often fall back to linearised "DC" screening that cannot see
   voltage magnitudes at all - the very quantity that keeps motors and
   transformers alive. A GCN surrogate trained on solved cases (exactly
   the dataset this module builds: bus specifications in, electrical state
   out) answers each contingency in sub-millisecond time on commodity
   hardware, keeps AC-quality voltages and flows, and reuses one set of
   weights for every bus, so nothing in the deck is grid-specific.
   Exercise 3 of this module is a miniature of the whole story: when the
   topology changes, a retrained surrogate recovers its accuracy
   immediately while an un-retrained one degrades seventy-fold - the
   operational argument for retraining on contingency decks that control
   rooms actually deploy.
2. Probabilistic power flow under renewable and load uncertainty. A
   planner connecting a wind farm does not ask "what happens today?" but
   "what happens across ten thousand plausible tomorrows?" Monte-Carlo
   studies draw wind, solar and load scenarios and solve an AC power flow
   for each, to estimate probabilities such as P(any bus voltage below
   0.95 p.u.) or the distribution of line loadings. With classical
   solvers such decks take hours to days, so engineers compromise: fewer
   draws (noisy tails), or DC approximations (no voltages - the core
   concern with inverter-based resources at light load and high reactive
   exchange). A GCN surrogate evaluates tens of thousands of scenarios
   per second on a single CPU, so the tails get dense enough to trust,
   and because the model is graph-structured the same trained weights
   apply wherever the uncertain injection sits. The dataset generated by
   this module is a tiny, complete probabilistic power-flow study: 300
   draws of three load buses, each labelled by the embedded
   Newton-Raphson solver, each summarised by per-quantity error
   statistics - the exact reporting a production study would produce,
   only nine buses smaller. Swap the uniform load draws of this module
   for a wind-farm forecast ensemble and nothing else in the pipeline
   changes: the graph stays put, the physics stays put, only the
   uncertainty model swaps out.
3. Warm-starting and accelerating optimal power flow (OPF). OPF is the
   power-flow problem wearing an optimizer: choose generator set-points
   that meet demand at least cost while respecting every voltage and
   flow limit. Interior-point solvers iterate thousands of times, each
   iteration solving linear systems over the grid, and they start from a
   flat, electrically blind guess - exactly when the stressed, binding
   solution is farthest from flat. A GCN surrogate offers a warm start:
   predict the converged electrical state for the given injections, and
   begin the exact iterations from there. Fewer iterations per solve
   matters because OPF is re-solved for every scenario in a deck, every
   few minutes, for every market. The same surrogate also predicts which
   constraints will be active, instantly pruning the combinatorial set
   the exact solver must explore. This module is the first half of that
   pipeline: the specifications-to-state mapping, learned and honestly
   evaluated per quantity (MW, MVAr, p.u., degrees). The receptive-field
   lesson of Section 9 matters here too - a surrogate must know what it
   cannot see (this module's slack-bus power analysis is exactly that
   honesty), because an optimizer that trusts a blind spot optimizes
   straight into it. Published AC-OPF accelerations from learned
   surrogates report exactly this shape of gain: most of the difficulty
   is the initial, electrically blind neighbourhood, not the final
   polish.
4. Distribution-grid state estimation with sparse sensing. A
   medium-voltage feeder has hundreds to thousands of nodes but often
   only a handful of real-time SCADA measurements; the smart meters that
   do exist report late, in batches, and sometimes wrong. Classical
   weighted-least-squares state estimation needs observability - a
   measurement or a confident pseudo-measurement for every unknown - so
   engineers fill the gaps with historical load profiles and hope. A GNN
   trained on simulated feeder data (where the simulator knows the true
   state at every node) learns the physics-shaped correlation between
   what is measured and what is not: voltage at an unmonitored node is a
   smooth function of its neighbours' injections and the impedance
   between them. Because message passing is local, a dead sensor simply
   removes one message source; the estimate degrades gracefully instead
   of the whole solution failing. The per-bus prediction table printed by
   this module is a miniature state-estimation report: for one snapshot,
   every bus with its role, its truth and its estimate. Extend the schema
   with measurement noise and a bigger case, and the same classes carry
   the workload - which is why DSO vendors are actively productising GNN
   estimators today. In this module's terms, the node feature slots are
   the sensors that report, and the normaliser's constant-channel guard
   is precisely what keeps a dead channel from poisoning the estimate.
5. Voltage-stability margin and reactive-power planning. Voltage
   collapse is a grid's quiet nightmare: as load grows, voltage decays
   gently until, past a critical point, no amount of reactive support
   holds it and the system caves in. Studying it means drawing P-V
   curves - solving the power flow again and again with load ratcheted
   up in small steps - for every candidate placement of capacitor
   banks, reactors and SVCs. Each planning case multiplies those solves
   by the number of siting options, and screening thousands of them
   with classical solvers is the bottleneck between "we have options" and
   "we have a decision". A GCN surrogate ranks options in seconds and
   flags the buses closest to their collapse knee (in this module's
   dataset, the low-voltage tail of the sampled range is exactly that
   early-warning region). Engineers then reserve the exact solver for
   the shortlist. The module's stress-test edge case - loads tripled
   until Newton-Raphson refuses to converge - is the same boundary a
   planner explores with a surrogate: the GNN interpolates confidently
   inside the solvable region and must refuse to extrapolate beyond it,
   which is why every prediction here ships with per-quantity errors
   rather than one reassuring average. Section 8's outcome figure makes
   the same point visually: the voltage panel hugs the diagonal while
   the power panel shows a wide cloud - easy, local quantities versus
   hard, system-wide ones.
6. Electric-vehicle charging coordination. An aggregator controlling
   tens of thousands of EVs promises the grid "flexibility": charge when
   power is cheap and clean, while every feeder still stays inside its
   voltage band and every cable inside its thermal limit. Checking a
   candidate charging schedule is a power-flow computation per feeder
   per schedule - and a coordinating optimizer wants to try millions of
   schedules, re-checked as prices and weather shift through the
   evening. A per-feeder GCN surrogate makes the feasibility check
   effectively free: schedules that survive the surrogate's screen
   (voltages predicted within a tolerance) go on to a classical solve,
   and the rest never waste scarce compute. Retraining is cheap because,
   exactly as in this module, the training set is generated
   automatically by a solver - the loop costs no field data to operate
   once built. The dataset builder here mirrors the product's core
   assumption: one fixed topology, thousands of loading snapshots,
   heterogeneous bus roles encoded in the schema, and evaluation in the
   units the constraint actually cares about (this module's 0.004 p.u.
   voltage error sits far inside the typical +/-0.05 p.u. operating
   band that a feeder constraint would enforce). Exercise 2 sharpens
   the point from the other side: strip the graph away and
   voltage-ANGLE accuracy collapses (R^2 0.96 to 0.86) - a schedule
   that looks feasible node-by-node can still violate the network.
7. Electricity-market operations and congestion screening. In a nodal
   market, congestion - a binding flow limit - splits prices across
   regions, and both traders and system operators need to know which
   scenarios in tomorrow's deck bind. Security-constrained economic
   dispatch re-solves a network model for thousands of scenarios;
   financial-transmission-right valuation and intraday re-pricing
   multiply that again. Every one of those solves is the same
   "specifications in, electrical state out" function this module
   learns, and a GCN surrogate screens the deck in seconds, handing
   only the binding neighbourhoods to the exact solver - latency that
   changes what is operationally possible intraday, and therefore what
   products a trading desk can responsibly quote. The
   honest-evaluation discipline of this module is the trader's
   discipline too: know the error per quantity (MW versus degrees versus
   p.u. are different money), know what the model cannot see (the
   slack-power lesson of Section 9), and never let a smooth average hide
   a fat tail. The per-quantity R^2 table this module prints is, scaled
   up, precisely the acceptance test a market-engineering team would
   demand before letting a surrogate touch anything with a price
   attached to it. And because scenario decks repeat nightly,
   retraining whenever the topology changes (Exercise 3's lesson) is
   scheduled engineering work, not heroics - the pipeline is already
   automatic.
8. Grid planning, expansion studies and operator-training digital
   twins. A 2040 expansion study evaluates thousands of candidate
   networks - new lines, new substations, new renewables - against
   decades of load and generation scenarios; each candidate times each
   scenario is another power-flow solve, and classical engines turn the
   study into a queue measured in weeks. GNN surrogates compress the
   screen: rank candidates in seconds, and only the survivors get the
   exact solver. Operator-training digital twins want the opposite
   extreme of the same function: faster-than-real-time power flow so a
   trainee can trip lines and watch voltages respond with zero lag.
   This module's pipeline is that loop, end to end and nine buses small:
   a validated grid case, a solver that labels it, a GCN that learns it,
   and honest per-quantity evaluation - plus Exercise 3's contingency
   workflow (transfer degrades, retraining recovers), which is the
   single most common shape of a planning question: "we changed the map;
   what now?" The files are deliberately small enough to read in one
   sitting, because the scaling argument for 3,000-bus systems is
   architectural, not numerical: same classes, bigger case. Every
   ingredient the big version needs is already present here - a
   validated case object, a solver that labels, a leak-free normaliser,
   and an evaluation that speaks in engineering units - the 3,000-bus
   study mainly has more of them.

# =============================================================================
# 3. QUESTIONS THIS MODULE ANSWERS (categorised)
# =============================================================================
Conceptual
 - What is a graph, and why is a power grid naturally one?
 - What does one GCN layer actually compute (message passing)?
 - Why add self-loops and degree-normalise the adjacency?
 - What is a receptive field, and why does depth matter for the slack bus?
 - What is power flow, and what are slack / PV / PQ buses?
Data
 - How was the dataset generated, and why is it synthetic?
 - What does every column of the dataset mean?
 - Why normalise features/targets, and why fit the scaler on train only?
 - Which physical units are used, and how were they chosen?
Model & training
 - Why 2 input features per bus, and why do their meanings differ per role?
 - Why tanh activations and 3 layers?
 - What are full-batch gradient descent, Adam and MSE loss?
 - Why fix random seeds - what stays deterministic and what does not?
Evaluation
 - How good are the predictions, per physical quantity (RMSE, R^2)?
 - Why is slack-bus active power harder to predict than load voltage?
 - Why can test loss exceed train loss?
Engineering
 - How is input validated? What happens on NaN / empty / wrong types /
   extreme values?
 - How does the from-scratch GCN relate to PyG's GCNConv, and how is
   equivalence verified?
 - How do I plug in my own data (e.g. the original gnn_dataset.xlsx) or
   another grid topology?
 - How do I extend this to a larger system (e.g. IEEE 14-bus)?

# =============================================================================
# 4. ASSUMPTIONS (explicit)
# =============================================================================
- Environment: Python 3.10+ (tested 3.12); numpy, pandas, matplotlib,
  torch >= 2.0 (tested 2.5.1 CPU), pydantic >= 2 (tested 2.12). Optional:
  torch-geometric >= 2.3 (tested 2.6.1) - used ONLY for a cross-check; the
  module falls back to the from-scratch GCN layer without it.
- The technical card's dataset (gnn_dataset.xlsx, 100 rows x 37 columns)
  is proprietary/not publicly downloadable, so the dataset is SYNTHESISED
  here: classic WSCC-style 9-bus topology (taken verbatim from the card's
  edge_index), textbook-typical impedances, loads at buses 5/6/8 perturbed
  uniformly by +/-30% around the classic 125/90/100 MW with constant power
  factor, generators 2 and 3 fixed at 163/85 MW (as in the card's data),
  solved per sample by an embedded Newton-Raphson solver.
- Physics scope: balanced, positive-sequence, single-phase equivalent;
  100 MVA base; voltage in p.u., angles in degrees, power in MW/MVAr. The
  card's dataset mixed kV and p.u.-like values; we use clean p.u. (the
  normaliser removes unit differences anyway). No generator Q-limits, no
  thermal limits, no line outages in the base dataset (an outage is
  Exercise 3).
- Deliberate improvements over the card (documented, not silent): (a) the
  normaliser is FIT ON THE TRAIN SPLIT ONLY (the card normalised with
  statistics of the full dataset - a data leak); (b) z-scores are PER
  (BUS, SLOT) CHANNEL, not one global scalar - with one scalar, voltage
  errors (~1 p.u. scale) are ~0.01% of the loss next to MW-scale
  quantities, which is exactly why the card's own voltage predictions
  were poor; (c) the training loss is computed in normalised space, and
  physical-unit errors are reported separately; (d) the default dataset
  has 300 samples, not the card's 100 - with proper normalisation, 100
  samples (50 train) overfit the card's ~700-parameter model severely
  (measured: train MSE 0.21 vs test 1.56); the schema is unchanged and
  PipelineConfig(n_samples=100) reproduces the card's budget exactly
  (Exercise 1 does this on purpose).
- Train/test split is a deterministic 50/50 head/tail slice (faithful to the
  card, no shuffling); with only 100 i.i.d. samples this is fine for
  teaching, and Exercise 1 explores other budgets.
- Fixed topology per dataset: all graphs share one edge_index, so the
  trainer uses an equivalent full-batch formulation (one (B, N, F) tensor
  and a shared normalised adjacency) instead of a PyG DataLoader. This is
  mathematically identical to the card's batch_size=100 DataLoader loop.
- Runtime: CPU only, ~7-10 s. Results are deterministic for fixed seeds
  on the same platform; expect <1% variation across BLAS/thread layouts
  (tolerances in Section 9).

# =============================================================================
# 5. SOURCE DATASETS
# =============================================================================
- ORIGINAL (not used at runtime): gnn_dataset.xlsx from the technical
  card; 100 rows x 37 columns ("PF Dataset" + 4 columns per bus:
  Pgen|Pload, Qgen|Qload, Vgen|Vload, dgen|dload). Not publicly hosted -
  do not search for it; regenerate with the code below.
- SYNTHETIC (used here): WSCC-style 9-bus system, generated by
  `SyntheticDatasetGenerator` in this file with seed 42 (code included
  below, per the "synthetic data must ship its generator" rule), 300
  samples by default (the card's 100 via PipelineConfig(n_samples=100)
  - see Assumptions). Topology is copied exactly from the card's
  edge_index; impedances/setpoints are textbook-typical values of the
  widely published WSCC 3-machine 9-bus benchmark. VERIFIED in this
  module: the base case reproduces the classic published operating point
  (slack power ~71.6 MW, V in 0.996-1.04 p.u.) to within rounding. The
  exact per-branch values are NOT certified against any specific
  published source - verify before research use. License: this file is
  an educational sample; the generated data has no third-party
  restrictions.

# =============================================================================
# 6. WORKING CODE (map - where each requirement lives)
# =============================================================================
Happy path .............. PowerFlowGNNPipeline.run()  (case -> dataset ->
                          tensors -> training -> evaluation)
Edge cases .............. demonstrate_edge_cases(): missing values,
                          empty input, wrong types, extreme values,
                          constant features (each its own function)
Validation .............. GraphDataset.from_dataframe(), validate_edge_index(),
                          pydantic models BusModel/BranchModel/GridCaseModel
ELI5 walkthrough ........ eli5_walkthrough()
Visualisation .......... plot_input_network / plot_message_passing /
                          plot_training_curves / plot_predictions
Verification ............ run_self_checks(): hand-computed adjacency,
                          physics base case + KCL power balance,
                          dataset & training determinism, PyG cross-check

# =============================================================================
# 7. ELI5 CODE WALKTHROUGH
# =============================================================================
Run `eli5_walkthrough()` (called by main()): four friends in a row hold
candies; each round everyone rewrites their number by mixing their own
with their neighbours' (self 50%, less-popular neighbours weighted less).
Two printed rounds show how information travels along the row - exactly
what a GCN layer does to bus features. Figure fig_005_b1_message_passing.png
draws the same three snapshots.

# =============================================================================
# 8. VISUALISATION (exact file names)
# =============================================================================
fig_005_a1_input_network.png ...... (a) input: 9-bus topology coloured by
                                      net active power + feature heatmap
fig_005_b1_message_passing.png ..... (b) processing: one and two rounds of
                                      neighbour-mixing on the toy graph
fig_005_b2_training_curves.png ..... (b) processing: train/test loss vs epoch
fig_005_c1_predictions.png ......... (c) outcome: true-vs-predicted scatter
                                      per physical quantity (P, Q, V, delta)

# =============================================================================
# 9. EXPECTED OUTCOMES (MEASURED on this exact file, seed 42, 2 CPU cores,
#    torch 2.5.1 + torch-geometric 2.6.1; your numbers vary <~1% on other
#    machines, exactly 0 on the same machine)
# =============================================================================
Self-checks (STEP 1) ..... ALL PASS: [1] hand adjacency max|diff| 3e-08
                          (float32 rounding); [2] physics base case slack
                          power 71.64 MW (classic ~71.6), V in
                          [0.996, 1.040] p.u., 5 iterations, Kirchhoff
                          residual 3.7e-15 p.u.; [3] dataset regeneration
                          identical; [4] re-training loss diff exactly 0.0;
                          [5] from-scratch layer vs PyG GCNConv max|diff|
                          6e-08 (skipped, not failed, without PyG).
Dataset (STEP 2) ........ 300/300 samples converge in EXACTLY 5 Newton
                          iterations, 0 retries; dataframe (300, 37);
                          ranges: P [-9, 148] MW, Q [-21, 49] MVAr,
                          V [0.974, 1.038] p.u., delta [-8.5, 14.8] deg.
Training (STEP 4) ........ test loss 1.02 (epoch 0) -> 0.41 around epoch
                          1800, easing to 0.4146 at epoch 3000 (a mild,
                          visible overfit: train 0.2545); ~5-10 s total.
Evaluation (STEP 5) ...... TEST, per physical quantity:
                            P   RMSE 26.4 MW   R^2 0.34   (see below!)
                            Q   RMSE  5.6 MVAr R^2 0.89
                            V   RMSE  0.0042 p.u. R^2 0.91
                            delta RMSE 0.96 deg R^2 0.96
                          P is the headline LESSON, not a bug: the slack
                          bus sits 4 hops from load bus 8 - beyond a
                          3-layer receptive field - so its power is only
                          partially predictable. Exercise 1's 4th GCN
                          layer lifts P R^2 to ~0.8. V/angle predictions
                          are excellent (compare: the card's own outputs
                          show ~10% voltage errors).
Edge cases (STEP 6) ...... all scenarios raise/catch the documented
                          exception or apply the documented guard: ALL
                          PASS (10 OK lines).
Figures (STEP 8) ......... the four PNG files above are created
                          (~100 KB each).
Runtime ................. ~7 s end-to-end on 2 CPU cores.
Stochastic tolerance ..... with seeds fixed, run-to-run differences on
                          the same machine are 0.0; across machines expect
                          < ~1% on all reported metrics.

# =============================================================================
# 10. EXERCISES (hints only - solutions in 005_gnn_power_flow_exercises.py)
# =============================================================================
Exercise 1 - Data budget and depth. Sweep the dataset size (100 = the
  card's budget / 300 = default), the train fraction (0.3 / 0.5 / 0.7)
  and the hidden widths ((8,4), (32,16), (64,32)); plot test MSE. When
  does the model overfit (train << test) and when does it starve? Hint:
  reuse GCNTrainer with different TrainingConfig/hidden_dims; also try a
  4th GCN layer - which quantity improves most, and why (count hops
  from the slack bus to load bus 8)?
Exercise 2 - Does the graph matter? Compare (a) the GCN, (b) the same
  network on an EDGE-LESS graph (A_hat = I - a plain MLP), and (c) the
  GCN on RANDOMLY REWIRED edges. Hint: normalised adjacency of an empty
  edge_index is the identity; rewire by permuting the destination row of
  edge_index with a fixed-seed generator. Which quantity degrades most?
Exercise 3 - Contingency (N-1). Remove branch 5-7, regenerate the dataset
  with the SAME seed, then (a) evaluate the base-trained model on the
  damaged grid, (b) retrain on it. Hint: GridCaseModel is pydantic - build
  a variant without that branch; think about why GNNs do not automatically
  generalise across topology changes.

# =============================================================================
# TECHNICAL-CARD TRACEABILITY (notebook cell -> this module)
# =============================================================================
normalize_dataset()/slice_dataset() ... FeatureNormalizer / GraphDataset.split()
data_x/data_y build loop ................ GraphDataset.from_dataframe()
edge_index constant ..................... GridCaseModel.edge_index()
Net: GCNConv(2,32)-GCNConv(32,16)-GCNConv(16,2) + tanh
........................................ GCNRegressor (same sizes, same act)
Adam(lr=0.01), 3001 epochs, print every 300  GCNTrainer (same protocol)
loss on de-normalised outputs ........... normalised loss + physical RMSE
                                          report (documented improvement)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import math
import os
import random
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Third party
# ---------------------------------------------------------------------------
import matplotlib

# Headless machines (CI, sandboxes) get the non-interactive backend; the
# figures are ALWAYS saved to disk either way, which is what matters.


def _sys_platform_is_linux() -> bool:
    """True when running on Linux (used for the headless backend choice)."""
    import sys

    return sys.platform.startswith("linux")


if os.name == "posix" and not os.environ.get("DISPLAY") and _sys_platform_is_linux():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt          # noqa: E402  (after backend choice)
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402
import torch                              # noqa: E402
import torch.nn as nn                     # noqa: E402
import torch.nn.functional as F           # noqa: E402
from pydantic import BaseModel, ConfigDict, field_validator, model_validator  # noqa: E402

# Optional reference library: used ONLY to cross-check the from-scratch layer.
try:
    from torch_geometric.nn import GCNConv  # type: ignore

    TORCH_GEOMETRIC_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the learner's machine
    TORCH_GEOMETRIC_AVAILABLE = False


RANDOM_SEED = 42  # single seed constant, used everywhere (Section 4)


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    """Seed python, NumPy and PyTorch so every run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def section(title: str) -> None:
    """Print a visually distinct section header (same style as the card)."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def show_and_close(fig: plt.Figure) -> None:
    """Display on interactive desktops; always close to free memory."""
    if not matplotlib.get_backend().lower().startswith("agg"):
        plt.show()
    plt.close(fig)


# ===========================================================================
# SECTION 1 - DOMAIN VOCABULARY (pydantic: validated, foundational concepts)
# ===========================================================================
# Why pydantic here and not everywhere: buses, branches and grid cases are
# *data that crosses boundaries* (built by hand, from tables, from JSON) -
# exactly where validation pays off. The algorithms that chew on them
# (solver, trainer) are plain classes: they run hot and trust their inputs
# because the boundary already checked them.


class BusRole(str, Enum):
    """The three jobs a bus can have in a power-flow study.

    ELI5
    ----
    SLACK is the boss bus: it sets the clock (angle 0) and quietly absorbs
    whatever power is left over. PV is a generator bus: it holds its
    voltage like a thermostat holds temperature. PQ is a plain customer:
    it just consumes a fixed amount of power.
    """

    SLACK = "slack"
    PV = "pv"
    PQ = "pq"


class BusModel(BaseModel):
    """One bus (node) of the grid - a house on the street map.

    ELI5
    ----
    A bus is a connection point. Each one carries a little spec sheet:
    its job (role), how much it consumes (loads) and - for generator
    buses - the voltage it tries to hold.

    Notes
    -----
    ``p_gen_mw`` is ignored for SLACK (the slack's power is an output of
    the solve) and ``v_setpoint_pu`` is ignored for PQ (their voltage is
    an output); both defaults are kept for schema simplicity.
    """

    model_config = ConfigDict(extra="forbid")

    bus_id: int
    role: BusRole
    name: str = ""
    p_gen_mw: float = 0.0          # scheduled generation (PV buses only)
    p_load_mw: float = 0.0         # consumption, >= 0
    q_load_mvar: float = 0.0       # reactive consumption, >= 0
    v_setpoint_pu: float = 1.0     # held voltage (SLACK/PV buses only)

    @field_validator("bus_id")
    @classmethod
    def _positive_id(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"bus_id must be >= 1, got {v}")
        return v

    @field_validator("p_load_mw", "q_load_mvar", "p_gen_mw")
    @classmethod
    def _finite_nonneg(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"load/gen values must be finite and >= 0, got {v}")
        return v

    @field_validator("v_setpoint_pu")
    @classmethod
    def _sane_voltage(cls, v: float) -> float:
        if not math.isfinite(v) or not 0.5 < v < 1.5:
            raise ValueError(
                f"v_setpoint_pu should be a sane per-unit voltage (~0.9-1.1), got {v}"
            )
        return v


class BranchModel(BaseModel):
    """One branch (edge): a line or a transformer between two buses.

    ELI5
    ----
    A street between two houses. ``r_pu``/``x_pu`` (its *impedance*) say how
    hard it is to push power down that street; ``b_pu`` is the street's
    tiny parasitic "sidewalk charging" (only lines have it, transformers
    have ~0). Transformers are modelled as pure reactance (r = 0).
    """

    model_config = ConfigDict(extra="forbid")

    from_bus: int
    to_bus: int
    r_pu: float = 0.0
    x_pu: float
    b_pu: float = 0.0            # total line charging, split half/half
    is_transformer: bool = False

    @field_validator("from_bus", "to_bus")
    @classmethod
    def _positive_endpoints(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"bus ids must be >= 1, got {v}")
        return v

    @field_validator("r_pu", "x_pu", "b_pu")
    @classmethod
    def _finite(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"branch parameters must be finite and >= 0, got {v}")
        return v

    @field_validator("x_pu")
    @classmethod
    def _nonzero_reactance(cls, v: float) -> float:
        if v == 0:
            raise ValueError("x_pu must be > 0 (a zero-reactance branch is a short)")
        return v

    @model_validator(mode="after")
    def _not_a_self_loop(self) -> "BranchModel":
        if self.from_bus == self.to_bus:
            raise ValueError("a branch cannot loop a bus onto itself")
        return self


class GridCaseModel(BaseModel):
    """The whole grid: buses + branches + the MVA base (a validated graph).

    ELI5
    ----
    The neighbourhood map: the list of houses, the list of streets, and
    the convention for counting power (the MVA base). Building one runs
    the door-to-door checks: unique house numbers, every street connects
    two real houses, and you can walk from any house to any other.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    base_mva: float = 100.0
    buses: List[BusModel]
    branches: List[BranchModel]

    @field_validator("base_mva")
    @classmethod
    def _positive_base(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"base_mva must be > 0, got {v}")
        return v

    @model_validator(mode="after")
    def _consistent_grid(self) -> "GridCaseModel":
        ids = [b.bus_id for b in self.buses]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate bus_id values")
        known = set(ids)
        for br in self.branches:
            for end in (br.from_bus, br.to_bus):
                if end not in known:
                    raise ValueError(f"branch references unknown bus {end}")
        # Connectivity check (BFS): a disconnected grid would make the
        # power flow ill-posed and the GNN unable to pass messages.
        adjacency: Dict[int, List[int]] = {i: [] for i in ids}
        for br in self.branches:
            adjacency[br.from_bus].append(br.to_bus)
            adjacency[br.to_bus].append(br.from_bus)
        seen, stack = {ids[0]}, [ids[0]]
        while stack:
            for nxt in adjacency[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(seen) != len(ids):
            raise ValueError("grid is not connected - cannot solve power flow")
        return self

    # -- convenience accessors ---------------------------------------------
    @property
    def n_buses(self) -> int:
        return len(self.buses)

    def bus(self, bus_id: int) -> BusModel:
        for b in self.buses:
            if b.bus_id == bus_id:
                return b
        raise KeyError(f"no bus with id {bus_id}")

    def roles(self) -> List[BusRole]:
        """Role per bus, ordered by bus_id (node order for everything)."""
        return [self.bus(i).role for i in range(1, self.n_buses + 1)]

    def edge_index(self) -> torch.Tensor:
        """Directed edge list (2, 2E) in COO format, PyG-style.

        Each undirected branch becomes two directed edges - this is the
        exact tensor from the technical card (18 columns for 9 branches).
        """
        cols_src: List[int] = []
        cols_dst: List[int] = []
        for br in self.branches:
            cols_src += [br.from_bus - 1, br.to_bus - 1]
            cols_dst += [br.to_bus - 1, br.from_bus - 1]
        return torch.tensor([cols_src, cols_dst], dtype=torch.long)


# Role -> (feature names, target names) per node. This table is the single
# source of truth for "what each slot means" everywhere in the module.
ROLE_TABLE: Dict[BusRole, Tuple[List[str], List[str]]] = {
    # role        (input features x)        (outputs y the GNN must predict)
    BusRole.SLACK: (["V_set", "delta_ref"], ["P_gen", "Q_gen"]),
    BusRole.PV: (["P_gen", "V_set"], ["Q_gen", "delta"]),
    BusRole.PQ: (["P_load", "Q_load"], ["V", "delta"]),
}


def make_wscc9_case() -> GridCaseModel:
    """Build the WSCC-style 3-machine, 9-bus study case (the card's grid).

    Topology is copied verbatim from the technical card's ``edge_index``:
    branches 1-4, 4-5, 4-6, 5-7, 2-7, 7-8, 8-9, 3-9, 6-9 (1-based ids).
    Impedances and setpoints are textbook-typical WSCC values (100 MVA
    base, p.u.): generators at buses 1/2/3 hold 1.04 / 1.025 / 1.025 p.u.,
    machines 2 and 3 are scheduled at 163 / 85 MW, loads sit at buses
    5/6/8 (125+j50, 90+j30, 100+j35). The module's self-check verifies the
    classic base-case operating point (slack ~71.6 MW).
    """
    buses = [
        BusModel(bus_id=1, role=BusRole.SLACK, name="G1/slack", v_setpoint_pu=1.04),
        BusModel(bus_id=2, role=BusRole.PV, name="G2", p_gen_mw=163.0, v_setpoint_pu=1.025),
        BusModel(bus_id=3, role=BusRole.PV, name="G3", p_gen_mw=85.0, v_setpoint_pu=1.025),
        BusModel(bus_id=4, role=BusRole.PQ, name="T1 LV"),
        BusModel(bus_id=5, role=BusRole.PQ, name="load A", p_load_mw=125.0, q_load_mvar=50.0),
        BusModel(bus_id=6, role=BusRole.PQ, name="load B", p_load_mw=90.0, q_load_mvar=30.0),
        BusModel(bus_id=7, role=BusRole.PQ, name="T2 LV"),
        BusModel(bus_id=8, role=BusRole.PQ, name="load C", p_load_mw=100.0, q_load_mvar=35.0),
        BusModel(bus_id=9, role=BusRole.PQ, name="T3 LV"),
    ]
    branches = [
        BranchModel(from_bus=1, to_bus=4, x_pu=0.0576, is_transformer=True),
        BranchModel(from_bus=4, to_bus=5, r_pu=0.010, x_pu=0.085, b_pu=0.176),
        BranchModel(from_bus=4, to_bus=6, r_pu=0.017, x_pu=0.092, b_pu=0.158),
        BranchModel(from_bus=5, to_bus=7, r_pu=0.032, x_pu=0.161, b_pu=0.306),
        BranchModel(from_bus=2, to_bus=7, x_pu=0.0586, is_transformer=True),
        BranchModel(from_bus=7, to_bus=8, r_pu=0.0085, x_pu=0.072, b_pu=0.149),
        BranchModel(from_bus=8, to_bus=9, r_pu=0.0119, x_pu=0.1008, b_pu=0.209),
        BranchModel(from_bus=3, to_bus=9, x_pu=0.0586, is_transformer=True),
        BranchModel(from_bus=6, to_bus=9, r_pu=0.039, x_pu=0.170, b_pu=0.358),
    ]
    return GridCaseModel(
        name="WSCC-style 9-bus (technical-card topology)", buses=buses, branches=branches
    )


# ===========================================================================
# SECTION 2 - PHYSICS ENGINE: Newton-Raphson power flow (the "teacher")
# ===========================================================================


class PowerFlowDivergenceError(RuntimeError):
    """Raised when Newton-Raphson cannot converge (e.g. impossibly heavy loads).

    ELI5: the calculator walked back and forth trying to balance the
    books and gave up - the lights (mathematically) cannot stay on.
    """


@dataclass
class PowerFlowResult:
    """Solved electrical state of one snapshot of the grid."""

    converged: bool
    iterations: int
    v_pu: np.ndarray            # (N,) voltage magnitudes, per unit
    theta_deg: np.ndarray       # (N,) voltage angles, degrees
    p_bus_mw: np.ndarray        # (N,) NET active injection (gen - load), MW
    q_bus_mvar: np.ndarray      # (N,) NET reactive injection, MVAr


class NewtonRaphsonSolver:
    """Textbook Newton-Raphson AC power flow on a :class:`GridCaseModel`.

    ELI5
    ----
    The slow-but-correct accountant: it guesses all voltages, checks how
    badly the books fail to balance, computes which knob reduces the
    error the most (a Jacobian), turns all knobs at once, and repeats
    until the imbalance is microscopic.

    Implementation notes (deliberate teaching choices)
    ------------------------------------------------
    * The Jacobian is built by forward finite differences. An analytic
      Jacobian is faster but ~60 lines of sign-error-prone formulas; the
      FD version is short, always correct, and instant at 9 buses.
      Production tools (panpy, MATPOWER, PYPOWER) use analytic Jacobians.
    * Unknowns: angles at every non-slack bus + voltages at PQ buses.
      PV buses hold their voltage setpoint (no reactive limits modelled).
    """

    def __init__(self, case: GridCaseModel, tol_pu: float = 1e-8, max_iter: int = 30):
        self.case = case
        self.tol_pu = tol_pu
        self.max_iter = max_iter
        self.n = case.n_buses
        self.ybus = self._build_ybus()

    # -- network model -------------------------------------------------------
    def _build_ybus(self) -> np.ndarray:
        """Bus admittance matrix Y (complex, p.u.): the grid as linear algebra."""
        y = np.zeros((self.n, self.n), dtype=complex)
        for br in self.case.branches:
            i, j = br.from_bus - 1, br.to_bus - 1
            series = 1.0 / complex(br.r_pu, br.x_pu)
            y[i, i] += series + 1j * br.b_pu / 2.0
            y[j, j] += series + 1j * br.b_pu / 2.0
            y[i, j] -= series
            y[j, i] -= series
        return y

    # -- power-flow core -----------------------------------------------------
    def _roles(self) -> Tuple[int, List[int], List[int]]:
        roles = self.case.roles()
        slack = next(i for i, r in enumerate(roles) if r == BusRole.SLACK)
        pv = [i for i, r in enumerate(roles) if r == BusRole.PV]
        pq = [i for i, r in enumerate(roles) if r == BusRole.PQ]
        return slack, pv, pq

    def solve(self, load_p_mw: np.ndarray, load_q_mvar: np.ndarray) -> PowerFlowResult:
        """Solve the case for one loading snapshot.

        Parameters
        ----------
        load_p_mw, load_q_mvar : (N,) arrays, per-bus consumption in MW/MVAr
            (positive = consumption; generator P and voltage setpoints
            come from the case's bus models).

        Returns
        -------
        PowerFlowResult with converged=True, or raises
        :class:`PowerFlowDivergenceError`.
        """
        slack, _pv, pq = self._roles()
        base = self.case.base_mva
        # Net specified injection per bus (p.u.). The slack's P is left at
        # 0 in p_spec because it is an OUTPUT of the solve.
        p_spec = np.zeros(self.n)
        q_spec = np.zeros(self.n)
        for i, bus in enumerate(sorted(self.case.buses, key=lambda b: b.bus_id)):
            p_spec[i] = (bus.p_gen_mw - load_p_mw[i]) / base
            q_spec[i] = -load_q_mvar[i] / base
        non_slack = [i for i in range(self.n) if i != slack]

        theta = np.zeros(self.n)
        v = np.ones(self.n)
        for i, bus in enumerate(sorted(self.case.buses, key=lambda b: b.bus_id)):
            if bus.role in (BusRole.SLACK, BusRole.PV):
                v[i] = bus.v_setpoint_pu          # flat start keeps setpoints

        def mismatch(th: np.ndarray, vv: np.ndarray) -> np.ndarray:
            """P/Q book-keeping error (specification minus computed), p.u."""
            e = vv * np.exp(1j * th)
            s = e * np.conj(self.ybus @ e)         # complex injection per bus
            dp = p_spec - s.real
            dq = q_spec - s.imag
            return np.concatenate([dp[non_slack], dq[pq]])

        def unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            th = theta.copy()
            th[non_slack] = x[: len(non_slack)]
            vv = v.copy()
            vv[pq] = x[len(non_slack):]
            return th, vv

        x = np.concatenate([theta[non_slack], v[pq]])
        iterations = 0
        for _ in range(self.max_iter):
            iterations += 1
            m = mismatch(theta, v)
            if np.max(np.abs(m)) < self.tol_pu:
                e = v * np.exp(1j * theta)
                s = e * np.conj(self.ybus @ e)
                return PowerFlowResult(
                    converged=True,
                    iterations=iterations,
                    v_pu=v.copy(),
                    theta_deg=np.degrees(theta),
                    p_bus_mw=s.real * base,
                    q_bus_mvar=s.imag * base,
                )
            # Finite-difference Jacobian: perturb each unknown, watch the
            # mismatch move. 14 unknowns -> 14 cheap extra evaluations.
            jac = np.zeros((len(x), len(x)))
            for k in range(len(x)):
                h = 1e-7
                xp = x.copy()
                xp[k] += h
                th2, v2 = unpack(xp)
                jac[:, k] = (mismatch(th2, v2) - m) / h
            try:
                dx = np.linalg.solve(jac, m)
            except np.linalg.LinAlgError as exc:
                raise PowerFlowDivergenceError(f"singular Jacobian: {exc}") from exc
            x = x - dx
            theta, v = unpack(x)
        raise PowerFlowDivergenceError(
            f"no convergence after {self.max_iter} iterations "
            f"(max |mismatch| = {np.max(np.abs(mismatch(theta, v))):.2e} p.u.); "
            "the loading is probably beyond the solvable region"
        )

    def verify_balance(self, result: PowerFlowResult) -> float:
        """Kirchhoff sanity check: injection vs branch flows, max residual (p.u.).

        An independent re-derivation of the solution through branch
        currents; used by the module's self-checks. Should be ~1e-12.
        """
        e = result.v_pu * np.exp(1j * np.radians(result.theta_deg))
        inj = e * np.conj(self.ybus @ e)
        at_bus = np.zeros(self.n, dtype=complex)
        for br in self.case.branches:
            i, j = br.from_bus - 1, br.to_bus - 1
            z = complex(br.r_pu, br.x_pu)
            i_ij = (e[i] - e[j]) / z + 1j * br.b_pu / 2.0 * e[i]
            i_ji = (e[j] - e[i]) / z + 1j * br.b_pu / 2.0 * e[j]
            at_bus[i] += e[i] * np.conj(i_ij)
            at_bus[j] += e[j] * np.conj(i_ji)
        return float(np.max(np.abs(inj - at_bus)))


# ===========================================================================
# SECTION 3 - SYNTHETIC DATASET GENERATOR (replaces gnn_dataset.xlsx)
# ===========================================================================


@dataclass
class GenerationStats:
    """How the dataset generation went (printed in Expected Outcomes)."""

    n_samples: int
    n_retries: int
    iterations_min: int
    iterations_mean: float
    iterations_max: int


class SyntheticDatasetGenerator:
    """Generate the power-flow dataset by solving many loading snapshots.

    ELI5: draw random "how much power is everyone using today" numbers,
    let the accountant (Newton-Raphson) balance the books, and write the
    answer into a big table - one row per day, one column-pair per house.

    The output schema mirrors the technical card's ``gnn_dataset.xlsx``
    exactly: column 0 is a label ("Data k"), then 4 columns per bus:
    Bus<i>_Pgen|Pload, Bus<i>_Qgen|Qload, Bus<i>_Vgen|Vload,
    Bus<i>_dgen|dload. Generator buses report generation (positive =
    producing; the slack may go negative at light load - power can flow
    backwards); load buses report consumption (positive = using).
    """

    def __init__(
        self,
        case: GridCaseModel,
        n_samples: int = 100,
        seed: int = RANDOM_SEED,
        load_scale_range: Tuple[float, float] = (0.7, 1.3),
        max_retries: int = 5,
    ):
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        low, high = load_scale_range
        if not 0 < low <= high:
            raise ValueError(f"load_scale_range must be 0 < low <= high, got {load_scale_range}")
        self.case = case
        self.n_samples = n_samples
        self.seed = seed
        self.load_scale_range = load_scale_range
        self.max_retries = max_retries
        self.solver = NewtonRaphsonSolver(case)

    def column_names(self) -> List[str]:
        cols = ["PF Dataset"]
        for bus in sorted(self.case.buses, key=lambda b: b.bus_id):
            suffix = "gen" if bus.role in (BusRole.SLACK, BusRole.PV) else "load"
            cols += [
                f"Bus{bus.bus_id}_P{suffix}",
                f"Bus{bus.bus_id}_Q{suffix}",
                f"Bus{bus.bus_id}_V{suffix}",
                f"Bus{bus.bus_id}_d{suffix}",
            ]
        return cols

    def _base_loads(self) -> Tuple[np.ndarray, np.ndarray]:
        p = np.zeros(self.case.n_buses)
        q = np.zeros(self.case.n_buses)
        for i, bus in enumerate(sorted(self.case.buses, key=lambda b: b.bus_id)):
            p[i] = bus.p_load_mw
            q[i] = bus.q_load_mvar
        return p, q

    def generate(self) -> Tuple[pd.DataFrame, GenerationStats]:
        """Solve ``n_samples`` random loadings and return (dataframe, stats)."""
        rng = np.random.default_rng(self.seed)  # PCG64: stable across versions
        base_p, base_q = self._base_loads()
        load_mask = base_p > 0  # only true load buses vary (5, 6, 8 here)
        rows: List[List[float]] = []
        retries = 0
        iterations: List[int] = []
        for k in range(self.n_samples):
            for _attempt in range(self.max_retries):
                # One scale factor per load bus per sample; the SAME factor
                # scales that bus's P and Q (constant power factor - see
                # Assumptions). Independent per bus so the GNN must learn
                # genuinely different operating points.
                scales = rng.uniform(*self.load_scale_range, size=int(load_mask.sum()))
                p_load = base_p.copy()
                q_load = base_q.copy()
                p_load[load_mask] = base_p[load_mask] * scales
                q_load[load_mask] = base_q[load_mask] * scales
                try:
                    res = self.solver.solve(p_load, q_load)
                    break
                except PowerFlowDivergenceError:
                    retries += 1
            else:  # pragma: no cover - never hit at +/-30% on this grid
                raise RuntimeError("could not draw a solvable loading snapshot")
            iterations.append(res.iterations)
            row: List[float] = [k + 1]
            for i, bus in enumerate(sorted(self.case.buses, key=lambda b: b.bus_id)):
                if bus.role in (BusRole.SLACK, BusRole.PV):
                    row += [res.p_bus_mw[i], res.q_bus_mvar[i], res.v_pu[i], res.theta_deg[i]]
                else:
                    row += [-res.p_bus_mw[i], -res.q_bus_mvar[i], res.v_pu[i], res.theta_deg[i]]
            rows.append(row)
        df = pd.DataFrame(rows, columns=self.column_names())
        stats = GenerationStats(
            n_samples=self.n_samples,
            n_retries=retries,
            iterations_min=int(min(iterations)),
            iterations_mean=float(np.mean(iterations)),
            iterations_max=int(max(iterations)),
        )
        return df, stats


# ===========================================================================
# SECTION 4 - ML DATA PIPELINE: normalizer + graph dataset
# ===========================================================================


class FeatureNormalizer:
    """Z-score normalizer, fit on TRAIN data only (no leakage).

    ELI5: the GNN likes small, comparable numbers. This helper subtracts
    the typical value and divides by the typical spread, and remembers
    how to undo it so we can read predictions back in real units.

    ``per_cell=True`` (the default here) z-scores EVERY (bus, slot)
    channel with its own statistics. This matters enormously on this
    problem: the card's dataset mixes megawatt-scale quantities with
    voltage magnitudes around 1.0 p.u. inside the same two slots. With
    one scalar (the card) - or even per-slot - statistics, voltage
    errors contribute ~0.01% of the loss, so the optimizer happily
    ignores them (the card's own voltage predictions were visibly poor
    for exactly this reason). Per-channel z-scoring gives every
    physical quantity equal weight in the loss.

    The technical card ALSO normalised with statistics of the FULL
    dataset (a subtle data leak: test-set information enters training).
    This class fixes that too, and guards the zero-variance case (the
    slack bus has CONSTANT inputs, which would produce NaNs).
    """

    def __init__(self, per_cell: bool = True):
        self.per_cell = per_cell
        self._fitted = False
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "FeatureNormalizer":
        """Learn mean/std from an (S, N, F) array (train split only!).

        per_cell=True  -> statistics per (bus, slot) channel, shape (N, F)
        per_cell=False -> statistics per slot across all buses, shape (F,)
        """
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            raise ValueError("cannot fit a normalizer on empty data")
        if not np.isfinite(x).all():
            raise ValueError("cannot fit a normalizer on non-finite data (NaN/inf)")
        if self.per_cell:
            if x.ndim != 3:
                raise ValueError("per_cell=True needs an (S, N, F) array, "
                                 f"got shape {x.shape}")
            self.means = x.mean(axis=0)
            stds = x.std(axis=0)
        else:
            flat = x.reshape(-1, x.shape[-1])
            self.means = flat.mean(axis=0)
            stds = flat.std(axis=0)
        # Constant channels (e.g. the slack bus's fixed V and angle) have
        # std ~ 0; dividing would produce inf/NaN. Guard: treat as 1.0 so
        # the z-score is exactly 0 (the channel carries no information).
        self.stds = np.where(stds < 1e-12, 1.0, stds)
        self._fitted = True
        return self

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("normalizer used before fit()")

    def _params(self, like: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Statistics as broadcastable tensors matching x's dtype."""
        mean = torch.as_tensor(self.means, dtype=like.dtype)
        std = torch.as_tensor(self.stds, dtype=like.dtype)
        if self.per_cell:
            mean, std = mean.unsqueeze(0), std.unsqueeze(0)   # (1, N, F)
        else:
            mean, std = mean.view(1, 1, -1), std.view(1, 1, -1)
        return mean, std

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """(S, N, F) -> z-scored tensor (keeps device/dtype of x)."""
        self._check()
        mean, std = self._params(x)
        return (x - mean) / std

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        """z-scored tensor -> physical units (used to report real errors)."""
        self._check()
        mean, std = self._params(x)
        return x * std + mean


def validate_edge_index(edge_index: torch.Tensor, n_nodes: int) -> None:
    """Validate a COO-format edge list before it reaches a model.

    Raises TypeError for wrong type/dtype and ValueError for bad shape or
    out-of-range node ids. An empty (2, 0) tensor is ALLOWED - the graph
    with no edges is the "plain MLP" ablation used in Exercise 2.
    """
    if not torch.is_tensor(edge_index):
        raise TypeError(f"edge_index must be a torch.Tensor, got {type(edge_index).__name__}")
    if edge_index.dtype != torch.long:
        raise TypeError(f"edge_index must have dtype torch.long, got {edge_index.dtype}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape (2, E), got tuple({list(edge_index.shape)})"
        )
    if edge_index.numel():
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= n_nodes:
            raise ValueError(
                f"edge_index node ids must be in [0, {n_nodes - 1}], "
                f"got [{int(edge_index.min())}, {int(edge_index.max())}]"
            )


@dataclass
class GraphDataset:
    """The card's data_x/data_y build loop, refactored and validated.

    Per-bus node inputs/outputs follow the technical card exactly:

        SLACK bus : x = (V, delta)   y = (P, Q)      boss bus: specs are
                                                    the reference, flows out
        PV buses  : x = (P, V)       y = (Q, delta)  generators: P and V set
        PQ buses  : x = (P, Q)       y = (V, delta)  loads: P/Q set, V unknown

    The mapping is implemented VECTORISED with role masks - mathematically
    identical to the card's iloc() loop, but O(1) index lookups, no magic
    column numbers, and it validates every input first.
    """

    x: torch.Tensor                 # (S, N, 2) node features, physical units
    y: torch.Tensor                 # (S, N, 2) node targets, physical units
    edge_index: torch.Tensor        # (2, 2E) long
    roles: List[BusRole]            # node order = bus_id - 1
    case: GridCaseModel

    def __post_init__(self) -> None:
        validate_edge_index(self.edge_index, self.n_nodes)
        if self.x.ndim != 3 or self.y.ndim != 3:
            raise ValueError(
                f"x and y must be (S, N, 2) tensors, got {tuple(self.x.shape)} / {tuple(self.y.shape)}"
            )
        if self.x.shape != self.y.shape or self.x.shape[1] != self.n_nodes or self.x.shape[2] != 2:
            raise ValueError(f"inconsistent x/y shapes: {tuple(self.x.shape)} vs {tuple(self.y.shape)}")
        if self.x.shape[0] == 0:
            raise ValueError("dataset is empty (0 samples)")
        if not torch.isfinite(self.x).all() or not torch.isfinite(self.y).all():
            raise ValueError("x/y contain NaN or inf values")

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, case: GridCaseModel) -> "GraphDataset":
        """Build tensors from a dataframe in the card's 37-column schema.

        Raises TypeError for non-dataframes and ValueError for empty
        inputs, missing columns, non-numeric cells, or missing values.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"expected pandas.DataFrame, got {type(df).__name__}")
        cols = [c for c in SyntheticDatasetGenerator(case).column_names() if c != "PF Dataset"]
        if df.empty:
            raise ValueError("dataframe is empty (0 rows)")
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"dataframe is missing columns: {missing}")
        # Coerce numerics; strings become NaN so a single check catches
        # both missing values and wrong types with a helpful message.
        values = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            bad = np.argwhere(~np.isfinite(values))
            r, c = bad[0]
            raise ValueError(
                f"missing or non-numeric value at row {r}, column '{cols[c]}' "
                f"(value: {df[cols[c]].iloc[r]!r})"
            )
        roles = case.roles()
        n = case.n_buses
        s = len(df)
        p = values[:, 0::4]     # (S, N) per-bus P (generation at gen buses)
        q = values[:, 1::4]    # (S, N) per-bus Q
        v = values[:, 2::4]
        d = values[:, 3::4]
        # Role masks -> vectorised slot composition (see class docstring).
        m_slack = np.array([r == BusRole.SLACK for r in roles])
        m_pv = np.array([r == BusRole.PV for r in roles])
        m_pq = np.array([r == BusRole.PQ for r in roles])
        # x slot 0: slack -> V, others -> P ; slot 1: slack -> delta, PV -> V, PQ -> Q
        x0 = np.where(m_slack, v, p)
        x1 = np.where(m_slack, d, np.where(m_pv, v, q))
        # y slot 0: slack -> P, PV -> Q, PQ -> V ; slot 1: slack -> Q, others -> delta
        y0 = np.where(m_slack, p, np.where(m_pv, q, v))
        y1 = np.where(m_slack, q, d)
        x = torch.tensor(np.stack([x0, x1], axis=2), dtype=torch.float32)
        y = torch.tensor(np.stack([y0, y1], axis=2), dtype=torch.float32)
        return cls(x=x, y=y, edge_index=case.edge_index(), roles=roles, case=case)

    # -- properties ----------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.roles)

    @property
    def n_samples(self) -> int:
        return int(self.x.shape[0])

    def role_mask(self, role: BusRole) -> np.ndarray:
        return np.array([r == role for r in self.roles])

    def target_masks(self) -> Dict[str, np.ndarray]:
        """(N, 2) boolean masks: which (node, slot) cells hold each quantity.

        One mask per physical quantity (P, Q, V, delta) - the key to
        evaluating a heterogeneous-target model in real units. Built from
        ROLE_TABLE, the single source of truth.
        """
        n = self.n_nodes
        masks = {
            name: np.zeros((n, 2), dtype=bool)
            for name in ["P_gen", "Q_gen", "V", "delta", "P_load", "Q_load"]
        }
        for i, role in enumerate(self.roles):
            for slot, name in enumerate(ROLE_TABLE[role][1]):
                masks[name][i, slot] = True
        # Merge generation/load bookkeeping into the physical quantities.
        masks["P"] = masks["P_gen"] | masks["P_load"]
        masks["Q"] = masks["Q_gen"] | masks["Q_load"]
        return masks

    def split(self, train_fraction: float) -> Tuple["GraphDataset", "GraphDataset"]:
        """Deterministic head/tail split (faithful to the card: no shuffle)."""
        if not 0.0 < train_fraction < 1.0:
            raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
        cut = int(self.n_samples * train_fraction)
        if cut == 0 or cut == self.n_samples:
            raise ValueError(
                f"train_fraction={train_fraction} leaves an empty split "
                f"({self.n_samples} samples)"
            )
        shared = dict(edge_index=self.edge_index, roles=self.roles, case=self.case)
        return (
            GraphDataset(x=self.x[:cut], y=self.y[:cut], **shared),
            GraphDataset(x=self.x[cut:], y=self.y[cut:], **shared),
        )

    def quantity_stats(self) -> pd.DataFrame:
        """Per-quantity ranges of the TARGETS (physical units) - dataset overview."""
        masks = self.target_masks()
        rows = []
        units = {"P": "MW", "Q": "MVAr", "V": "p.u.", "delta": "deg"}
        y_np = self.y.numpy()
        for quantity in ["P", "Q", "V", "delta"]:
            vals = y_np[:, masks[quantity]]
            rows.append(
                dict(
                    quantity=f"{quantity} [{units[quantity]}]",
                    count=vals.size,
                    mean=vals.mean(),
                    std=vals.std(),
                    min=vals.min(),
                    max=vals.max(),
                )
            )
        return pd.DataFrame(rows)


# ===========================================================================
# SECTION 5 - MODELS: the GCN, from scratch first (PyG only cross-checks)
# ===========================================================================


def normalized_adjacency(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Symmetric-normalised adjacency with self loops: A_hat = D^-1/2 (A+I) D^-1/2.

    ELI5: the "who listens to whom, and how loudly" table. You always
    listen to yourself (self loop) and to each neighbour, but a neighbour
    with many other neighbours gets a smaller vote - popularity dilutes.

    This is exactly Kipf & Welling (2017)'s propagation rule and what
    PyG's GCNConv computes with add_self_loops=True, normalize='sym'.
    A hand-computed 3-node example is asserted in run_self_checks().
    """
    validate_edge_index(edge_index, num_nodes)
    a = torch.zeros(num_nodes, num_nodes)
    if edge_index.numel():
        a[edge_index[1], edge_index[0]] = 1.0
    a = a + torch.eye(num_nodes)
    deg = a.sum(dim=1)
    d_inv_sqrt = deg.pow(-0.5)          # degrees >= 1 (self loops): safe
    return d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :]


class GraphConvolution(nn.Module):
    """One GCN layer, written from first principles: X' = A_hat @ (X W) + b.

    The bias is added AFTER neighbour-mixing - the same convention as
    PyG's GCNConv (verified bit-for-bit in run_self_checks[5]): each
    node's own contribution already arrives through its self-loop, so
    the bias belongs at the end, once per output channel.

    DRY note: this single layer class IS the GCN - the regressor below
    only stacks it; the ELI5 walkthrough and the self-checks call the same
    `normalized_adjacency`. PyG's GCNConv is used elsewhere ONLY to prove
    this implementation agrees with the reference.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        if in_dim < 1 or out_dim < 1:
            raise ValueError("layer dimensions must be >= 1")
        self.linear = nn.Linear(in_dim, out_dim, bias=False)   # messages only
        self.bias = nn.Parameter(torch.zeros(out_dim))         # added post-mix

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        """x (B, N, in) -> (B, N, out); a_hat is the (N, N) mixing table."""
        h = self.linear(x)                                   # (B, N, out)
        return torch.einsum("ij,bjf->bif", a_hat, h) + self.bias


class GCNRegressor(nn.Module):
    """The technical card's ``Net``: 3 GCN layers 2->32->16->2 with tanh.

    Faithful to the card: tanh after conv1 and conv2, linear output.
    ``hidden_dims`` and depth are configurable for Exercise 1.

    Batch note: every graph in a dataset shares ONE topology, so instead
    of a DataLoader the forward pass takes (B, N, F) tensors and one
    cached A_hat - mathematically identical to PyG batching, much
    simpler, and faster. (PyG's Batch does exactly this flattening.)
    """

    def __init__(
        self,
        edge_index: torch.Tensor,
        n_nodes: int,
        in_dim: int = 2,
        hidden_dims: Sequence[int] = (32, 16),
        out_dim: int = 2,
    ):
        super().__init__()
        # Buffer: part of the model state (saved with state_dict) but not
        # trainable. This is where the GRAPH enters the network.
        self.register_buffer("a_hat", normalized_adjacency(edge_index, n_nodes))
        dims = [int(in_dim), *(int(h) for h in hidden_dims), int(out_dim)]
        self.layers = nn.ModuleList(
            GraphConvolution(i, o) for i, o in zip(dims, dims[1:])
        )
        self.n_hidden = len(hidden_dims)

    def forward(self, x: torch.Tensor, edge_index: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B, N, in) -> (B, N, out). ``edge_index`` accepted for API parity."""
        for k, layer in enumerate(self.layers):
            x = layer(x, self.a_hat)
            if k < self.n_hidden:               # faithful: no tanh on output layer
                x = torch.tanh(x)
        return x


# ===========================================================================
# SECTION 6 - TRAINING & EVALUATION
# ===========================================================================


class TrainingConfig(BaseModel):
    """Hyper-parameters of the training loop (validated - it is a boundary).

    Defaults mirror the technical card: Adam, lr 0.01, 3001 epochs,
    progress printed every 300 epochs.
    """

    model_config = ConfigDict(extra="forbid")

    epochs: int = 3001
    learning_rate: float = 0.01
    seed: int = RANDOM_SEED
    log_every: int = 300
    verbose: bool = True

    @field_validator("epochs", "log_every")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"must be >= 1, got {v}")
        return v

    @field_validator("learning_rate")
    @classmethod
    def _positive_lr(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"learning_rate must be > 0, got {v}")
        return v


@dataclass
class QuantityMetrics:
    """Evaluation of one physical quantity (e.g. V in p.u.)."""

    quantity: str
    unit: str
    n_points: int
    rmse: float
    r2: float


@dataclass
class EvaluationReport:
    """Everything needed to judge the model, in one object."""

    normalized_mse: float                 # loss in the space we optimise
    per_quantity: List[QuantityMetrics]   # errors in physical units

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                dict(
                    quantity=f"{m.quantity} [{m.unit}]",
                    rmse=round(m.rmse, 4),
                    r2=round(m.r2, 4),
                    n_points=m.n_points,
                )
                for m in self.per_quantity
            ]
        )


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination (1 = perfect, 0 = predict-the-mean).

    Written by hand (3 lines) rather than importing scikit-learn for one
    function; sklearn.metrics.r2_score is a drop-in replacement.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 1e-12:                    # degenerate: constant target
        return 1.0 if ss_res <= 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


class GCNTrainer:
    """Full-batch trainer - the card's loop, refactored and instrumented.

    The card used a DataLoader with batch_size=100 over 50 training
    graphs, i.e. ONE full batch per epoch: plain full-batch gradient
    descent. We make that explicit (simpler + faster); the numbers are
    directly comparable.
    """

    def __init__(self, model: nn.Module, config: TrainingConfig = TrainingConfig()):
        self.model = model
        self.config = config
        self.train_loss_history: List[float] = []
        self.test_loss_history: List[float] = []
        self._fitted = False

    def fit(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_test: Optional[torch.Tensor] = None,
        y_test: Optional[torch.Tensor] = None,
    ) -> "GCNTrainer":
        """Train on normalised tensors; record train (and test) loss per epoch."""
        torch.manual_seed(self.config.seed)   # reproducible init AND training
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        for epoch in range(self.config.epochs):
            self.model.train()
            optimizer.zero_grad()
            loss = F.mse_loss(self.model(x_train), y_train)
            loss.backward()
            optimizer.step()
            self.train_loss_history.append(float(loss.item()))
            if x_test is not None and y_test is not None:
                self.model.eval()
                with torch.no_grad():
                    self.test_loss_history.append(
                        float(F.mse_loss(self.model(x_test), y_test).item())
                    )
            if self.config.verbose and epoch % self.config.log_every == 0:
                msg = f"Epoch: {epoch:04d}, train loss: {self.train_loss_history[-1]:.4f}"
                if self.test_loss_history:
                    msg += f", test loss: {self.test_loss_history[-1]:.4f}"
                print(msg)
        self._fitted = True
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Model outputs in NORMALISED target space."""
        if not self._fitted:
            raise RuntimeError("trainer used before fit()")
        self.model.eval()
        with torch.no_grad():
            return self.model(x)

    def evaluate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        y_normalizer: FeatureNormalizer,
        target_masks: Dict[str, np.ndarray],
    ) -> EvaluationReport:
        """Normalised MSE + per-quantity RMSE/R^2 in physical units.

        Works even on an UNFITTED trainer (e.g. a model whose weights
        were copied from another topology - Exercise 3): only
        :meth:`predict` insists on fit() being called first.
        """
        self.model.eval()
        with torch.no_grad():
            pred = self.model(x)
        normalized_mse = float(F.mse_loss(pred, y).item())
        y_true = y_normalizer.inverse_transform(y).numpy()
        y_pred = y_normalizer.inverse_transform(pred).numpy()
        units = {"P": "MW", "Q": "MVAr", "V": "p.u.", "delta": "deg"}
        metrics: List[QuantityMetrics] = []
        for quantity in ["P", "Q", "V", "delta"]:
            mask = target_masks[quantity]
            t = y_true[:, mask]
            p = y_pred[:, mask]
            metrics.append(
                QuantityMetrics(
                    quantity=quantity,
                    unit=units[quantity],
                    n_points=int(t.size),
                    rmse=float(np.sqrt(np.mean((t - p) ** 2))),
                    r2=float(r2_score(t.ravel(), p.ravel())),
                )
            )
        return EvaluationReport(normalized_mse=normalized_mse, per_quantity=metrics)


def make_sample_comparison(
    y_true_phys: torch.Tensor,
    y_pred_phys: torch.Tensor,
    case: GridCaseModel,
    sample_idx: int,
) -> pd.DataFrame:
    """One test sample, per-bus: true vs predicted, in real units.

    This is the card's notebook cell 11 ("Train output / prediction")
    made legible: each row names WHAT it is predicting, because the two
    output slots mean different things on different bus roles.
    """

    def fmt(quantity: str, value: float) -> str:
        return f"{value:.3f}" if quantity == "V" else f"{value:.2f}"

    roles = case.roles()
    t = y_true_phys.numpy()
    p = y_pred_phys.numpy()
    rows = []
    for i, bus in enumerate(sorted(case.buses, key=lambda b: b.bus_id)):
        names = ROLE_TABLE[roles[i]][1]
        rows.append(
            dict(
                bus=bus.bus_id,
                role=roles[i].value.upper(),
                target_0=f"{names[0]}",
                true_0=fmt(names[0], t[sample_idx, i, 0]),
                pred_0=fmt(names[0], p[sample_idx, i, 0]),
                target_1=f"{names[1]}",
                true_1=fmt(names[1], t[sample_idx, i, 1]),
                pred_1=fmt(names[1], p[sample_idx, i, 1]),
            )
        )
    return pd.DataFrame(rows)


# ===========================================================================
# SECTION 7 - SELF-CHECKS (verify / validate BEFORE trusting anything)
# ===========================================================================


def _check_adjacency_hand_example() -> bool:
    """A_hat for the 3-node path must equal the hand-computed matrix."""
    edge = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    expected = np.array(
        [
            [1 / 2, 1 / math.sqrt(6), 0.0],
            [1 / math.sqrt(6), 1 / 3, 1 / math.sqrt(6)],
            [0.0, 1 / math.sqrt(6), 1 / 2],
        ]
    )
    got = normalized_adjacency(edge, 3).numpy()
    diff = float(np.max(np.abs(got - expected)))
    print(f"  [1] hand-computed A_hat (3-node path)      max|diff| = {diff:.1e}")
    # Tolerance is float32 rounding, not sloppiness: the torch computation
    # runs in float32, the hand values in float64 (~4e-8 relative error).
    return diff < 1e-6


def _check_power_flow_base_case() -> bool:
    """Base case must reproduce the classic WSCC operating point."""
    case = make_wscc9_case()
    solver = NewtonRaphsonSolver(case)
    loads = np.zeros(case.n_buses)
    qs = np.zeros(case.n_buses)
    for i, bus in enumerate(sorted(case.buses, key=lambda b: b.bus_id)):
        loads[i] = bus.p_load_mw
        qs[i] = bus.q_load_mvar
    res = solver.solve(loads, qs)
    residual = solver.verify_balance(res)
    ok = (
        res.converged
        and 60.0 < res.p_bus_mw[0] < 90.0      # classic ~71.6 MW
        and 0.98 < res.v_pu.min() < 1.06
        and residual < 1e-8
    )
    print(
        f"  [2] base case: slack P = {res.p_bus_mw[0]:.2f} MW (classic ~71.6), "
        f"V range [{res.v_pu.min():.3f}, {res.v_pu.max():.3f}] p.u., "
        f"{res.iterations} iterations, KCL residual {residual:.1e} p.u."
    )
    return ok


def _check_dataset_determinism() -> bool:
    """Two generators, same seed -> identical dataframes."""
    case = make_wscc9_case()
    df1, _ = SyntheticDatasetGenerator(case, n_samples=10, seed=7).generate()
    df2, _ = SyntheticDatasetGenerator(case, n_samples=10, seed=7).generate()
    same = df1.equals(df2)
    print(f"  [3] dataset regeneration identical (seed 7, 10 samples): {same}")
    return same


def _check_training_determinism() -> bool:
    """Same seed -> bit-identical training loss on this machine."""
    case = make_wscc9_case()
    gen = SyntheticDatasetGenerator(case, n_samples=20, seed=7)
    df, _ = gen.generate()
    ds = GraphDataset.from_dataframe(df, case)
    losses = []
    for _run in range(2):
        torch.manual_seed(123)
        model = GCNRegressor(ds.edge_index, ds.n_nodes, hidden_dims=(8, 4))
        cfg = TrainingConfig(epochs=150, seed=123, log_every=10_000, verbose=False)
        trainer = GCNTrainer(model, cfg).fit(ds.x, ds.y)
        losses.append(trainer.train_loss_history[-1])
    diff = abs(losses[0] - losses[1])
    print(f"  [4] re-training determinism: final losses {losses[0]:.6f} vs {losses[1]:.6f} (diff {diff:.1e})")
    return diff < 1e-9


def _check_pyg_equivalence() -> Optional[bool]:
    """From-scratch layer vs torch_geometric.GCNConv with copied weights."""
    if not TORCH_GEOMETRIC_AVAILABLE:
        print("  [5] PyG cross-check SKIPPED (torch-geometric not installed)")
        return None
    torch.manual_seed(11)
    scratch = GraphConvolution(2, 5)
    pyg_conv = GCNConv(2, 5)
    try:  # both models: Linear WITHOUT bias, then A_hat mixing, then bias
        pyg_conv.lin.weight.data.copy_(scratch.linear.weight.data)
        pyg_conv.bias.data.copy_(scratch.bias.data)
        edge = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long)
        x = torch.randn(1, 4, 2)
        out_scratch = scratch(x, normalized_adjacency(edge, 4))
        out_pyg = pyg_conv(x.reshape(4, 2), edge).reshape(1, 4, 5)
        diff = float((out_scratch - out_pyg).abs().max())
        print(f"  [5] scratch GraphConvolution vs PyG GCNConv: max|diff| = {diff:.1e}")
        return diff < 1e-5
    except AttributeError as exc:  # PyG internals changed across versions
        print(f"  [5] PyG cross-check SKIPPED (API mismatch: {exc})")
        return None


def run_self_checks() -> bool:
    """Run every check; return True only if all passed."""
    print("Self-checks (hand math, physics, determinism, reference library):")
    results = [
        _check_adjacency_hand_example(),
        _check_power_flow_base_case(),
        _check_dataset_determinism(),
        _check_training_determinism(),
        _check_pyg_equivalence(),
    ]
    hard = [r for r in results if r is not None]
    ok = all(hard)
    print(f"  => {'ALL CHECKS PASSED' if ok else 'CHECKS FAILED'}")
    return ok


# ===========================================================================
# SECTION 8 - EDGE CASES AND FAILURE SCENARIOS (each its own function)
# ===========================================================================


def edge_case_missing_values(df: pd.DataFrame, case: GridCaseModel) -> bool:
    """A NaN anywhere in the numeric block must raise a helpful ValueError."""
    broken = df.head(3).copy()
    broken.iloc[0, 1] = np.nan                 # hole in Bus1_Pgen
    try:
        GraphDataset.from_dataframe(broken, case)
        print("  [missing values]  FAIL - no error raised")
        return False
    except ValueError as exc:
        print(f"  [missing values]  OK - ValueError: {exc}")
        return True


def edge_case_empty_input(case: GridCaseModel) -> bool:
    """An empty dataframe (0 rows / no columns) must be rejected."""
    outcomes = []
    for label, frame in [
        ("0-row frame", pd.DataFrame(columns=[c for c in df_columns(case)])),
        ("0-column frame", pd.DataFrame()),
    ]:
        try:
            GraphDataset.from_dataframe(frame, case)
            outcomes.append(False)
            print(f"  [empty input]    FAIL - {label} accepted")
        except (ValueError, TypeError) as exc:
            outcomes.append(True)
            print(f"  [empty input]    OK ({label}) - {type(exc).__name__}: {exc}")
    return all(outcomes)


def edge_case_wrong_types(df: pd.DataFrame, case: GridCaseModel) -> bool:
    """Wrong container type, wrong dtype, out-of-range ids, string cells."""
    ok = True
    try:  # (a) not a dataframe at all
        GraphDataset.from_dataframe([1, 2, 3], case)     # type: ignore[arg-type]
        ok = False
        print("  [wrong types]    FAIL - list accepted")
    except TypeError as exc:
        print(f"  [wrong types]    OK (list) - TypeError: {exc}")
    try:  # (b) float dtype edge_index
        validate_edge_index(torch.tensor([[0.0, 1.0], [1.0, 0.0]]), 9)
        ok = False
        print("  [wrong types]    FAIL - float edge_index accepted")
    except TypeError as exc:
        print(f"  [wrong types]    OK (float dtype) - TypeError: {exc}")
    try:  # (c) node id outside [0, N)
        validate_edge_index(torch.tensor([[0], [99]], dtype=torch.long), 9)
        ok = False
        print("  [wrong types]    FAIL - out-of-range id accepted")
    except ValueError as exc:
        print(f"  [wrong types]    OK (id 99) - ValueError: {exc}")
    broken = df.head(2).copy()
    # Cast the column to object FIRST so writing a string does not fight
    # the float dtype (avoids pandas' deprecated implicit downcasting).
    first_col = broken.columns[1]
    broken[first_col] = broken[first_col].astype(object)
    broken.iloc[0, 1] = "oops"                # (d) a string in a numeric cell
    try:
        GraphDataset.from_dataframe(broken, case)
        ok = False
        print("  [wrong types]    FAIL - string cell accepted")
    except ValueError as exc:
        print(f"  [wrong types]    OK (string cell) - ValueError: {exc}")
    return ok


def edge_case_extreme_values(case: GridCaseModel, model: nn.Module) -> bool:
    """(a) ~3x loads diverge Newton-Raphson; (b) 60-sigma inputs stay finite."""
    ok = True
    solver = NewtonRaphsonSolver(case)
    loads = np.zeros(case.n_buses)
    qs = np.zeros(case.n_buses)
    for i, bus in enumerate(sorted(case.buses, key=lambda b: b.bus_id)):
        loads[i] = bus.p_load_mw * 3.0          # ~950 MW through a 9-bus grid
        qs[i] = bus.q_load_mvar * 3.0
    try:
        solver.solve(loads, qs)
        ok = False
        print("  [extreme values] FAIL - 3x loads unexpectedly converged")
    except PowerFlowDivergenceError as exc:
        print(f"  [extreme values] OK (3x loads) - PowerFlowDivergenceError: {str(exc)[:70]}...")
    # A 60-sigma feature is NOT a crash: the network's last layer is
    # linear, so it extrapolates (badly). Real systems must clip or flag.
    x_extreme = torch.zeros(1, case.n_buses, 2)
    x_extreme[0, 4, 0] = 60.0                   # 60 standard deviations
    with torch.no_grad():
        out = model(x_extreme)
    finite = bool(torch.isfinite(out).all())
    ok = ok and finite
    print(
        f"  [extreme values] OK (60-sigma input) - output finite: {finite} "
        "(extrapolation is undefined behaviour - flag, don't trust)"
    )
    return ok


def edge_case_constant_feature() -> bool:
    """Zero-variance features must not produce NaN via the std guard."""
    norm = FeatureNormalizer()
    x = torch.full((5, 9, 2), 3.14)             # every value identical
    try:
        z = norm.fit(np.full((5, 9, 2), 3.14)).transform(x)
        ok = bool(torch.isfinite(z).all()) and float(z.abs().max()) == 0.0
        print(f"  [constant feat.] OK - z-score of constant column is 0, no NaN (max|z| = {float(z.abs().max()):.1f})")
        return ok
    except Exception as exc:                    # noqa: BLE001 - report, don't hide
        print(f"  [constant feat.] FAIL - raised {type(exc).__name__}: {exc}")
        return False


def df_columns(case: GridCaseModel) -> List[str]:
    """The 36 numeric column names of the card's schema (helper for demos)."""
    return [c for c in SyntheticDatasetGenerator(case).column_names() if c != "PF Dataset"]


def demonstrate_edge_cases(df: pd.DataFrame, case: GridCaseModel, model: nn.Module) -> bool:
    """Run every edge-case scenario; return True iff all behaved as specified."""
    results = [
        edge_case_missing_values(df, case),
        edge_case_empty_input(case),
        edge_case_wrong_types(df, case),
        edge_case_extreme_values(case, model),
        edge_case_constant_feature(),
    ]
    ok = all(results)
    print(f"  => EDGE-CASE SUITE: {'ALL PASS' if ok else 'FAILURES PRESENT'}")
    return ok


# ===========================================================================
# SECTION 9 - ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ===========================================================================

# Four friends sitting in a row: 0 - 1 - 2 - 3. The "candy count" is the
# one feature per friend (our buses have two features; the story is the
# same). Shared with plot_message_passing() - one source of truth.
TOY_EDGES = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long)
TOY_FEATURES = torch.tensor([[8.0], [3.0], [6.0], [1.0]])


def eli5_walkthrough() -> None:
    """Narrate one GCN layer on toy data, in plain language, with numbers.

    The mixing here is WEIGHT-FREE (pure A_hat averaging) so you can
    follow every digit by hand; a real GCN multiplies each message by a
    learned weight before mixing - that is the only difference.
    """
    a_hat = normalized_adjacency(TOY_EDGES, 4)
    x_prev = TOY_FEATURES.clone()
    print("Four friends sit in a row:   0 -- 1 -- 2 -- 3")
    print("Each holds some candies (their 'feature'):")
    for i in range(4):
        print(f"  friend {i}: {x_prev[i, 0]:.0f} candies")
    print()
    print("The GCN's mixing table A_hat says how loudly to listen.")
    print("Everyone hears themselves (self loop) and their neighbours,")
    print("but a neighbour with many other neighbours gets a smaller vote.")
    print("Rounded to 2 decimals:")
    for i in range(4):
        row = "  ".join(f"{a_hat[i, j]:.2f}" for j in range(4))
        print(f"  friend {i} listens as: [{row}]")
    for round_no in (1, 2):
        x_next = a_hat @ x_prev
        print()
        print(f"After round {round_no} of neighbour-chatting (one GCN layer):")
        for i in range(4):
            detail = []
            for j in range(4):
                if a_hat[i, j] > 0.01:
                    detail.append(f"{a_hat[i, j]:.2f} x {x_prev[j, 0]:.2f}")
            print(
                f"  friend {i}: {x_next[i, 0]:6.2f} candies-worth of information "
                f"= {' + '.join(detail)}"
            )
        x_prev = x_next
    print()
    print("Notice: after round 1 everyone already smells friend 0's big")
    print("pile; after round 2 even the far ends of the row feel it.")
    print("THAT is message passing - and it is exactly what bus 5 does")
    print("with buses 4 and 7 in the power grid. A real GCN also multiplies")
    print("each message by a learned weight and stacks several rounds;")
    print("the card's model stacks three.")


# ===========================================================================
# SECTION 10 - VISUALISATION (input -> processing -> outcome)
# ===========================================================================

# Hand-picked one-line-diagram coordinates (bus_id -> (x, y)); mirrors the
# classic WSCC 9-bus drawing: generators outside the 4-5-7-8-9-6 loop.
BUS_POSITIONS: Dict[int, Tuple[float, float]] = {
    1: (-2.6, 1.0), 4: (-1.2, 1.0), 5: (0.0, 2.2), 7: (2.4, 2.2), 2: (2.4, 3.6),
    8: (3.8, 1.0), 9: (2.4, -0.2), 6: (0.0, -0.2), 3: (2.4, -1.6),
}


def plot_input_network(
    case: GridCaseModel,
    df: pd.DataFrame,
    x_norm: torch.Tensor,
    sample_idx: int = 0,
    save_to: str = "fig_005_a1_input_network.png",
) -> None:
    """(a) INPUT: the grid coloured by net power + the feature matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    roles = case.roles()
    # -- panel 1: topology coloured by net active power ----------------------
    net_p = np.zeros(case.n_buses)
    row = df.iloc[sample_idx]
    for i, bus in enumerate(sorted(case.buses, key=lambda b: b.bus_id)):
        sfx = "gen" if bus.role in (BusRole.SLACK, BusRole.PV) else "load"
        net_p[i] = row[f"Bus{bus.bus_id}_P{sfx}"] * (1 if sfx == "gen" else -1)
    limit = float(np.max(np.abs(net_p))) or 1.0
    for br in case.branches:
        (x1, y1), (x2, y2) = BUS_POSITIONS[br.from_bus], BUS_POSITIONS[br.to_bus]
        ax1.plot(
            [x1, x2], [y1, y2],
            ls="--" if br.is_transformer else "-",
            color="0.45", lw=2.2 if br.is_transformer else 1.8, zorder=1,
        )
    for i, bus in enumerate(sorted(case.buses, key=lambda b: b.bus_id)):
        x, y = BUS_POSITIONS[bus.bus_id]
        marker = {BusRole.SLACK: "s", BusRole.PV: "^", BusRole.PQ: "o"}[bus.role]
        size = {BusRole.SLACK: 480, BusRole.PV: 420, BusRole.PQ: 360}[bus.role]
        sc = ax1.scatter(
            x, y, c=[net_p[i]], cmap="coolwarm", vmin=-limit, vmax=limit,
            s=size, marker=marker, edgecolors="black", linewidths=1.2, zorder=2,
        )
        ax1.text(x, y + 0.28, f"{bus.bus_id}", ha="center", fontsize=11, fontweight="bold")
        ax1.text(x, y - 0.34, roles[i].value.upper(), ha="center", fontsize=8, color="0.3")
    cbar = fig.colorbar(sc, ax=ax1, shrink=0.9)
    cbar.set_label("Net active power [MW]  (+ generation, - consumption)")
    ax1.set_title(f"Input snapshot - {case.name} (sample {sample_idx})")
    ax1.set_xlim(-3.4, 4.6)
    ax1.set_ylim(-2.4, 4.2)
    ax1.set_aspect("equal")
    ax1.axis("off")
    # -- panel 2: the actual feature matrix the GNN sees --------------------
    im = ax2.imshow(x_norm[sample_idx].numpy(), cmap="viridis", aspect="auto")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["slot 0 (V or P)", "slot 1 (delta, V or Q)"], fontsize=9)
    ax2.set_yticks(range(case.n_buses))
    ax2.set_yticklabels([f"{b.bus_id} · {r.value.upper()}" for b, r in zip(sorted(case.buses, key=lambda b: b.bus_id), roles)], fontsize=8)
    for i in range(case.n_buses):
        for j in range(2):
            ax2.text(j, i, f"{x_norm[sample_idx, i, j]:.2f}", ha="center", va="center",
                     color="white" if x_norm[sample_idx, i, j] < 0 else "black", fontsize=8)
    fig.colorbar(im, ax=ax2, label="z-scored feature value")
    ax2.set_title("Node input features x (z-scored) - meanings per role")
    fig.tight_layout()
    fig.savefig(save_to, dpi=150)
    show_and_close(fig)
    print(f"[figure] saved: {Path(save_to).resolve()}")


def plot_message_passing(save_to: str = "fig_005_b1_message_passing.png") -> None:
    """(b) PROCESSING: two rounds of neighbour mixing on the toy graph."""
    a_hat = normalized_adjacency(TOY_EDGES, 4)
    xs = [TOY_FEATURES.clone(), a_hat @ TOY_FEATURES, a_hat @ a_hat @ TOY_FEATURES]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    titles = ["Start: own number only", "After round 1 (1 GCN layer)", "After round 2 (2 GCN layers)"]
    for ax, x, title in zip(axes, xs, titles):
        # draw the path graph
        for i in range(3):
            ax.plot([i, i + 1], [0, 0], color="0.6", lw=2, zorder=1)
        sc = ax.scatter(
            range(4), np.zeros(4), c=[float(v) for v in x.flatten()],
            cmap="viridis", vmin=0, vmax=8, s=700, zorder=2, edgecolors="black",
        )
        for i in range(4):
            ax.text(i, 0.35, f"{x[i, 0]:.2f}", ha="center", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-0.8, 3.8)
        ax.set_ylim(-0.9, 0.9)
        ax.axis("off")
    cbar = fig.colorbar(sc, ax=axes, shrink=0.8)
    cbar.set_label("toy feature value (candies)")
    fig.suptitle("Message passing on a toy graph - information spreads along edges", y=1.02)
    fig.savefig(save_to, dpi=150, bbox_inches="tight")
    show_and_close(fig)
    print(f"[figure] saved: {Path(save_to).resolve()}")


def plot_training_curves(
    history: GCNTrainer, save_to: str = "fig_005_b2_training_curves.png"
) -> None:
    """(b) PROCESSING: train/test loss vs epoch (the card's plot)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history.train_loss_history, label=f"train (final {history.train_loss_history[-1]:.4f})", color="steelblue")
    ax.plot(history.test_loss_history, label=f"test (final {history.test_loss_history[-1]:.4f})", color="darkorange")
    ax.set_xlabel("# Epoch")
    ax.set_ylabel("Loss (normalised MSE)")
    ax.set_title("GCN on the power-flow dataset")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(save_to, dpi=150)
    show_and_close(fig)
    print(f"[figure] saved: {Path(save_to).resolve()}")


def plot_predictions(
    y_true_phys: torch.Tensor,
    y_pred_phys: torch.Tensor,
    target_masks: Dict[str, np.ndarray],
    save_to: str = "fig_005_c1_predictions.png",
) -> None:
    """(c) OUTCOME: true-vs-predicted scatter per physical quantity."""
    units = {"P": "MW", "Q": "MVAr", "V": "p.u.", "delta": "deg"}
    titles = {"P": "Active power P", "Q": "Reactive power Q",
              "V": "Voltage magnitude V", "delta": "Voltage angle delta"}
    t_np, p_np = y_true_phys.numpy(), y_pred_phys.numpy()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9))
    for ax, quantity in zip(axes.ravel(), ["P", "Q", "V", "delta"]):
        mask = target_masks[quantity]
        t, p = t_np[:, mask], p_np[:, mask]
        ax.scatter(t.ravel(), p.ravel(), s=9, alpha=0.45, color="steelblue")
        lo = float(min(t.min(), p.min()))
        hi = float(max(t.max(), p.max()))
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="grey", lw=1)
        rmse = float(np.sqrt(np.mean((t - p) ** 2)))
        r2 = r2_score(t.ravel(), p.ravel())
        ax.set_xlabel(f"true [{units[quantity]}]")
        ax.set_ylabel(f"predicted [{units[quantity]}]")
        ax.set_title(f"{titles[quantity]}  -  RMSE {rmse:.3f} {units[quantity]}, R^2 {r2:.3f}")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Test-set predictions vs truth (all buses, all samples)", y=1.0)
    fig.tight_layout()
    fig.savefig(save_to, dpi=150)
    show_and_close(fig)
    print(f"[figure] saved: {Path(save_to).resolve()}")


# ===========================================================================
# SECTION 11 - PIPELINE (happy path) AND DRIVER
# ===========================================================================


class PipelineConfig(BaseModel):
    """Every knob of the end-to-end run, validated (pydantic boundary)."""

    model_config = ConfigDict(extra="forbid")

    # 300 samples (not the card's 100): with per-channel normalisation the
    # card's 100-sample budget OVERFITS badly (measured: train MSE 0.21 vs
    # test 1.56 - the card's single-scalar normalisation hid this by
    # ignoring voltage). 300 keeps the run tiny (~seconds) and the test
    # curve healthy; Exercise 1 reproduces the 100-sample pathology.
    n_samples: int = 300
    seed: int = RANDOM_SEED
    train_fraction: float = 0.5
    load_scale_range: Tuple[float, float] = (0.7, 1.3)
    training: TrainingConfig = TrainingConfig()
    hidden_dims: Tuple[int, int] = (32, 16)

    @field_validator("n_samples", "seed")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"must be >= 1, got {v}")
        return v

    @field_validator("train_fraction")
    @classmethod
    def _fraction(cls, v: float) -> float:
        if not 0.0 < v < 1.0:
            raise ValueError(f"train_fraction must be in (0, 1), got {v}")
        return v


@dataclass
class PipelineResults:
    """What a full run produced (for inspection / the exercises file)."""

    case: GridCaseModel
    df: pd.DataFrame
    stats: GenerationStats
    dataset: GraphDataset
    trainer: GCNTrainer
    train_report: EvaluationReport
    test_report: EvaluationReport
    x_normalizer: FeatureNormalizer
    y_normalizer: FeatureNormalizer
    wall_time_s: float


class PowerFlowGNNPipeline:
    """The happy path: case -> dataset -> tensors -> training -> evaluation.

    ELI5: the conveyor belt of the whole lesson. Each step prints what
    it is doing, so a beginner can follow along top to bottom.
    """

    def __init__(self, config: PipelineConfig = PipelineConfig()):
        self.config = config

    def run(self) -> PipelineResults:
        t0 = time.perf_counter()
        cfg = self.config
        set_global_seeds(cfg.seed)

        section("STEP 0 · environment")
        print(f"torch {torch.__version__} | pydantic available | "
              f"torch-geometric {'available (cross-check enabled)' if TORCH_GEOMETRIC_AVAILABLE else 'NOT installed (from-scratch GCN used)'}")
        print(f"global seed: {cfg.seed}")

        section("STEP 1 · self-checks")
        if not run_self_checks():
            raise RuntimeError("self-checks failed - do not trust this run")

        section("STEP 2 · synthetic power-flow dataset (the physics teacher)")
        case = make_wscc9_case()
        generator = SyntheticDatasetGenerator(
            case, n_samples=cfg.n_samples, seed=cfg.seed,
            load_scale_range=cfg.load_scale_range,
        )
        df, stats = generator.generate()
        print(f"case: {case.name}")
        print(f"solver: {stats.n_samples}/{stats.n_samples} converged, "
              f"iterations min/mean/max = {stats.iterations_min}/"
              f"{stats.iterations_mean:.1f}/{stats.iterations_max}, retries = {stats.n_retries}")
        print(f"dataframe shape: {df.shape} (schema of the card's gnn_dataset.xlsx)")
        with pd.option_context("display.width", 160, "display.max_columns", 10):
            print(df.head(3).iloc[:, :9])

        section("STEP 3 · graph tensors (features in, targets out)")
        dataset = GraphDataset.from_dataframe(df, case)
        print(f"x {tuple(dataset.x.shape)} | y {tuple(dataset.y.shape)} | "
              f"edge_index {tuple(dataset.edge_index.shape)} "
              f"({dataset.edge_index.shape[1] // 2} undirected branches)")
        print("per-bus slots (from ROLE_TABLE): "
              + "; ".join(f"{r.value.upper()}: x={ROLE_TABLE[r][0]} y={ROLE_TABLE[r][1]}" for r in BusRole))
        train_ds, test_ds = dataset.split(cfg.train_fraction)
        print(f"split: {train_ds.n_samples} train / {test_ds.n_samples} test "
              f"(deterministic head/tail, faithful to the card)")
        # Normalisers are fit on TRAIN ONLY (see Assumptions - the card
        # leaked test statistics into training). PER-CHANNEL z-scoring
        # gives every physical quantity equal weight in the loss; with
        # the card's single scalar, voltage errors were ~0.01% of the
        # loss and the model simply ignored them.
        x_normalizer = FeatureNormalizer().fit(train_ds.x.numpy())
        y_normalizer = FeatureNormalizer().fit(train_ds.y.numpy())
        print(
            "normalizer: per-(bus, slot) z-score, statistics from the TRAIN "
            "split only (no leakage); constant channels -> exact 0"
        )
        x_train, y_train = x_normalizer.transform(train_ds.x), y_normalizer.transform(train_ds.y)
        x_test, y_test = x_normalizer.transform(test_ds.x), y_normalizer.transform(test_ds.y)
        print("target quantity ranges (physical units, full dataset):")
        print(dataset.quantity_stats().to_string(index=False))

        section("STEP 4 · training (Adam, full-batch - the card's protocol)")
        torch.manual_seed(cfg.training.seed)
        model = GCNRegressor(
            dataset.edge_index, dataset.n_nodes,
            in_dim=2, hidden_dims=cfg.hidden_dims, out_dim=2,
        )
        trainer = GCNTrainer(model, cfg.training).fit(x_train, y_train, x_test, y_test)

        section("STEP 5 · evaluation (normalised loss + physical units)")
        masks = dataset.target_masks()
        train_report = trainer.evaluate(x_train, y_train, y_normalizer, masks)
        test_report = trainer.evaluate(x_test, y_test, y_normalizer, masks)
        print(f"TRAIN normalised MSE: {train_report.normalized_mse:.4f}")
        print(f"TEST  normalised MSE: {test_report.normalized_mse:.4f}")
        print("\nTEST errors per physical quantity:")
        print(test_report.to_frame().to_string(index=False))
        print("\nOne TRAIN sample (first) - true vs predicted per bus:")
        pred_train = trainer.predict(x_train[:1])
        print(make_sample_comparison(
            train_ds.y[:1],                       # already physical units
            y_normalizer.inverse_transform(pred_train),
            case, 0).to_string(index=False))
        print("\nOne TEST sample (last) - true vs predicted per bus:")
        pred_test = trainer.predict(x_test[-1:])
        print(make_sample_comparison(
            test_ds.y[-1:],                       # already physical units
            y_normalizer.inverse_transform(pred_test),
            case, 0).to_string(index=False))

        section("STEP 6 · edge cases and failure scenarios")
        demonstrate_edge_cases(df, case, model)

        section("STEP 7 · ELI5 walkthrough (message passing by hand)")
        eli5_walkthrough()

        section("STEP 8 · figures (input -> processing -> outcome)")
        plot_input_network(case, df, x_normalizer.transform(dataset.x), sample_idx=0)
        plot_message_passing()
        plot_training_curves(trainer)
        y_pred_test_phys = y_normalizer.inverse_transform(trainer.predict(x_test))
        plot_predictions(test_ds.y, y_pred_test_phys, masks)

        wall = time.perf_counter() - t0
        section("DONE")
        print(f"wall time: {wall:.1f} s")
        print("figures: fig_005_a1_input_network.png, fig_005_b1_message_passing.png,")
        print("         fig_005_b2_training_curves.png, fig_005_c1_predictions.png")
        return PipelineResults(
            case=case, df=df, stats=stats, dataset=dataset, trainer=trainer,
            train_report=train_report, test_report=test_report,
            x_normalizer=x_normalizer, y_normalizer=y_normalizer, wall_time_s=wall,
        )


def main() -> None:
    """Run the whole learning module end to end."""
    pd.set_option("display.width", 200)
    results = PowerFlowGNNPipeline(PipelineConfig()).run()
    print(
        f"\nsummary: test normalised MSE = {results.test_report.normalized_mse:.4f}, "
        f"V RMSE = {results.test_report.per_quantity[2].rmse:.4f} p.u., "
        f"delta RMSE = {results.test_report.per_quantity[3].rmse:.3f} deg"
    )


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Instructions to execute (assuming a linux/mac flavour; windows not
# recommended):
#   python3 -m venv .
#   source bin/activate
#   pip3 install numpy pandas matplotlib torch pydantic
#   # optional (enables the reference cross-check):
#   pip3 install torch-geometric
#   python3 005_gnn_power_flow_learning_module.py
#
# Verification performed on this file (see Section 9 of the docstring):
#   * hand-computed adjacency, physics base case + KCL residual,
#   * dataset & training determinism, PyG cross-check,
#   * five edge-case scenarios, four figures - all PASS.
# ---------------------------------------------------------------------------
