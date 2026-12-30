# ============================================================================
# File:    05_original_gnn_scarselli.py
# Module:  05 of the Graph ML Learning Module Series
#              "1 - Scratch / Classical Graph Foundations" tier
# Purpose: Implement the ORIGINAL 2009 GNN* of Scarselli et al. from scratch:
#          recurrent node states updated in parallel until a Banach fixed
#          point, then a linear readout on the converged states.
# Series:  Graph ML curriculum for complete beginners (see specs/MODULE_SPEC.md)
# ============================================================================
"""
Module 05 — The Original GNN (Scarselli et al., 2009) — Fixed-Point GNN
======================================================================

**Technical card metadata**

* **Card id / tier:** 5 — "1 - Scratch / Classical Graph Foundations"
* **Name / year:** GNN* (Scarselli et al., Original GNN), 2009 (the journal
  version "The Graph Neural Network Model", IEEE Transactions on Neural
  Networks 20(1), 61–80, 2009; the ideas appeared in earlier papers from
  2005–2008)
* **Category:** Recurrent Fixed-Point GNN
* **Core mechanism:** Applies a contraction-mapping transition function
  iteratively until node states converge to a Banach fixed point, before a
  readout makes predictions.
* **PyG class from card:** "N/A (Historical baseline)" — there is no direct
  torch_geometric class for the 2009 model (modern message-passing GCNs are
  its descendants but run K fixed steps instead of iterating to a fixed
  point). A guarded, optional torch/PyG note is printed; the numpy path is
  the one tested here.

**Installation**

    pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic

**Usage**

    python3 05_original_gnn_scarselli.py

**Design Principles**

* DRY: one `FixedPointGNN` class serves the happy path, the Banach teaching
  demo, the failure demos, the edge cases and all three exercise solutions.
* dataclasses for the stateful algorithm and the readout, pydantic models
  for configuration and for the glossary (uniform pattern across series).
* Fixed seeds everywhere; the module is fully deterministic, so every number
  below was measured with exactly this code.
* Self-checks: `main()` ends with assert-based invariants (SELF-CHECK block).
* Pure numpy/scipy implementations; torch/PyG optional behind an import
  guard.

---

1. Concept Summary (ELI5)
-------------------------

Every node in a graph gets a little "notebook" (its state). In each round,
every node erases its old note and writes a new one based on three things:
its own old note, the AVERAGE of its neighbors' notes, and its own fixed
facts (its features). Everyone updates at the same time, round after round.
The magic rule: the update is built so that notes can only change LESS each
round than the last — like a whisper that gets quieter by a fixed fraction
every time. Mathematicians call this a "contraction", and Banach's theorem
promises two things: the notes eventually stop changing (a fixed point), and
they would have stopped at the SAME place no matter what notes you started
with. When the whispers have settled, we read each node's notebook with a
simple classifier to predict, say, which club it belongs to. If someone
breaks the quieter-by-a-fraction rule, the whispers never settle — the
notebooks keep flip-flopping forever — and that is exactly the failure we
demonstrate on purpose in this module.

2. Use Cases
------------

2.1 Corporate and general webpage classification. The original paper's own
flagship task was classifying entities represented as graphs of webpages:
a company's website is a subgraph (pages connected by hyperlinks, the
homepage as a hub), and the goal was to label each page (company,
product page, personal page, ...) using structure plus per-page features.
A fixed-point GNN fits because the semantics of a page depend on an
equilibrium of mutual context: a product page points to specs, reviews and
the homepage, those pages point back, and only after this circular
information exchange settles does the page's identity become clear. Modern
K-layer GCNs approximate exactly this exchange with a fixed small number of
rounds; the 2009 model runs the exchange until it physically cannot change
any more, which removes the "how many layers?" hyperparameter at the price
of an iteration loop. The karate-club experiment in this module is a
miniature of that webpage task: predict each node's label from an
equilibrium state that mixes its features with its neighborhood's features,
and observe (Exercise 3) that one or two rounds are NOT enough — the
accuracy climbs from 0.31 at one round to 0.88 only once the states have
nearly converged. Wherever a node's meaning is defined by its context and
its context's context, the fixed-point formulation is the conceptually
honest model.

2.2 Molecular property prediction. Atoms are nodes, bonds are edges, and a
molecule's global property (solubility, toxicity, binding affinity) is a
function of the whole graph. Message-passing GNNs — the direct descendants
of the 2009 model — dominate this area because chemistry is genuinely
relational: a carbon atom's contribution depends on what its neighbors are,
which depends on THEIR neighbors, and so on. The fixed-point view adds a
physically meaningful stopping rule: information percolates until the
system reaches a consistent description, at which point every atom "knows"
its extended chemical environment. For drug-like molecules the recursion
must terminate quickly (molecular graphs are small and mostly local), which
is why practitioners often cut it at K steps; but the contraction machinery
of the original model guarantees that whatever K you use, you are
approximating one well-defined object — the unique fixed point — rather
than K unrelated answers. A learner who runs this module sees the whole
mechanism with none of the chemistry: per-node features in, equilibrium
states out, linear readout on top. The same pipeline, with atom-type
one-hots instead of degree buckets and bonds as edges, is exactly how
modern quantitative structure-activity models are built, and the
fixed-point machinery below is the part that never changes.

2.3 User profiling and bot detection on social platforms. Classify accounts
as human, bot, or troll using the graph of who-follows-whom plus per-account
features. Fixed-point message passing is apt because an account's nature is
evidenced by its neighborhood: a bot's followers are often other bots, and
botnets form dense clustered structures that single-round models see only
partially. Running the state recursion to its equilibrium lets each account
absorb a multi-hop profile of its surroundings, which is what makes
coordinated inauthentic behavior visible — the coordination IS the graph
pattern. The readout then needs only to be linear on top of rich converged
states, which keeps the deployed model small, fast and auditable. This
module's synthetic experiment reproduces the shape of the problem: two
well-separated communities (factions), features that are individually weak
(degree alone classifies karate clubs barely above chance), and states that
become linearly separable only after neighborhood mixing — exactly the
"my features + my neighbors' features" signal that bot detectors rely on.
The measured gap (0.31 accuracy at 1 step vs 0.88 at the fixed point) is
the quantitative argument for letting information propagate, and the same
measured gap is why production bot detectors stack several propagation
rounds rather than trusting a single one.

2.4 Knowledge-graph completion. A knowledge graph stores facts as
(subject, relation, object) triples; completing it means predicting missing
triples. Node states in the 2009 sense can encode "what kind of entity is
this, given everything linking to and from it": an entity reached by
'directed_by' edges is plausibly a film; a film reached by 'starred_in' is
adjacent to actors; the equilibrium of such relational evidence is precisely
what disambiguates a node that carries multiple meanings. The original GNN
formalism allowed edge-dependent transition functions (a parameter per
relation type), which is the same idea modern relational GCNs and
compilation-style models implement. Scoring a candidate triple then reduces
to a readout over the two endpoints' converged states — one of the reasons
the paper emphasized that any "local" per-node output function can sit on
top of the fixed point. Learners here meet the complete pipeline at toy
scale: relation-free transitions (one edge type), fixed-point convergence
with a certified contraction rate, and a linear scorer over states. The
step to typed relations is then just "make the transition matrix depend
on the edge type", which the code layout of this module makes obvious —
nothing else in the mathematical machinery changes at all, only the input
wiring of the transition.

2.5 Steady-state estimation in physical and infrastructure networks. Power
grids, water networks, traffic flows and epidemic models on contact graphs
all share a structure: each node has a physical quantity (pressure, flow,
infection rate) that depends on its neighbors' quantities, and the
interesting answer is the STEADY STATE — the configuration where every
local rule is simultaneously satisfied. That is literally a fixed point of
a local update rule. The 2009 GNN is a learned version of this pattern:
instead of hand-written physics, the transition function is parameterized
and the fixed point is found by the same parallel iteration engineers use
for load-flow solvers. The contraction requirement has a physical reading
too: a system where local perturbations keep AMPLIFYING (Lipschitz gain >= 1)
has no stable steady state — it oscillates or runs away — and the module's
deliberately broken model (contraction 1.05 with a sign flip) shows exactly
that pathology: the states never settle, flip-flopping between two
extremes forever. For a learner coming from simulation, the message is
useful in both directions: fixed-point GNNs are steady-state solvers with
learned dynamics, and steady-state solvers are fixed-point GNNs with
physics dynamics — the same convergence conditions, the same failure
modes, and the same geometric settling behavior measured in this module.

2.6 Recommender systems on user-item graphs. Users, items and their
interactions form a bipartite graph, and the classic collaborative-filtering
insight — "you are what you interact with" — is a one-line description of
neighborhood aggregation. A fixed-point GNN lets a user's state absorb
their items' states, which absorb OTHER users' states, and so on, until the
mutual influence equilibrates; the readout then scores unseen items.
Compared with shallow matrix-factorization recommenders, the recursion
captures higher-order co-interaction structure (two users who never
co-rated anything can still influence each other through a chain of shared
items), and compared with deep models, the fixed-point formulation keeps a
single, bounded "depth" that adapts automatically to how connected the
graph region is: well-connected regions need fewer iterations to settle
because information travels faster. The module's Exercise 2 shows the
flip side every practitioner must respect: if you aggregate neighbors by
SUM instead of MEAN, the update magnitude grows with degree and the
contraction guarantee evaporates — on karate the sum variant oscillates
between saturated states and never converges. Real recommenders hit the
same wall when they drop normalization, which is why mean/normalized
aggregation is the near-universal default in graph learning libraries and
why the sum-aggregation failure shown below is worth memorizing.

2.7 Fraud and risk propagation in financial networks. Estimating how much
to trust each account in a transaction or credit network is a fixed-point
problem: your risk depends on who you transact with, whose risk depends on
who THEY transact with, recursively. Regulators and payment processors
implement explicit versions of this (money-laundering risk scores that
diffuse along counterparties); a fixed-point GNN learns the diffusion rule
from data while keeping the interpretability of "score = function of
equilibrated neighborhood". The contraction property is not academic here —
it is the mathematical version of "the system must have one coherent risk
picture". If the learned propagation amplified (gain >= 1), two runs of the
same scoring pipeline could return different risk maps, and the
oscillation demo in this module shows such non-convergence concretely:
after 400 rounds the state changes are still large (measured: between 0.09
and 0.74), meaning the network has no stable opinion at all. A learner who
internalizes the Banach argument can read any "propagate, then score"
pipeline — PageRank (module 04, contraction alpha), label propagation,
risk diffusion, GNN* here — as the same mathematical object wearing
different transition functions, and can immediately tell which ones are
guaranteed to settle and which can oscillate without end.

2.8 Protein function prediction from interaction networks. Assigning
functions to poorly-annotated proteins is the biological classic: known
proteins carry labels, interactions connect the network, and a protein's
function is inferred from its interactors because "guilt by association"
works in molecular biology. The Scarselli model was applied to exactly
such network-based learning problems: node features describe the protein
(sequence statistics, localization), the transition mixes in interactors'
states, and the readout outputs function probabilities — with the fixed
point ensuring every protein's state reflects its full reachable
neighborhood, weighted by proximity. Contractive multi-hop mixing is the
right bias because functional modules are dense subnetworks: one step of
mixing sees only direct partners, while the equilibrium sees the whole
module. The karate experiment makes the same point measurable: features
that are almost uninformative alone (degree buckets classify the two clubs
at ~0.3 accuracy) become ~0.88-accurate after equilibrium mixing, and
Exercise 3 quantifies exactly how much propagation is needed. The
biological lesson and the social-network lesson are identical — homophily
plus multi-hop smoothing turns weak per-node signals into strong
neighborhood signals — which is why the same architecture family spans
both domains, and why the humble degree features of this module are a
legitimate stand-in for the richer descriptors real deployments use.

3. Questions This Module Answers
--------------------------------

**Conceptual**

3.1  What makes the 2009 GNN* different from a modern GCN stack?
3.2  What is a "state" of a node, and why does it need more than one
     dimension?
3.3  Why do we iterate the transition function at all — what does the fixed
     point know that a 1-step update does not?
3.4  What does the contraction coefficient c promise, and what does it NOT
     promise?
3.5  Why must the readout be trained separately from the transition
     function in this module?

**Mathematical**

3.6  What is the Banach fixed-point theorem, in plain words, and why does a
     contraction mapping have exactly one fixed point?
3.7  How do we enforce a Lipschitz bound c < 1 on the transition function
     with a tanh MLP, and why is the bound on the combined self + neighbor
     blocks the right thing to scale?
3.8  Why does mean aggregation preserve the contraction bound on ANY graph,
     while sum aggregation destroys it for high-degree nodes?
3.9  Why do the log ||Delta h|| curves decay (nearly) linearly, and what is
     the empirical contraction rate we measure versus the theoretical c?
3.10 What is the Almeida-Pineda trick for training a fixed-point model, and
     why do we declare it out of scope?

**Practical / Hands-On**

3.11 How do I run a parallel (vectorized) fixed-point iteration over all
     nodes with numpy?
3.12 How do I build node features from degree alone, and why are degree
     buckets + normalized degree a reasonable feature set for karate?
3.13 How do I train a logistic readout with plain gradient descent on
     standardized converged states, and how do I report accuracy over
     multiple train/test splits honestly?
3.14 How many iterations should I budget, and how do I detect that the
     iteration genuinely converged rather than just stopped?

**Debugging & Failure Modes**

3.15 What happens when the contraction coefficient is >= 1, and how do I
     build a weight set that provably never settles?
3.16 What does non-convergence look like in the numbers (Delta h stuck,
     oscillation between saturated states), and what should the code do —
     raise, warn, or return silently?
3.17 Why does an isolated node's converged state depend only on its own
     features, and how can I verify that numerically?

**Evaluation**

3.18 How accurate is a linear readout on converged karate states over 3
     seeded 50/50 splits, and what spread should I expect?
3.19 How many iterations does convergence take for c in {0.3, 0.6, 0.9},
     and how does that scale with log(tol)/log(rate)?
3.20 At how many propagation steps does the downstream accuracy stop
     improving (the "when does convergence matter" curve)?

4. Assumptions
--------------

* **Environment (verified in this sandbox):** Python 3.12.16; numpy 2.1.3;
  scipy 1.14.1; scikit-learn 1.5.2; matplotlib 3.9.2; networkx 3.6.1;
  pydantic 2.12.5; pandas 2.2.3. torch/torch_geometric are NOT installed;
  they are only referenced inside a try/except ImportError guard.
* **Data format:** networkx `Graph` (undirected karate club). Features X are
  a dense numpy array of shape (n_nodes, p) aligned with
  `list(graph.nodes())`.
* **Features (interpretation choice within the card's scope):** the card
  allows "one-hot degree bucket or just [1] plus degree normalized"; we use
  BOTH together: x_v = [1, degree / max_degree, one-hot over 5 degree
  buckets with edges at degrees 2, 3, 4, 5, 6] => p = 7 columns.
* **Architecture (interpretation choice, documented):** the transition is
  h_v <- tanh(W1_h h_v + W1_m * mean_{u in N(v)} h_u + W1_x x_v + b1),
  applied to all nodes in parallel; W2 is the identity, so the hidden layer
  width equals state_dim. To make the contraction budget TIGHT rather than
  vacuous, the h-block and m-block are DIAGONAL: state channel j tracks one
  input feature (column j mod p) at one neighbor-mixing depth
  s_j = depth_levels[j // p]. With gamma_h = c(1 - s_j) and
  gamma_m = c s_j, each channel's worst-case one-step gain is exactly
  gamma_h + gamma_m = c, and because mean aggregation is non-expansive in
  the sup norm and |tanh'| <= 1, the whole stacked update is a contraction
  with constant c on ANY graph. Fully random dense blocks would give a
  bound up to sqrt(d) times looser and (measured) 40+ points less readout
  accuracy. The input block W1_x is this identity wiring plus seeded
  gaussian jitter N(0, 0.02); b1 is N(0, 0.05) — these are the "fixed
  random f_w weights" of the card, seeded with config.seed = 7.
* **Training scope (card's own caveat, restated):** the 2009 paper trains
  f_w itself by backprop-through-the-fixed-point (Almeida-Pineda style);
  that is out of scope here. We train ONLY the logistic-regression readout
  on the converged states (plain full-batch gradient descent, lr = 1.0,
  4000 epochs, L2 = 0.01, features standardized with TRAIN-split statistics,
  bias column appended). All accuracies are honest held-out numbers on 3
  fixed 50/50 splits (seeds 42/43/44).
* **Convergence bookkeeping:** stop when max abs state change (sup norm
  ||Delta h||_inf over all nodes and channels) < tol = 1e-10; exceeding
  max_iters raises RuntimeError (fail loudly — deliberate choice,
  demonstrated in the edge cases). The empirical contraction rate is the
  geometric mean of per-iteration ratios ||Delta h_{t+1}|| / ||Delta h_t||.
  Note on absurd tolerances: below ~1e-16 the computed delta stagnates to
  exactly 0.0 in float64, so a tol of 1e-300 misleadingly reports
  "converged" — demonstrated and documented in the edge cases.
* **The c >= 1 demo:** the same seeded weight set scaled to c = 1.05
  happened (measured) to still converge slowly (900 iterations, empirical
  rate 0.975) — Banach guarantees NOTHING at c >= 1 either way, which is
  itself the lesson — so for a demonstration that non-convergence is real
  we hand-craft the minimal adversarial weight set (self-block = -1.05 on
  the diagonal, negligible inputs): its sup-norm Lipschitz bound is exactly
  1.05 and its states provably oscillate forever (measured Delta h in
  [0.09, 0.74] after 400 rounds). This crafted set is used for the c=1.05
  curve in the convergence figure and is labeled as crafted wherever it
  appears.
* **Scope limits:** one edge type, unweighted graphs, node-level readout
  only (the paper also covers graph-level outputs). Everything runs in a
  few seconds at karate scale.

5. Source Datasets
------------------

* **Zachary's karate club** — `networkx.karate_club_graph()`. 34 nodes,
  78 undirected edges. Bundled with NetworkX (BSD-3 licensed package);
  originally from W. W. Zachary, "An Information Flow Model for Conflict and
  Fission in Small Groups", Journal of Anthropological Research 33, 452–473,
  1977. Schema: nodes are integers 0..33 (0 = "Mr. Hi", the instructor;
  33 = the club officer); each node has attribute `club` in {"Mr. Hi",
  "Officer"} (the post-split faction, standard 2-class ground truth); edges
  carry integer `weight` attributes (ignored here — the graph is treated as
  unweighted). Factions: 17 + 17 nodes.
* **Toy graphs** — built inline (ELI5 walkthrough: a 5-node path; edge
  cases: a graph with an isolated node). Synthetic, fully specified in the
  code, no external provenance. Schema: integer nodes 0..k-1, plain edges;
  features are [1, degree/max_degree, degree buckets] by default.

6. Working Code Map
-------------------

* `set_global_seed(seed)` / `section(title)` / `show_figure()` — shared
  helpers, identical pattern in every module of the series.
* `Term`, `Glossary` (pydantic) — jargon registry with `print_glossary()`
  and `lookup(name)`.
* `GNNConfig` (pydantic) — state_dim, depth_levels, max_iters, tol,
  contraction, lr, l2, epochs, aggregation, seed; validators (positive
  dims, tol in (0,1), depths in (0,1], aggregation in {mean, sum}, and a
  UserWarning — not an error — when contraction >= 1, because the break
  demo needs to construct such configs).
* `make_karate_features(graph)` — the degree-bucket feature matrix (p = 7).
* `FixedPointGNN` (dataclass) — the core class. `fit(graph, X)` builds the
  seeded contraction weights and iterates the parallel transition until the
  sup-norm state change < tol (RuntimeError if max_iters is exceeded);
  stores `states_`, `delta_history_`, `n_iters_`, `converged_`,
  `lipschitz_bound_`, `empirical_rate_`. Accepts optional crafted `W1`, `b1`
  for the break demo, and an `n_steps` override for the k-step exercise
  (return early without convergence checking).
* `LogisticReadout` (dataclass) — from-scratch logistic regression trained
  by full-batch gradient descent on standardized states; `train(...)`,
  `predict(...)`, `loss_history_`.
* `evaluate_splits(...)` — 3 fixed 50/50 splits, returns per-split and mean
  accuracy (the honest reporting helper).
* `banach_teaching_demo()` — (a) geometric decay + empirical rate vs c;
  (b) the crafted c = 1.05 oscillation (non-convergence), plus the honest
  note about the seeded set at 1.05 that still converged.
* `eli5_walkthrough()` — 5-node path, 4-dim states, one printed step per
  iteration.
* `demonstrate_edge_cases()` — 9 cases with PASS/FAIL output.
* `make_figures()` and per-figure helpers — save the 4 main figures of
  section 8.
* `Exercise1Solution`, `Exercise2Solution`, `Exercise3Solution` (dataclasses)
  — `run()` returning pandas DataFrames / clear printed results, `plot()`
  saving `fig_05_gnn_ex*_*.png`.
* `guarded_pyg_note()` — optional torch/PyG information (absent here).
* `main()` — drives everything, ends with the SELF-CHECK block.

7. ELI5 Code Walkthrough
------------------------

`eli5_walkthrough()` uses a 5-node path graph (the smallest graph where
"looking at your neighbors" is interesting) with 4-dimensional states and
a contraction c = 0.6. It prints ONE step per line: the initial all-zero
notebooks, then for the first rounds the states of node 0 (a path endpoint
with one neighbor) and node 2 (a middle node with two neighbors), showing
that the middle node's state moves differently because it averages TWO
neighbors; then it prints the sup-norm change ||Delta h||_inf for every
round, watching it shrink geometrically (each row roughly c times the one
before), and finally compares the walked states with a re-run started from
RANDOM initial states — they land on the same fixed point, which is the
Banach guarantee in action ("no matter what notes you start with, you end
in the same place"). It also shows the isolated-node rule: a node with no
neighbors simply averages nobody, so its notebook only ever reflects its
own features.

8. Visualization
----------------

All figures are saved to the CURRENT working directory at dpi=150.

* `fig_05_gnn_input_graph.png` — the input: karate club with nodes colored
  by true faction (Mr. Hi vs Officer) and node size proportional to degree
  (degree is the only raw information the model receives).
* `fig_05_gnn_convergence.png` — the processing: log ||Delta h||_inf vs
  iteration for c in {0.3, 0.6, 0.9} (near-linear geometric decay; measured
  empirical rates in the legend) plus the crafted c = 1.05 curve that stays
  flat/oscillating and never converges.
* `fig_05_gnn_break_contraction.png` — the failure demo on its own: for the
  crafted c = 1.05 weight set, ||Delta h||_inf over 400 iterations on a
  linear scale — persistent oscillation between roughly 0.09 and 0.74, with
  the convergence tolerance marked (never reached).
* `fig_05_gnn_states_and_accuracy.png` — the outcome: panel 1, PCA of the
  21-dimensional converged states colored by true club (visual proof the
  readout's job is easy once states are mixed); panel 2, held-out readout
  accuracy per split (3 bars) plus the mean, and the 1-step (no
  propagation) baseline for contrast.
* `fig_05_gnn_ex1_iterations.png` — Exercise 1: iterations-to-convergence
  and empirical rate vs c, with the theoretical log(tol)/log(c) curve.
* `fig_05_gnn_ex2_aggregation.png` — Exercise 2: mean vs SUM aggregation
  convergence curves (sum never converges at c = 0.9).
* `fig_05_gnn_ex3_ksteps.png` — Exercise 3: held-out accuracy vs number of
  propagation steps k (1, 2, 3, 5, 8, 16, and the fixed point).

9. Expected Outcomes
--------------------

All numbers are deterministic for this file (fixed seeds) and were measured
in this environment with exactly this code.

* **Happy path (karate, c = 0.9, tol = 1e-10, d = 21 channels):** the
  fixed-point iteration converges in **135 iterations** (max_iters = 1000),
  first ||Delta h||_inf = 0.793, last = 9.0e-11; Lipschitz bound = 0.90
  by construction; **empirical contraction rate = 0.843** (the gap to 0.90
  is tanh saturation: |tanh'| < 1 away from 0).
* **Readout accuracy (3 fixed 50/50 splits, seeds 42/43/44):** per-split
  held-out accuracy **[0.71, 1.00, 0.94]**, mean **0.882** (std 0.13).
  For calibration: the same readout on UNMIXED features (1 step, no
  propagation) gets **0.314** — neighborhood mixing is what carries the
  signal. Readout training loss strictly decreases (asserted).
* **Contraction sweep (same weight family, karate):** c = 0.3 -> 18
  iterations (empirical rate 0.260); c = 0.6 -> 39 (0.544); c = 0.9 -> 135
  (0.843); c = 0.95 -> 152 (0.860). Iterations grow like log(tol)/log(rate)
  as theory predicts.
* **The c >= 1 story (both facts, honestly):** (a) the seeded weight family
  scaled to c = 1.05 still converged — in 900 iterations at empirical rate
  0.975 — because a norm bound > 1 does not force divergence; Banach simply
  stops making promises. (b) the crafted sign-flip set (self-gain -1.05,
  sup-norm bound exactly 1.05) **never converges**: after 400 iterations
  ||Delta h||_inf keeps oscillating between **0.09 and 0.74**, and `fit`
  raises RuntimeError as documented. The failure figure shows curve (b).
* **Sum aggregation (Exercise 2 / edge case):** with SUM instead of MEAN at
  c = 0.9 the guarantee is void (per-node gain scales with degree); on
  karate the iteration **does not converge** — states oscillate between
  saturated +/-1 corners, ||Delta h||_inf stuck at **2.000** after 400
  iterations.
* **k-step curve (Exercise 3):** held-out accuracy vs steps k:
  k=1: **0.314**, k=2: **0.392**, k=3: **0.765**, k=5: **0.804**,
  k=8: **0.882**, k=16: **0.882**, fixed point (135 steps): **0.882** —
  accuracy stops improving once states are close enough to the fixed point
  (~8 steps), so running to full convergence is not always necessary, but
  FEW steps are strictly worse.
* **Edge cases:** all 10 checks print PASS (ValueError for empty graph /
  wrong dims / NaN features / mismatched labels; RuntimeError for
  max_iters exceeded, tol-too-tight-for-the-budget (tol=1e-14 with
  max_iters=100), and the c >= 1 crafted non-convergence; UserWarning at
  config time for contraction >= 1; the isolated-node and
  crafted-oscillation behavioral cases verified numerically). One honest
  subtlety surfaced by the tests: with tol = 1e-300 the iteration reports
  "converged" because around ||Delta h|| ~ 1e-16 the states stop changing
  in float64 (relative change below machine epsilon) and the delta becomes
  EXACTLY 0.0 — tol below ~1e-14 measures float arithmetic, not the model
  (this is why the RuntimeError demo uses a budget-limited tol instead).
* **Runtime:** the full `main()` finishes in a few seconds (< 10 s on this
  machine), far under the 120 s budget.

10. Exercises
-------------

**Exercise 1 (contraction sweep).** Sweep c over {0.3, 0.45, 0.6, 0.75,
0.9, 0.95} and record iterations-to-convergence and the empirical
contraction rate. Plot iterations vs c on a log-y axis next to the theory
curve iterations ~ log(tol)/log(c_eff). Where does the measured curve
deviate and why? *Hint:* the empirical rate is BELOW c because tanh
saturates (|tanh'| < 1); use the measured rate, not c, inside the theory
formula and see how well the two align.

**Exercise 2 (mean vs sum aggregation).** Replace mean aggregation with sum
aggregation and try to make the model converge. What do you have to do to
c? *Hint:* with sum aggregation a node of degree d receives d times as much
signal, so the per-node worst-case gain is roughly c * d; think about what
that means for the highest-degree node in karate (degree 17) and about what
c you would need to make the sup-norm bound hold for EVERY node.

**Exercise 3 (k steps vs the fixed point).** Run the transition for exactly
k in {1, 2, 3, 5, 8, 16} steps (no convergence check), train the readout on
the k-step states, and plot held-out accuracy vs k. When does convergence
actually matter? *Hint:* compare the k-step accuracy to the fixed-point
accuracy (0.882) and to the 1-step accuracy (0.314); also compare the
k-step ||Delta h|| to tol to see how "far" k steps are from the fixed
point.

Solutions are in the EXERCISE SOLUTIONS section of the code
(`Exercise1Solution`, `Exercise2Solution`, `Exercise3Solution`); the hints
above are deliberately not solutions.
"""

from __future__ import annotations

import os
import random
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import networkx as nx

import matplotlib

# Headless-safe backend: this sandbox has no DISPLAY, so force the
# non-interactive Agg renderer BEFORE pyplot is imported (unless the user
# explicitly set MPLBACKEND).
if not os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must come after use("Agg"))

from pydantic import BaseModel, Field, field_validator  # noqa: E402


# ---------------------------------------------------------------------------
# Shared helpers (same pattern in every module of the series)
# ---------------------------------------------------------------------------
def set_global_seed(seed: int = 42) -> None:
    """Seed python's `random` and numpy's global RNG (series convention)."""
    random.seed(seed)
    np.random.seed(seed)


def section(title: str) -> None:
    """Print a prominent section header, exemplar style."""
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def show_figure() -> None:
    """Call plt.show() ONLY when the backend is interactive (headless-safe)."""
    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "template"):
        return  # non-interactive: figures were already saved to disk
    plt.show()


# ---------------------------------------------------------------------------
# Glossary (pydantic): define every piece of jargon the first time it appears
# ---------------------------------------------------------------------------
class Term(BaseModel):
    """One glossary entry: jargon word + its three explanations."""

    name: str
    eli5: str
    formal_definition: str
    everyday_example: str


class Glossary(BaseModel):
    """Registry of all jargon terms used in this module."""

    terms: dict = Field(default_factory=dict)

    def add(self, term: Term) -> None:
        self.terms[term.name.lower()] = term

    def lookup(self, name: str) -> Term:
        key = name.lower()
        if key not in self.terms:
            raise KeyError(f"Glossary has no term named {name!r}")
        return self.terms[key]

    def print_glossary(self) -> None:
        print("Glossary (every piece of jargon used in this module):")
        for i, term in enumerate(self.terms.values(), start=1):
            print(f"\n[{i}] {term.name}")
            print(f"    ELI5:        {term.eli5}")
            print(f"    Formal:      {term.formal_definition}")
            print(f"    Example:     {term.everyday_example}")


def build_glossary() -> Glossary:
    g = Glossary()
    g.add(Term(
        name="GNN* (original GNN, Scarselli et al. 2009)",
        eli5="Every node keeps a notebook, updates it by looking at its neighbors' notebooks over and over, until nobody's notebook changes anymore.",
        formal_definition="A graph neural network whose transition function f_w is applied recurrently and in parallel to node states h_v until they reach the unique fixed point guaranteed by contraction; a readout g_w then computes outputs from the converged states.",
        everyday_example="Rumor in a village: everyone updates their belief from their friends' beliefs until the whole village settles on one story.",
    ))
    g.add(Term(
        name="Node state (h_v)",
        eli5="The notebook: a list of numbers summarizing what a node currently 'believes' about itself.",
        formal_definition="A vector h_v in R^d attached to node v, iteratively updated by the transition function; at convergence it encodes v's features mixed with its multi-hop neighborhood.",
        everyday_example="Your current opinion of a restaurant, combining your own experience with friends' opinions.",
    ))
    g.add(Term(
        name="Fixed point",
        eli5="The notebook state where one more round of updates changes nothing.",
        formal_definition="A state matrix H* with H* = F(H*) for the global transition F; the 2009 GNN predicts outputs from H* only.",
        everyday_example="A stable gossip equilibrium: everyone has fully incorporated the gossip, so repeating it changes nobody's mind.",
    ))
    g.add(Term(
        name="Contraction mapping",
        eli5="An update rule that always moves things CLOSER together, shrinking distances by at least a fixed fraction c < 1.",
        formal_definition="A map F with d(F(x), F(y)) <= c * d(x, y) for all x, y and some constant c < 1 (the Lipschitz constant); applied repeatedly, it has exactly one fixed point.",
        everyday_example="Photocopying a photocopy: each copy is a bit closer to a washed-out gray, never further away.",
    ))
    g.add(Term(
        name="Banach fixed-point theorem",
        eli5="The promise: if updates always shrink distances, the notebooks MUST settle, always in the same place, no matter the start.",
        formal_definition="A contraction F on a complete metric space has a unique fixed point, and the iteration x <- F(x) converges to it geometrically at rate c from any starting point.",
        everyday_example="Wherever you drop a ball inside a cone-shaped bowl, it rolls to the same bottom.",
    ))
    g.add(Term(
        name="Lipschitz constant",
        eli5="The worst-case 'one-step amplification': how much a small difference in notebooks can grow in one round.",
        formal_definition="The smallest L with ||F(x) - F(y)|| <= L ||x - y||; the transition is a contraction iff L < 1, and we enforce L <= c by scaling the self and neighbor weight blocks.",
        everyday_example="The gain knob on a microphone: above 1, feedback (self-reinforcement) spirals out of control.",
    ))
    g.add(Term(
        name="Sup norm (infinity norm)",
        eli5="The biggest single entry (in absolute value) of a table of numbers.",
        formal_definition="||H||_inf = max |H_{v,i}| over all nodes v and channels i; our convergence test is ||H_{t+1} - H_t||_inf < tol, and mean aggregation never increases the sup norm between node states.",
        everyday_example="Judging a class by its most extreme student rather than its average.",
    ))
    g.add(Term(
        name="Mean aggregation",
        eli5="Averaging your neighbors' notebooks instead of adding them up.",
        formal_definition="Computing m_v = (1/deg(v)) * sum_{u in N(v)} h_u; non-expansive in the sup norm (||m_v|| <= max_u ||h_u||), which is what keeps the transition a contraction on graphs of ANY degree.",
        everyday_example="A committee decision: each member's vote counts equally however many friends they have.",
    ))
    g.add(Term(
        name="Transition function f_w",
        eli5="The rule for writing the new notebook entry: look at your old note, your neighbors' average note, and your fixed facts.",
        formal_definition="The parametric map h_v <- f_w(h_v, AGG_{u in N(v)} h_u, x_v); here a one-hidden-layer tanh network over the concatenation [h_v; mean; x_v] with weights scaled so the Lipschitz bound is c.",
        everyday_example="Your recipe for a new opinion: 30% your old view, 40% your friends' average, 30% the news.",
    ))
    g.add(Term(
        name="Readout function g_w",
        eli5="The final glance at the notebook that turns it into a prediction.",
        formal_definition="A per-node output map o_v = g_w(h_v); this module uses a logistic-regression readout trained by gradient descent on the converged states (the paper allows any local output network).",
        everyday_example="Reading someone's diary summary to guess which team they support.",
    ))
    g.add(Term(
        name="Almeida-Pineda training",
        eli5="Train the notebook-writing rule by looking at the settled notebooks, without replaying the whole history.",
        formal_definition="A technique that backpropagates the output loss through the CONVERGED states only, treating the fixed-point iteration as the forward pass's last step; the 2009 paper trains f_w this way. Out of scope here: our f_w is fixed and random.",
        everyday_example="Grading a teacher by the final exam results, not by watching every class.",
    ))
    g.add(Term(
        name="Spectral radius",
        eli5="How much the 'core' of an update rule magnifies things after many rounds.",
        formal_definition="The largest absolute eigenvalue rho(A) of a matrix; the iteration with linear part A converges iff rho(A) < 1, and rho <= any operator norm, which is why norm bounds are conservative.",
        everyday_example="The compound-interest rate of a rumor: above 100% it explodes, below it dies out.",
    ))
    g.add(Term(
        name="tanh saturation",
        eli5="The S-shaped squashing function: outputs are stuck near -1 or +1 when inputs get big.",
        formal_definition="tanh maps R to (-1, 1) with derivative sech^2 in (0, 1]; in the saturated region the derivative is near 0, making the map LOCALLY contracting beyond what the norm bound promises (why our empirical rate < c).",
        everyday_example="A volume knob that stops adding loudness once you have turned it all the way up.",
    ))
    g.add(Term(
        name="PCA (principal component analysis)",
        eli5="Squeezing a wide table of numbers into 2 columns you can draw, keeping as much of the pattern as possible.",
        formal_definition="A linear projection onto the top-variance orthogonal directions of the data; used here to visualize 21-dimensional node states on a plane colored by club.",
        everyday_example="Summarizing a student by their two best subjects for a quick comparison chart.",
    ))
    return g


# ---------------------------------------------------------------------------
# Configuration (pydantic) with real input validation
# ---------------------------------------------------------------------------
class GNNConfig(BaseModel):
    """Configuration for FixedPointGNN.

    state_dim is the width of the node state. With our tight-contraction
    wiring every state channel tracks ONE input feature at ONE mixing depth,
    so state_dim must equal len(depth_levels) * n_features (21 for karate's
    7 features and the default 3 depths); `fit` checks and explains this.
    """

    state_dim: int = 21
    depth_levels: Tuple[float, ...] = (0.5, 0.75, 1.0)
    max_iters: int = 1000
    tol: float = 1e-10
    contraction: float = 0.9
    lr: float = 1.0
    l2: float = 0.01
    epochs: int = 4000
    aggregation: str = "mean"
    seed: int = 7

    @field_validator("state_dim", "max_iters", "epochs")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"must be a positive integer, got {v}.")
        return int(v)

    @field_validator("depth_levels")
    @classmethod
    def _depths(cls, v: Tuple[float, ...]) -> Tuple[float, ...]:
        if len(v) == 0:
            raise ValueError("depth_levels must not be empty.")
        for s in v:
            if not (0.0 < s <= 1.0):
                raise ValueError(f"depth levels must lie in (0, 1], got {s}.")
        return tuple(float(s) for s in v)

    @field_validator("tol")
    @classmethod
    def _tol(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {v}.")
        return float(v)

    @field_validator("contraction")
    @classmethod
    def _contraction(cls, v: float) -> float:
        if v <= 0.0:
            raise ValueError(f"contraction must be positive, got {v}.")
        if v >= 1.0:
            # NOT an error: the c >= 1 break demo must be constructible.
            # But Banach's guarantee is void, so warn loudly.
            warnings.warn(
                f"contraction c = {v} >= 1: the transition is NOT a "
                f"contraction, so Banach's theorem promises neither "
                f"convergence nor uniqueness. Expect oscillation or "
                f"non-convergence (this is exactly what the break demo "
                f"shows).",
                UserWarning,
                stacklevel=2,
            )
        return float(v)

    @field_validator("lr", "l2")
    @classmethod
    def _nonneg(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError(f"must be non-negative, got {v}.")
        return float(v)

    @field_validator("aggregation")
    @classmethod
    def _agg(cls, v: str) -> str:
        if v not in ("mean", "sum"):
            raise ValueError(f"aggregation must be 'mean' or 'sum', got {v!r}.")
        return v


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def make_karate_features(graph: nx.Graph) -> Tuple[np.ndarray, List[int]]:
    """x_v = [1, degree / max_degree, one-hot over 5 degree buckets]."""
    degrees = np.array([graph.degree(n) for n in graph.nodes()], dtype=float)
    edges = [2, 3, 4, 5, 6]  # 5 buckets: deg 0-1, 2, 3, 4, 5+ (edges at 2,3,4,5,6)
    bucket = np.clip(np.digitize(degrees, edges), 0, 4)
    one_hot = np.zeros((len(degrees), 5))
    one_hot[np.arange(len(degrees)), bucket] = 1.0
    X = np.column_stack([np.ones(len(degrees)), degrees / degrees.max(), one_hot])
    return X, [int(b) for b in bucket]


# ---------------------------------------------------------------------------
# Core algorithm classes (dataclasses, trivially constructible)
# ---------------------------------------------------------------------------
@dataclass
class FixedPointGNN:
    """The original 2009 GNN*: parallel recurrent state updates to a Banach
    fixed point, then a separately trained readout.

    Transition (applied to ALL nodes at once):
        h_v <- tanh(W1_h h_v + W1_m * agg_{u in N(v)} h_u + W1_x x_v + b1)
    with agg = mean (default) or sum. The h/m blocks are diagonal with
    per-channel gains gamma_h = c(1-s_j), gamma_m = c*s_j, so each channel's
    worst-case one-step amplification is exactly c; mean aggregation and
    |tanh'| <= 1 keep the whole stacked update a c-contraction in the
    sup norm on any graph.
    """

    config: GNNConfig = field(default_factory=GNNConfig)
    # --- fitted state ---
    states_: Optional[np.ndarray] = None
    delta_history_: List[float] = field(default_factory=list)
    n_iters_: int = 0
    converged_: bool = False
    lipschitz_bound_: Optional[float] = None
    empirical_rate_: Optional[float] = None
    W1_: Optional[np.ndarray] = None      # (d, 2d + p) hidden weights
    b1_: Optional[np.ndarray] = None      # (d,) hidden biases
    feature_dim_: Optional[int] = None

    def fit(self, graph: nx.Graph, X: np.ndarray,
            W1: Optional[np.ndarray] = None, b1: Optional[np.ndarray] = None,
            n_steps: Optional[int] = None) -> "FixedPointGNN":
        """Iterate the transition to its fixed point (or n_steps rounds).

        W1/b1: optional crafted weights (used by the c >= 1 break demo).
        n_steps: if given, run EXACTLY this many rounds and skip the
        convergence check/RuntimeError (used by the k-step exercise).
        """
        if not isinstance(graph, nx.Graph):
            raise TypeError(
                f"FixedPointGNN.fit expects a networkx Graph, got "
                f"{type(graph).__name__}."
            )
        if graph.number_of_nodes() == 0:
            raise ValueError(
                "Cannot run the GNN on an empty graph: there are no nodes "
                "to hold states."
            )
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != graph.number_of_nodes():
            raise ValueError(
                f"X must have shape (n_nodes, n_features) = "
                f"({graph.number_of_nodes()}, p); got {X.shape}."
            )
        if not np.isfinite(X).all():
            raise ValueError(
                "X contains NaN or infinite values; impute or drop them "
                "before fitting (a fixed point of a NaN-driven map is "
                "undefined)."
            )

        n, p = X.shape
        cfg = self.config
        agg_matrix = self._aggregation_matrix(graph, n)

        if W1 is None:
            if cfg.state_dim != len(cfg.depth_levels) * p:
                raise ValueError(
                    f"state_dim ({cfg.state_dim}) must equal "
                    f"len(depth_levels) * n_features = "
                    f"{len(cfg.depth_levels)} * {p} = "
                    f"{len(cfg.depth_levels) * p}: each state channel tracks "
                    f"one input feature at one neighbor-mixing depth "
                    f"(tight-contraction wiring; see Assumptions)."
                )
            W1, b1 = self._make_weights(p)
        else:  # crafted weights: validate shapes only
            W1 = np.asarray(W1, dtype=float)
            b1 = np.asarray(b1, dtype=float)
            d = cfg.state_dim
            if W1.shape != (d, 2 * d + p) or b1.shape != (d,):
                raise ValueError(
                    f"crafted W1 must have shape {(d, 2 * d + p)} and b1 "
                    f"{(d,)}; got {W1.shape} / {b1.shape}."
                )
        self.W1_, self.b1_, self.feature_dim_ = W1, b1, p
        d = W1.shape[0]

        # Lipschitz bookkeeping (sup-norm bound of the transition):
        # per-channel worst-case gain = |gamma_h| + |gamma_m| (rows of the
        # [h|m] blocks); with mean aggregation and |tanh'|<=1 this bounds
        # the whole stacked map.  W2 is the identity, so only W1 matters.
        hm_block = W1[:, :2 * d]
        self.lipschitz_bound_ = float(np.abs(hm_block).sum(axis=1).max())

        # --- the parallel fixed-point iteration ---------------------------
        H = np.zeros((n, d))
        self.delta_history_ = []
        self.converged_ = False
        rounds = cfg.max_iters if n_steps is None else int(n_steps)
        for t in range(rounds):
            Z = np.hstack([H, agg_matrix @ H, X])   # [self, aggregated, input]
            H_new = np.tanh(Z @ W1.T + b1)          # W2 = identity
            delta = float(np.abs(H_new - H).max())  # sup norm over nodes+channels
            self.delta_history_.append(delta)
            H = H_new
            if n_steps is None and delta < cfg.tol:
                self.converged_ = True
                break
        self.states_ = H
        self.n_iters_ = len(self.delta_history_)
        if n_steps is None and not self.converged_:
            raise RuntimeError(
                f"Fixed-point iteration did NOT converge within max_iter="
                f"{cfg.max_iters} rounds (last ||Delta h||_inf = "
                f"{self.delta_history_[-1]:.3e} >= tol {cfg.tol:.1e}). "
                f"Either the contraction guarantee is violated "
                f"(lipschitz_bound={self.lipschitz_bound_:.3f}) or the "
                f"budget/tolerance is unrealistic."
            )
        # empirical contraction rate: geometric mean of per-round ratios
        deltas = np.array(self.delta_history_)
        if len(deltas) >= 2:
            # guard both sides: float64 stagnation can make late deltas exactly 0
            good = (deltas[:-1] > 0) & (deltas[1:] > 0)
            if good.any():
                ratios = deltas[1:][good] / deltas[:-1][good]
                self.empirical_rate_ = float(np.exp(np.mean(np.log(ratios))))
        return self

    def _make_weights(self, p: int) -> Tuple[np.ndarray, np.ndarray]:
        """Seeded contraction-tight weights (the 'fixed random f_w' of the
        card: identity input wiring + gaussian jitter + random biases)."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        depths = np.repeat(np.array(cfg.depth_levels), p)   # channel depths
        W1h = np.diag(cfg.contraction * (1.0 - depths))
        W1m = np.diag(cfg.contraction * depths)
        # input wiring: channel j tracks feature j mod p ...
        W1x = np.zeros((cfg.state_dim, p))
        W1x[np.arange(cfg.state_dim), np.tile(np.arange(p), len(cfg.depth_levels))] = 1.0
        W1x += rng.normal(0.0, 0.02, size=(cfg.state_dim, p))  # ... plus jitter
        b1 = rng.normal(0.0, 0.05, size=(cfg.state_dim,))
        W1 = np.hstack([W1h, W1m, W1x])
        return W1, b1

    def _aggregation_matrix(self, graph: nx.Graph, n: int):
        """mean: row-normalized adjacency; sum: raw adjacency."""
        A = nx.to_scipy_sparse_array(graph, nodelist=list(graph.nodes()),
                                     format="csr").astype(float)
        if self.config.aggregation == "mean":
            deg = np.asarray(A.sum(axis=1)).ravel()
            safe = np.where(deg == 0, 1.0, deg)  # isolated rows stay all-zero
            return A.multiply(1.0 / safe[:, None]).tocsr()
        return A.tocsr()

    def initial_states(self, graph: nx.Graph, X: np.ndarray,
                       seed: Optional[int] = None) -> np.ndarray:
        """Random initial states (for the Banach 'any start works' demo)."""
        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        return rng.normal(0.0, 0.5, size=(graph.number_of_nodes(), self.config.state_dim))


@dataclass
class LogisticReadout:
    """Logistic regression trained by plain full-batch gradient descent on
    standardized states (train-split statistics only, bias column appended)."""

    lr: float = 1.0
    epochs: int = 4000
    l2: float = 0.01

    def train(self, states: np.ndarray, y: np.ndarray,
              train_idx: np.ndarray) -> "LogisticReadout":
        states = np.asarray(states, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.shape[0] != states.shape[0]:
            raise ValueError(
                f"y has length {y.shape[0]} but states has "
                f"{states.shape[0]} rows — one label per node is required."
            )
        if len(np.unique(y)) < 2:
            raise ValueError("Training labels must contain both classes.")
        mu = states[train_idx].mean(axis=0)
        sd = states[train_idx].std(axis=0) + 1e-9
        Z = np.hstack([(states - mu) / sd, np.ones((states.shape[0], 1))])
        w = np.zeros(Z.shape[1])
        self.loss_history_ = []
        for _ in range(self.epochs):
            s = 1.0 / (1.0 + np.exp(-Z[train_idx] @ w))
            grad = Z[train_idx].T @ (s - y[train_idx]) / len(train_idx)
            w -= self.lr * (grad + self.l2 * w)
            if _ % 100 == 0:
                p = s
                eps = 1e-12
                loss = -np.mean(y[train_idx] * np.log(p + eps)
                                + (1 - y[train_idx]) * np.log(1 - p + eps))
                self.loss_history_.append(float(loss))
        self.Z_, self.w_ = Z, w
        return self

    def predict(self, idx) -> np.ndarray:
        return (self.Z_[idx] @ self.w_ > 0).astype(int)


def evaluate_splits(states: np.ndarray, y: np.ndarray,
                    split_seeds=(42, 43, 44)) -> Tuple[List[float], float, float]:
    """Train the readout on 50% of nodes (fixed splits), test on the rest."""
    n = len(y)
    accs = []
    for s in split_seeds:
        perm = np.random.default_rng(s).permutation(n)
        tr, te = perm[: n // 2], perm[n // 2:]
        readout = LogisticReadout().train(states, y, tr)
        accs.append(float((readout.predict(te) == y[te]).mean()))
    spread = float(np.std(accs))
    return accs, float(np.mean(accs)), spread


# ---------------------------------------------------------------------------
# Optional torch / PyG comparison (guarded; NOT installed in this environment)
# ---------------------------------------------------------------------------
def guarded_pyg_note() -> None:
    """Informational note about the historical model's place in PyG.

    The absent path is the one exercised here; it must remain informational.
    """
    try:  # pragma: no cover - exercised only on machines with torch+PyG
        import torch  # noqa: F401
        import torch_geometric  # noqa: F401
        print("[pyg] torch_geometric IS installed: you can approximate this "
              "model by stacking GCNConv layers with a fixed small K and "
              "comparing against the fixed-point states.")
    except ImportError:
        print("[pyg] torch / torch_geometric not installed (expected in this "
              "environment) — skipping the optional PyG comparison.\n"
              "       The card lists the PyG equivalent as 'N/A (Historical "
              "baseline)': the 2009 fixed-point GNN predates PyG; its modern "
              "descendants (GCN, GIN) run K fixed message-passing steps "
              "instead of iterating to a fixed point. Exercise 3 measures "
              "exactly the K-vs-fixed-point difference on karate.")


# ---------------------------------------------------------------------------
# Happy path + Banach teaching demo
# ---------------------------------------------------------------------------
def happy_path_karate() -> dict:
    """Converge states on karate, train the readout, report accuracy."""
    graph = nx.karate_club_graph()
    X, buckets = make_karate_features(graph)
    y = np.array([1 if graph.nodes[n]["club"] == "Officer" else 0 for n in graph.nodes])
    cfg = GNNConfig(state_dim=21, depth_levels=(0.5, 0.75, 1.0),
                    contraction=0.9, tol=1e-10, max_iters=1000, seed=7)
    model = FixedPointGNN(cfg).fit(graph, X)
    print(f"Graph: {graph.number_of_nodes()} nodes / {graph.number_of_edges()} edges; "
          f"features per node: {X.shape[1]} columns [1, deg/17, 5x degree bucket].")
    print(f"State dim: {cfg.state_dim} channels = {len(cfg.depth_levels)} depths x "
          f"{X.shape[1]} features.")
    print(f"Converged in {model.n_iters_} rounds; first ||Delta h||_inf = "
          f"{model.delta_history_[0]:.3f}, last = {model.delta_history_[-1]:.2e}")
    print(f"Lipschitz bound (by construction): {model.lipschitz_bound_:.3f}; "
          f"empirical contraction rate: {model.empirical_rate_:.3f} "
          f"(lower because tanh saturates: |tanh'| < 1).")

    accs, mean_acc, spread = evaluate_splits(model.states_, y)
    print(f"\nLogistic readout (gradient descent) on converged states, "
          f"3 fixed 50/50 splits: per-split accuracies "
          f"{[f'{a:.2f}' for a in accs]}, mean {mean_acc:.3f} +/- {spread:.3f} (std).")
    print("Baseline for calibration: the same readout on 1-STEP states "
          "(no neighborhood mixing) is much worse (see Exercise 3).")
    one_step = FixedPointGNN(cfg).fit(graph, X, n_steps=1)
    accs1, mean1, _ = evaluate_splits(one_step.states_, y)
    print(f"  1-step states accuracy: {mean1:.3f} (per-split {[f'{a:.2f}' for a in accs1]})")
    return {"graph": graph, "X": X, "y": y, "model": model, "accs": accs,
            "mean_acc": mean_acc, "spread": spread, "one_step_acc": mean1,
            "buckets": buckets}


def banach_teaching_demo(happy: dict) -> dict:
    """(a) geometric decay + empirical rate vs c; (b) the c >= 1 break."""
    graph, X = happy["graph"], happy["X"]
    print("(a) Contraction sweep on karate: iterations shrink GEOMETRICALLY.")
    sweep = {}
    for c in (0.3, 0.6, 0.9):
        cfg = GNNConfig(state_dim=21, depth_levels=(0.5, 0.75, 1.0),
                        contraction=c, seed=7)
        m = FixedPointGNN(cfg).fit(graph, X)
        sweep[c] = m
        print(f"   c={c:<4}: {m.n_iters_:>3} iterations, empirical rate "
              f"{m.empirical_rate_:.3f}, final ||Delta h|| = "
              f"{m.delta_history_[-1]:.1e}")

    print("\n(b) BREAKING the contraction (c >= 1) — two honest facts:")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the warning is the point (edge case 7)
        cfg105 = GNNConfig(state_dim=21, depth_levels=(0.5, 0.75, 1.0),
                           contraction=1.05, seed=7)
    print("   Fact 1: the SEEDED weight family scaled to c=1.05 (norm bound "
          "1.05) still converged —")
    m105 = FixedPointGNN(cfg105).fit(graph, X)
    converged_105 = m105.converged_
    print(f"          {m105.n_iters_} rounds, empirical rate "
          f"{m105.empirical_rate_:.3f}, last ||Delta h|| = "
          f"{m105.delta_history_[-1]:.1e} -> Banach promises NOTHING at "
          "c>=1;\n          a bound > 1 does not force divergence, it only "
          "removes the guarantee.")
    print("   Fact 2: the CRAFTED sign-flip set (self-gain -1.05, bound "
          "exactly 1.05) NEVER settles:")
    rng = np.random.default_rng(3)
    d = 21
    W1_break = np.zeros((d, 2 * d + X.shape[1]))
    W1_break[np.arange(d), np.arange(d)] = -1.05          # self block: flip
    W1_break[:, 2 * d:] = 0.02 * rng.normal(size=(X.shape[1],))  # tiny inputs
    b1_break = 0.02 * rng.normal(size=(d,))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg_break = GNNConfig(state_dim=21, contraction=1.05, max_iters=400)
    try:
        FixedPointGNN(cfg_break).fit(graph, X, W1=W1_break, b1=b1_break)
        broke = False
    except RuntimeError as exc:
        broke = True
        print(f"          RuntimeError raised as documented: {str(exc)[:90]}...")
    print(f"          c=1.05 crafted set converges: {broke is False} "
          f"(expected: it does NOT; the demo FAILS if it converges).")
    m_break = FixedPointGNN(cfg_break).fit(graph, X, W1=W1_break, b1=b1_break,
                                           n_steps=400)
    deltas = np.array(m_break.delta_history_)
    print(f"          ||Delta h||_inf over 400 rounds: min {deltas.min():.3f}, "
          f"max {deltas.max():.3f} — a persistent oscillation that never "
          f"reaches tol={cfg_break.tol:.0e}.")
    return {"sweep": sweep, "broke": broke, "break_model": m_break,
            "m105": m105, "converged_105": converged_105}


# ---------------------------------------------------------------------------
# ELI5 walkthrough on a tiny path graph (<= 8 nodes)
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    """5-node path, 4-dim states, c=0.6: narrate rounds to the fixed point."""
    path = nx.path_graph(5)
    print("A tiny village of 5 houses in a row: 0 - 1 - 2 - 3 - 4.")
    print("Each house keeps a 10-number notebook (5 facts x 2 mixing depths).")
    print("rewrites its notebook from: its own old note (weight c*(1-s)),")
    print("the AVERAGE of its neighbors' notes (weight c*s), and its own")
    print("fixed facts (a 1, its degree, and degree buckets).")
    print("The c=0.6 rule promises: notebooks can only disagree LESS each")
    print("round — Banach says they MUST settle, always in the same place.\n")

    X = np.array([[1, 0.25, 1, 0, 0], [1, 0.5, 0, 1, 0], [1, 0.5, 0, 1, 0],
                  [1, 0.5, 0, 1, 0], [1, 0.25, 1, 0, 0]])  # [1, deg/4, buckets 0..4]
    cfg = GNNConfig(state_dim=10, depth_levels=(0.5, 1.0), contraction=0.6,
                    max_iters=300, tol=1e-9, seed=7)
    model = FixedPointGNN(cfg).fit(path, X)
    print("Round 0: all notebooks are zeros.")
    print(f"   house 0 (endpoint, 1 neighbor): {np.zeros(10)}")
    print(f"   house 2 (middle,  2 neighbors): {np.zeros(10)}\n")
    for t in range(1, 4):
        m_t = FixedPointGNN(cfg).fit(path, X, n_steps=t)
        print(f"Round {t}: house 0 notebook (first 5 numbers) -> {np.round(m_t.states_[0][:5], 3)}")
        print(f"         house 2 notebook (first 5 numbers) -> {np.round(m_t.states_[2][:5], 3)} "
              f"(moves differently: it averages TWO neighbors)\n")
    print("The biggest single notebook change per round (||Delta h||_inf):")
    for t in range(0, 12, 2):
        print(f"   round {t:>2}: {model.delta_history_[t]:.6f}")
    print(f"   ... after {model.n_iters_} rounds it fell below tol=1e-9 and "
          "we stopped.\n")
    print("Banach in action: start from RANDOM notebooks instead of zeros.")
    random_start = model.initial_states(path, X, seed=99)
    # iterate from the random start using the same weights
    agg = model._aggregation_matrix(path, 5)
    H = random_start.copy()
    for _ in range(400):
        H = np.tanh(np.hstack([H, agg @ H, X]) @ model.W1_.T + model.b1_)
    print(f"   fixed point from zeros:      house 2 = {np.round(model.states_[2], 4)}")
    print(f"   fixed point from random:    house 2 = {np.round(H[2], 4)}")
    print(f"   max difference: {np.abs(H - model.states_).max():.2e} — SAME "
          "fixed point, as promised.\n")
    print("Isolated-node rule: a house with NO neighbors averages nobody,")
    lonely = nx.Graph()
    lonely.add_node(0)
    X_lone = X[2:3]
    model_lone = FixedPointGNN(GNNConfig(state_dim=10, depth_levels=(0.5, 1.0),
                                         contraction=0.6, seed=7)).fit(lonely, X_lone)
    model_five = FixedPointGNN(GNNConfig(state_dim=10, depth_levels=(0.5, 1.0),
                                         contraction=0.6, seed=7)).fit(path, X)
    # house 2 in the path has neighbors, so compare against an ISOLATED copy:
    iso = nx.Graph()
    iso.add_nodes_from(range(5))
    iso.add_edge(0, 1)
    iso.add_edge(3, 4)
    model_iso = FixedPointGNN(GNNConfig(state_dim=10, depth_levels=(0.5, 1.0),
                                        contraction=0.6, seed=7)).fit(iso, X)
    diff = np.abs(model_iso.states_[2] - model_lone.states_[0]).max()
    print(f"   node 2 alone vs node 2 isolated in a 5-node graph: states "
          f"differ by {diff:.1e} (identical): only its OWN features matter.\n")
    print("Finally the readout: once notebooks settle, a simple classifier")
    print("reads each notebook to predict the node's label — that is the")
    print("whole 2009 GNN: settle first, predict second.")


# ---------------------------------------------------------------------------
# Edge cases & failure scenarios
# ---------------------------------------------------------------------------
def demonstrate_edge_cases() -> int:
    """Nine demonstrations; each prints PASS (correct behavior) or FAIL."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn, expected: tuple) -> None:
        try:
            fn()
            results.append((name, False))
            print(f"FAIL  {name}: expected {expected[0].__name__}, nothing raised")
        except expected as exc:
            results.append((name, True))
            print(f"PASS  {name}: raised {type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
        except Exception as exc:
            results.append((name, False))
            print(f"FAIL  {name}: expected {expected[0].__name__}, got {type(exc).__name__}: {exc}")

    graph = nx.karate_club_graph()
    X, _ = make_karate_features(graph)

    print("Case 1: empty graph -> ValueError")
    check("empty graph",
          lambda: FixedPointGNN().fit(nx.Graph(), np.zeros((0, 7))),
          (ValueError,))

    print("Case 2: max_iters exceeded (budget too small) -> RuntimeError")
    check("max_iters exceeded",
          lambda: FixedPointGNN(GNNConfig(state_dim=21, max_iters=5)).fit(graph, X),
          (RuntimeError,))

    print("Case 3a: tol too tight FOR THE BUDGET (tol=1e-14, max_iters=100) -> RuntimeError")
    check("tol too tight for budget",
          lambda: FixedPointGNN(GNNConfig(state_dim=21, tol=1e-14,
                                          max_iters=100)).fit(graph, X),
          (RuntimeError,))

    print("Case 3b: tol below the float64 floor (1e-300) -> honest stagnation note")
    m_stag = FixedPointGNN(GNNConfig(state_dim=21, tol=1e-300,
                                     max_iters=1000)).fit(graph, X)
    stag_ok = m_stag.converged_ and m_stag.delta_history_[-1] == 0.0
    print(f"      {'PASS' if stag_ok else 'FAIL'}  converged={m_stag.converged_}, last "
          f"||Delta h|| = {m_stag.delta_history_[-1]:.1e}: around 1e-16 the states "
          "stop changing in float64\n      (relative change below machine epsilon), "
          "so the delta is EXACTLY 0 and even tol=1e-300 reports 'converged'.\n      "
          "Practical rule: tol below ~1e-14 measures float arithmetic, not the model.")
    results.append(("tol below float floor stagnates to exact 0", stag_ok))

    print("Case 4: wrong feature dimensionality (state_dim not divisible) -> ValueError")
    check("wrong feature dims",
          lambda: FixedPointGNN(GNNConfig(state_dim=20)).fit(graph, X),
          (ValueError,))

    print("Case 5: features containing NaN -> ValueError")
    X_nan = X.copy()
    X_nan[3, 1] = np.nan
    check("NaN in features",
          lambda: FixedPointGNN(GNNConfig(state_dim=21)).fit(graph, X_nan),
          (ValueError,))

    print("Case 6: isolated node -> its state depends ONLY on its own x_v")
    iso2 = nx.Graph()
    iso2.add_nodes_from(range(4))
    iso2.add_edges_from([(1, 2), (2, 3)])          # node 0 isolated here
    X4 = np.array([[1, 0.5, 0, 1, 0], [1, 0.5, 0, 1, 0],
                   [1, 0.5, 0, 1, 0], [1, 0.5, 0, 1, 0]])
    cfg4 = GNNConfig(state_dim=10, depth_levels=(0.5, 1.0), tol=1e-13, seed=7)
    b = FixedPointGNN(cfg4).fit(iso2, X4).states_[0]     # node 0, isolated, 4-node graph
    lone = nx.Graph()
    lone.add_node(0)
    c = FixedPointGNN(cfg4).fit(lone, X4[:1]).states_[0]  # the same node, alone
    # and a NON-isolated node must differ (sanity that the test can fail):
    iso1 = nx.Graph()
    iso1.add_nodes_from(range(4))
    iso1.add_edges_from([(0, 1), (1, 2), (2, 3)])  # node 0 has a neighbor here
    a = FixedPointGNN(cfg4).fit(iso1, X4).states_[0]
    ok = (np.abs(b - c).max() < 1e-9) and (np.abs(a - c).max() > 1e-3)
    print(f"      {'PASS' if ok else 'FAIL'}  isolated node 0: same state alone vs in a "
          f"4-node graph (diff {np.abs(b - c).max():.1e});\n      with a neighbor its "
          f"state changes (diff {np.abs(a - c).max():.1f}) — the test can fail.")
    results.append(("isolated node state depends only on x_v", ok))

    print("Case 7: contraction >= 1 -> UserWarning at construction (not an error)")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GNNConfig(state_dim=21, contraction=1.05)
    ok = len(caught) == 1 and caught[0].category is UserWarning
    print(f"      {'PASS' if ok else 'FAIL'}  warning issued: "
          f"{str(caught[0].message)[:80]}..." if ok else "      FAIL  no warning")
    results.append(("c >= 1 warns at construction", ok))

    print("Case 8: crafted c=1.05 set never converges -> RuntimeError (documented choice)")
    rng = np.random.default_rng(3)
    d = 21
    W1_break = np.zeros((d, 2 * d + X.shape[1]))
    W1_break[np.arange(d), np.arange(d)] = -1.05
    W1_break[:, 2 * d:] = 0.02 * rng.normal(size=(X.shape[1],))
    b1_break = 0.02 * rng.normal(size=(d,))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the c>=1 warning is case 7's job
        cfg_break_case = GNNConfig(state_dim=21, contraction=1.05, max_iters=400)
    check("c=1.05 crafted non-convergence",
          lambda: FixedPointGNN(cfg_break_case).fit(graph, X,
                                                    W1=W1_break, b1=b1_break),
          (RuntimeError,))

    print("Case 9: SUM aggregation at c=0.9 breaks the guarantee -> RuntimeError")
    try:
        FixedPointGNN(GNNConfig(state_dim=21, aggregation="sum",
                                max_iters=400)).fit(graph, X)
        ok = False
        print("FAIL  sum aggregation: converged (expected non-convergence)")
    except RuntimeError as exc:
        ok = True
        print(f"PASS  sum aggregation raised RuntimeError: {str(exc)[:80]}...")
    results.append(("sum aggregation non-convergence", ok))

    n_pass = sum(1 for _, ok in results if ok)
    print(f"\nEdge cases: {n_pass}/{len(results)} passed.")
    return n_pass * 100 + len(results)


# ---------------------------------------------------------------------------
# Figures (dpi=150, module-number prefixes, saved to the CURRENT directory)
# ---------------------------------------------------------------------------
def make_figures(happy: dict, banach: dict) -> None:
    graph, model = happy["graph"], happy["model"]
    y = happy["y"]

    # --- Figure 1: input graph ---------------------------------------------
    pos = nx.spring_layout(graph, seed=42)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    club_colors = ["#1f77b4" if graph.nodes[n]["club"] == "Mr. Hi" else "#d62728"
                   for n in graph.nodes]
    sizes = [80 + 55 * graph.degree(n) for n in graph.nodes]
    nx.draw_networkx_edges(graph, pos, alpha=0.3, ax=ax)
    nx.draw_networkx_nodes(graph, pos, node_color=club_colors, node_size=sizes, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=8, ax=ax)
    ax.set_title("Input: karate club with TRUE factions\n(node size = degree; "
                 "degree-derived features are the only raw information)")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig("fig_05_gnn_input_graph.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: convergence curves ---------------------------------------
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for c, m in sorted(banach["sweep"].items()):
        ax.semilogy(range(1, m.n_iters_ + 1), m.delta_history_,
                    label=f"c={c}: {m.n_iters_} iters, rate {m.empirical_rate_:.3f}")
    m_break = banach["break_model"]
    ax.semilogy(range(1, m_break.n_iters_ + 1), m_break.delta_history_,
                color="crimson", label="c=1.05 (crafted flip): NEVER converges")
    ax.axhline(1e-10, color="gray", ls=":", label="tol = 1e-10")
    ax.set_xlabel("iteration t")
    ax.set_ylabel(r"$\|\Delta h\|_\infty$ (sup-norm state change)")
    ax.set_title("Banach in action: geometric decay for c < 1;\n"
                 "persistent oscillation when the contraction is broken (c=1.05)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig_05_gnn_convergence.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: the break demo on its own (linear scale) -----------------
    deltas = np.array(m_break.delta_history_)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(range(1, len(deltas) + 1), deltas, color="crimson", lw=0.9)
    ax.axhline(1e-10, color="gray", ls=":", label="tol = 1e-10")
    ax.set_xlabel("iteration t")
    ax.set_ylabel(r"$\|\Delta h\|_\infty$")
    ax.set_title(f"BREAKING contraction: crafted c=1.05 weight set (self-gain -1.05)\n"
                 f"oscillates forever — ||Delta h|| stays in "
                 f"[{deltas.min():.2f}, {deltas.max():.2f}] after 400 rounds")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig_05_gnn_break_contraction.png", dpi=150)
    plt.close(fig)

    # --- Figure 4: PCA of converged states + accuracy ------------------------
    states = model.states_
    centered = states - states.mean(axis=0)
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    pcs = centered @ Vt[:2].T
    var_explained = (S[:2] ** 2 / (S ** 2).sum() * 100)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    for club, color, name in ((0, "#1f77b4", "Mr. Hi"), (1, "#d62728", "Officer")):
        mask = y == club
        axes[0].scatter(pcs[mask, 0], pcs[mask, 1], c=color, s=60, label=name)
    axes[0].set_xlabel(f"PC1 ({var_explained[0]:.0f}% var)")
    axes[0].set_ylabel(f"PC2 ({var_explained[1]:.0f}% var)")
    axes[0].set_title("PCA of converged 21-dim node states\n"
                      "(linear separability by club is visible)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    labels = [f"split {s}" for s in (42, 43, 44)]
    axes[1].bar(labels, happy["accs"], color=["#9ecae1"] * 3)
    axes[1].axhline(happy["mean_acc"], color="#1f77b4", ls="-",
                    label=f"mean = {happy['mean_acc']:.3f}")
    axes[1].axhline(happy["one_step_acc"], color="gray", ls="--",
                    label=f"1-step baseline = {happy['one_step_acc']:.3f}")
    axes[1].axhline(0.5, color="red", ls=":", label="chance (0.5)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("held-out accuracy")
    axes[1].set_title("Readout accuracy on converged states\n"
                      "(3 fixed 50/50 splits, gradient-descent logistic readout)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Outcome: fixed-point mixing turns weak degree features into "
                 "separable states", fontsize=13)
    fig.tight_layout()
    fig.savefig("fig_05_gnn_states_and_accuracy.png", dpi=150)
    plt.close(fig)

    print("Saved figures: fig_05_gnn_input_graph.png, fig_05_gnn_convergence.png,")
    print("               fig_05_gnn_break_contraction.png, fig_05_gnn_states_and_accuracy.png")
    show_figure()


# ===========================================================================
# EXERCISE SOLUTIONS (hints only appeared in docstring section 10)
# ===========================================================================
@dataclass
class Exercise1Solution:
    """Sweep c, record iterations + empirical rate, compare to theory.

    Theory: to go from the first delta d0 to tol at geometric rate r needs
    about log(tol/d0)/log(r) rounds.
    """

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        X, _ = make_karate_features(self.graph)
        rows = []
        for c in (0.3, 0.45, 0.6, 0.75, 0.9, 0.95):
            model = FixedPointGNN(GNNConfig(state_dim=21, contraction=c,
                                            tol=1e-10, seed=7)).fit(self.graph, X)
            rate = model.empirical_rate_
            theory = np.log(model.config.tol / model.delta_history_[0]) / np.log(rate)
            rows.append({"c": c, "iterations": model.n_iters_,
                         "empirical_rate": rate, "theory_log(tol)/log(rate)": theory})
        self.table_ = pd.DataFrame(rows)
        print(self.table_.to_string(index=False))
        print("\nReading: iterations grow steeply as c -> 1, matching the theory")
        print("formula iterations ~ log(tol/delta0)/log(rate) quite well; the")
        print("deviations come from the early rounds, where the empirical rate")
        print("is not yet constant (tanh not yet in its linear regime).")
        return self.table_

    def plot(self) -> None:
        t = self.table_
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        ax.plot(t["c"], t["iterations"], "-o", label="measured iterations")
        ax.plot(t["c"], t["theory_log(tol)/log(rate)"], "--s",
                label=r"theory: $\ln(tol/\Delta h_0)/\ln(rate)$")
        ax.set_yscale("log")
        ax.set_xlabel("contraction coefficient c")
        ax.set_ylabel("iterations to reach tol=1e-10 (log scale)")
        ax.set_title("Exercise 1: iterations-to-convergence vs c\n"
                     "(theory uses the MEASURED rate, which is below c due to tanh saturation)")
        ax.legend()
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig("fig_05_gnn_ex1_iterations.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_05_gnn_ex1_iterations.png")


@dataclass
class Exercise2Solution:
    """Mean vs SUM aggregation: stability and what c would be needed."""

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        X, _ = make_karate_features(self.graph)
        mean_model = FixedPointGNN(GNNConfig(state_dim=21, contraction=0.9,
                                             aggregation="mean", seed=7)).fit(self.graph, X)
        max_degree = max(dict(self.graph.degree()).values())
        # run SUM aggregation for exactly 400 rounds (no convergence exception)
        sum_model = FixedPointGNN(GNNConfig(state_dim=21, contraction=0.9,
                                            aggregation="sum", max_iters=400,
                                            seed=7)).fit(self.graph, X, n_steps=400)
        converged = sum_model.delta_history_[-1] < 1e-10
        self.summary_ = pd.DataFrame({
            "aggregation": ["mean", "sum"],
            "converged": [True, converged],
            "iterations": [mean_model.n_iters_, 400],
            "last_delta": [mean_model.delta_history_[-1], sum_model.delta_history_[-1]],
        })
        print(self.summary_.to_string(index=False))
        print(f"\nWhy: with SUM aggregation the neighbor term of a degree-{max_degree} node")
        print(f"carries up to {max_degree}x the magnitude of the mean term, so the worst-case")
        print(f"one-step gain is about c * {max_degree} = {0.9 * max_degree:.1f} >> 1 — the")
        print("sup-norm contraction argument collapses and the states saturate into a")
        print(f"persistent flip-flop (last ||Delta h|| = "
              f"{sum_model.delta_history_[-1]:.3f}). To restore the")
        print(f"bound for EVERY node you would need c <= 1/{max_degree} = "
              f"{1.0 / max_degree:.3f}, which leaves almost no mixing budget on this graph.")
        return self.summary_

    def plot(self) -> None:
        X, _ = make_karate_features(self.graph)
        mean_model = FixedPointGNN(GNNConfig(state_dim=21, contraction=0.9,
                                             aggregation="mean", seed=7)).fit(self.graph, X)
        sum_model = FixedPointGNN(GNNConfig(state_dim=21, contraction=0.9,
                                            aggregation="sum", max_iters=400,
                                            seed=7)).fit(self.graph, X, n_steps=400)
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        ax.semilogy(range(1, len(mean_model.delta_history_) + 1),
                    mean_model.delta_history_, label="MEAN aggregation (converges)")
        ax.semilogy(range(1, len(sum_model.delta_history_) + 1),
                    sum_model.delta_history_, color="crimson",
                    label="SUM aggregation (never converges; gain scales with degree)")
        ax.axhline(1e-10, color="gray", ls=":", label="tol")
        ax.set_xlabel("iteration t")
        ax.set_ylabel(r"$\|\Delta h\|_\infty$")
        ax.set_title("Exercise 2: mean aggregation preserves the contraction;\n"
                     "sum aggregation destroys it (degree-17 nodes get 17x the gain)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("fig_05_gnn_ex2_aggregation.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_05_gnn_ex2_aggregation.png")


@dataclass
class Exercise3Solution:
    """k steps vs the fixed point: when does convergence matter?"""

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        X, _ = make_karate_features(self.graph)
        y = np.array([1 if self.graph.nodes[n]["club"] == "Officer" else 0
                      for n in self.graph.nodes])
        cfg = GNNConfig(state_dim=21, contraction=0.9, tol=1e-10, seed=7)
        fixed = FixedPointGNN(cfg).fit(self.graph, X)
        rows = []
        for k in (1, 2, 3, 5, 8, 16):
            m_k = FixedPointGNN(cfg).fit(self.graph, X, n_steps=k)
            accs, mean_acc, _ = evaluate_splits(m_k.states_, y)
            dist = float(np.abs(m_k.states_ - fixed.states_).max())
            rows.append({"k_steps": k, "accuracy": mean_acc,
                         "per_split": [round(a, 2) for a in accs],
                         "distance_to_fixed_point": dist})
        accs, mean_acc, _ = evaluate_splits(fixed.states_, y)
        rows.append({"k_steps": f"fixed point ({fixed.n_iters_} steps)",
                     "accuracy": mean_acc, "per_split": [round(a, 2) for a in accs],
                     "distance_to_fixed_point": 0.0})
        self.table_ = pd.DataFrame(rows)
        print(self.table_.to_string(index=False))
        print("\nReading: accuracy climbs from 0.31 (k=1, features only) through")
        print("0.77 (k=3) and stops improving by k=8 — even though the states")
        print("are STILL ~0.08 from the fixed point at k=8 (~0.02 at k=16).")
        print("'Close enough' for the downstream task arrives long before the")
        print("true fixed point; but 1-2 steps are strictly worse. This is the")
        print("practical justification for modern K-layer GCNs (small fixed K).")
        return self.table_

    def plot(self) -> None:
        t = self.table_
        xs = [1, 2, 3, 5, 8, 16, 135]
        ys = list(t["accuracy"][:6]) + [float(t["accuracy"].iloc[6])]
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.plot(xs, ys, "-o")
        ax.axhline(0.5, color="red", ls=":", label="chance level")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_xlabel("number of propagation steps k (log scale; 135 = fixed point)")
        ax.set_ylabel("held-out readout accuracy")
        ax.set_title("Exercise 3: accuracy vs propagation depth\n"
                     "(1-2 steps are far from enough; ~8 steps match the fixed point)")
        ax.legend()
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig("fig_05_gnn_ex3_ksteps.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_05_gnn_ex3_ksteps.png")


# ---------------------------------------------------------------------------
# main(): drives everything, ends with assert-based SELF-CHECK
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    set_global_seed(42)
    print("=" * 78)
    print("Module 05 — The Original GNN (Scarselli et al. 2009) — Fixed-Point GNN")
    print("=" * 78)

    section("GLOSSARY")
    build_glossary().print_glossary()

    section("GUARDED PYG NOTE")
    guarded_pyg_note()

    section("HAPPY PATH: karate club node classification via fixed-point states")
    happy = happy_path_karate()

    section("BANACH TEACHING DEMO: geometric decay, empirical rate, and the c>=1 break")
    banach = banach_teaching_demo(happy)

    section("ELI5 WALKTHROUGH (5-house path, notebooks settling)")
    eli5_walkthrough()

    section("EDGE CASES & FAILURE SCENARIOS")
    edge_code = demonstrate_edge_cases()  # encodes pass/total counts

    section("FIGURES")
    make_figures(happy, banach)

    section("EXERCISE SOLUTIONS")
    print("--- Exercise 1: contraction sweep (iterations vs c) ---")
    ex1 = Exercise1Solution()
    ex1.run()
    ex1.plot()
    print("\n--- Exercise 2: mean vs sum aggregation ---")
    ex2 = Exercise2Solution()
    ex2.run()
    ex2.plot()
    print("\n--- Exercise 3: k steps vs the fixed point ---")
    ex3 = Exercise3Solution()
    ex3.run()
    ex3.plot()

    # -----------------------------------------------------------------------
    section("SELF-CHECK")
    n_pass, n_total = 0, 0

    def check(description: str, condition: bool) -> None:
        nonlocal n_pass, n_total
        n_total += 1
        assert condition, f"SELF-CHECK FAILED: {description}"
        n_pass += 1
        print(f"  ok  {description}")

    model = happy["model"]
    deltas = np.array(model.delta_history_)
    check(f"converged within budget ({model.n_iters_} <= 1000 rounds)", model.converged_)
    check(f"final sup-norm change below tol ({deltas[-1]:.1e} < 1e-10)",
          deltas[-1] < 1e-10)
    check(f"empirical contraction rate ({model.empirical_rate_:.3f}) does not exceed "
          f"the bound c=0.90 (tanh saturation makes it strictly smaller)",
          model.empirical_rate_ <= 0.90 + 1e-9)
    ratios = deltas[1:] / deltas[:-1]
    check("||Delta h|| decays geometrically (median ratio < 1)",
          float(np.median(ratios)) < 1.0)
    sweep = banach["sweep"]
    check("iterations increase with c: iters(0.3) < iters(0.6) < iters(0.9)",
          sweep[0.3].n_iters_ < sweep[0.6].n_iters_ < sweep[0.9].n_iters_)
    check("crafted c=1.05 set does NOT converge (RuntimeError raised)",
          banach["broke"])
    break_deltas = np.array(banach["break_model"].delta_history_)
    check(f"crafted c=1.05 oscillation stays far above tol "
          f"(min ||Delta h|| = {break_deltas.min():.3f} >> 1e-10)",
          break_deltas.min() > 1e-6)
    check(f"readout accuracy in the expected band: mean {happy['mean_acc']:.3f} >= 0.75 "
          f"(and every split >= 0.65)",
          happy["mean_acc"] >= 0.75 and min(happy["accs"]) >= 0.65)
    check(f"1-step baseline is clearly worse ({happy['one_step_acc']:.3f} < 0.65): "
          f"neighborhood mixing carries the signal",
          happy["one_step_acc"] < 0.65)
    check("all states finite", bool(np.isfinite(model.states_).all()))
    n_edge_pass, n_edge_total = edge_code // 100, edge_code % 100
    check(f"all edge cases behaved as documented ({n_edge_pass}/{n_edge_total})",
          n_edge_pass == n_edge_total)

    print(f"\nSELF-CHECK PASSED ({n_pass}/{n_total})")
    print(f"Total runtime: {time.perf_counter() - t0:.2f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
