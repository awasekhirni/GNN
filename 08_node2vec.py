#!/usr/bin/env python3
# ============================================================================
# File:    08_node2vec.py
# Module:  08 of the Graph-ML Learning Module Series
# Series:  Graph Machine Learning from Scratch (tier 1: Scratch / Classical
#          Graph Foundations)
# Purpose: Node2Vec (Grover & Leskovec, WSDM 2016) from scratch in pure
#          numpy: a biased SECOND-ORDER random walker controlled by the
#          return parameter p and the in-out parameter q, feeding a
#          full-softmax skip-gram (module-06 design, self-contained here).
#          Demonstrates the p/q tradeoff on karate-club homophily and on a
#          synthetic "twins" structural-equivalence task, and verifies the
#          DeepWalk equivalence at p=q=1.
# Run:     cd graph_learning_modules && python3 08_node2vec.py
# ============================================================================
"""
Module 08 — Node2Vec: Biased Random Walk Embeddings
===================================================

Technical card metadata
-----------------------
- Card id:        8
- Tier:           1 — Scratch / Classical Graph Foundations
- Name:           Node2Vec
- Year:           2016 (Grover & Leskovec, WSDM 2016; arXiv:1607.00653)
- Category:       Biased Random Walk Embedding
- Core mechanism: Uses second-order random walks controlled by return (p)
  and in-out (q) parameters to balance BFS and DFS exploration.
- PyG class:      torch_geometric.nn.Node2Vec (guarded optional comparison
  at the end of this module; torch/PyG are NOT installed in this
  environment, so the informational skip path is the one that runs here).

Installation: pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic
Usage:        python3 08_node2vec.py

Design principles (mirroring the BPE exemplar)
----------------------------------------------
- DRY: one BiasedRandomWalker (memoized transition tables), one
  SkipGramTrainer (full softmax, module-06 design, self-contained), one
  train_node2vec driver reused by every experiment and exercise.
- Dataclasses for stateful algorithm classes (BiasedRandomWalker,
  SkipGramTrainer, exercise solutions) with sensible defaults.
- Pydantic BaseModel for Node2VecConfig (validated ranges for p, q,
  walk_length, walks_per_node, window, dim, epochs, lr) and for the
  Term/Glossary jargon registry.
- Fixed seeds everywhere; every number in section 9 is reproducible.
- Self-checks: main() ends with assert-based invariants (SELF-CHECK block).

1. Concept Summary (ELI5)
-------------------------
Imagine you are a tourist in a city whose map is a friendship network, and
your job is to write a travel diary that describes each neighborhood. To
describe a PERSON well, you can wander the city two ways. If you keep
zig-zagging around the same few blocks (staying close to where you just
came from), your diary describes each person by their immediate circle —
their ROLE in the local structure (like noticing that two people are both
"the popular kid of their own block", even if the blocks are far apart).
If you instead keep marching outward, block after block, your diary
describes each person by the wider REGION they belong to — their community.
Node2Vec puts a steering dial on the tourist: the "return" setting p says
how tempted you are to walk straight back the way you came, and the
"in-out" setting q says how tempted you are to walk further AWAY from
where you came versus staying near it. Small p = lots of backtracking;
small q = adventurous outward marches (depth-first, community-flavored);
large q = skittish, stay-near exploration (breadth-first, role-flavored).
Every tourist trip is written down as a sentence of visited people, and a
word2vec-style learner (skip-gram) reads all the sentences so that people
who keep appearing in similar sentences get similar lists of numbers —
their embedding. p and q are the whole point of node2vec: they are the
two knobs that let ONE model slide between "community detector" and
"role detector".

2. Use Cases
------------
(1) Community discovery and user segmentation (homophily). A platform
wants to group millions of users into coherent audiences — interest
clusters, churn-risk cohorts, regional communities — using nothing but the
interaction graph. DeepWalk-style walks already work, but node2vec's q
knob matters in production: with q < 1 the walker marches outward through
dense regions, so the sentences a walk produces stay inside one community,
and the skip-gram embeddings end up dominated by community identity. That
is exactly what a segmentation model needs, and the paper's headline
experiments show DFS-biased settings beating fixed BFS/DFS baselines on
multi-label classification over social graphs (BlogCatalog-style). This
module rehearses the recipe in miniature: on the karate club, every (p, q)
setting we tried separates the two clubs well (0.83-0.98 logistic-regression
accuracy, majority baseline 0.50), and the differences between settings
are within one-test-node noise at this scale — an honest, useful lesson
that the p/q effect needs a task that distinguishes community from role,
which is what the twins experiment below is for. The full-scale workflow —
generate walks, train skip-gram, cluster or classify — is identical; only
the node count changes. One practical caveat the module also rehearses:
walk generation is embarrassingly parallel (every walk is independent),
so industrial deployments generate corpora with worker pools while only
the skip-gram phase needs shared parameter state — a distribution
pattern the learner can already see the shape of in this module's tiny
corpus loop.

(2) Structural role discovery: hubs, bridges, and peripheries across
communities. Many questions are NOT about community: which accounts are
"bridge" accounts connecting otherwise separate groups, which machines are
leaf nodes, which junctions play the same local role on different sides of
the network? Nodes like these can be far apart (different communities) yet
locally identical, and community-flavored embeddings actively push them
apart. node2vec's BFS-like settings (q > 1, and/or small p) keep the walk
bouncing among a node's immediate neighbors, so the sentence for a node is
essentially a census of its local structure; structurally identical nodes
then produce similar context distributions and land near each other in
embedding space even when they are many hops apart. The paper's Les
Miserables experiment is the classic demo: with BFS-biased walks the
hubs of different communities cluster together. Our twins-graph experiment
measures exactly this claim: two identical cliques joined by a bridge,
where corresponding nodes are structurally identical but several hops
apart. Under the BFS-ish setting (p=0.25, q=4) the corresponding pairs are
consistently the closest cross-community pairs (advantage positive for
every seed), while under the DFS-ish setting (p=4, q=0.25) the two cliques
merge into one blob and that structural resolution disappears (advantage
negative for every seed).

(3) Recommendation with a diversity dial. A recommender that only ever
says "more of the same" is easy with any embedding; real systems must
trade off "similar to what you liked" (homophily) against "plays the same
role in a different part of the catalog" (structural equivalence — the
serendipity axis). Because node2vec exposes the tradeoff as two
interpretable parameters, a team can train TWO embedding tables on the
same interaction graph — one DFS-ish for "people like you", one BFS-ish
for "items shaped like this one" — and blend their nearest-neighbor lists.
That is much cheaper than hand-engineering a diversity feature, and the
parameters mean something a product manager can reason about ("raise q to
make the walker braver about leaving the neighborhood"). This module's
karate numbers illustrate the subtlety a team will hit: on a task where
community is the signal, several settings tie (our karate accuracies
0.83-0.98), so the choice of p and q should be driven by a task that
actually distinguishes the two regimes — we demonstrate with the twins
graph, and Exercise 1 sweeps the full 3x3 (p, q) grid so the learner can
watch how the accuracy landscape moves with a tiny budget. Because both
tables come from the same walker and trainer code, the marginal cost of
the second table is one more training run — an operations-friendly
property that fancier diversity models rarely share.

(4) Protein-function prediction in molecular networks. Biologists have
protein-protein interaction graphs where edges are noisy and incomplete,
and two distinct questions need embeddings. Function prediction asks
"which annotation group does this protein belong to?" — a homophily
question, best served by walks that roam the functional module (q < 1).
Active-site and complex-membership questions ask "which proteins play the
same docking role in different complexes?" — a structural question, best
served by local, BFS-ish walks. The same graph, one method, two parameter
settings, two biological readouts — node2vec's paper makes exactly this
kind of argument on biological and knowledge graphs. The module's
protocol transfers directly: embeddings in, off-the-shelf classifier or
cosine ranking out; the karate classification experiment (logistic
regression on 16-dim embeddings, fixed split) is the same evaluation a
bioinformatician would run on a labeled subset of a PPI network. Our
measured result — every setting at or above 0.83 accuracy with the
uniform baseline at 0.50 — is the expected shape: homophily tasks are
forgiving, so the interesting comparisons come from tasks that isolate
structure, like the twins experiment. A bioinformatician would then plug
the embeddings into the pipelines the field already trusts —
nearest-neighbor function transfer, cluster-then-annotate — with the one
new degree of freedom being which end of the p/q dial produced them.

(5) Enterprise and infrastructure networks: patching by role, not by
name. A security team with a 50,000-machine network cannot audit
everything, so it wants to find machines that are structurally equivalent
— two domain controllers in different regions, two identical leaf
web servers — because a vulnerability demonstrated on one almost
certainly applies to its structural twins. Community-based embeddings
cannot find these pairs (different regions = far apart), but BFS-biased
node2vec can, because the walk sentence for each machine is its local
wiring pattern. The workflow is: embed with (small p, large q), rank all
pairs by cosine similarity, and audit the top cross-community pairs. The
twins experiment in this module is the two-community version of that
pipeline, and its measured lesson generalizes: the structural signal
shows up as corresponding pairs being the LEAST-separated cross-community
pairs (+0.06 to +0.09 cosine advantage per seed under the BFS-ish
setting), not as large positive similarity — reading absolute cosine
values naively would miss it, and knowing to look at the advantage is
the skill. The same pipeline doubles as a change detector: re-embedding
after each infrastructure change and watching structural twins drift
apart tells the team that a machine's local role has changed, often
before an incident report does.

(6) Citation networks: field grouping versus publishing role. A
bibliographic graph connects papers by citations. "Which papers belong
to the same research area?" is homophily — DFS-ish walks that traverse
dense citation clusters produce area-flavored embeddings, useful for
reviewer assignment and literature search. "Which papers play the same
ROLE — survey, methods paper, benchmark — in different areas?" is
structural equivalence, valuable for expert matching and for spotting
that a niche field is re-inventing a known methods paper. The two
questions need the two ends of node2vec's dial on the same underlying
graph, and the paper's Label Propagation-style experiments on citation
data are the standard citation for the homophily end. This module keeps
the compute karate-scale (34 nodes, seconds per run) so a learner can
watch the whole pipeline — walks, skip-gram loss decreasing, PCA pictures
separating the clubs, the twins advantage flipping sign between settings —
which is precisely what a practitioner would look for before trusting a
run on a million-paper graph. It also keeps the reproducibility story
honest: every figure and number in this module is regenerated by one
command with fixed seeds, so a learner who later runs a citation-scale
job can diff their intermediate diagnostics — loss levels, walk traces,
per-seed spreads — against a known-good small case.

(7) Fraud and anomaly detection with tuned exploration. Fake-account
rings are engineered to look locally plausible: each fake account follows
a realistic-looking mixture of real users, but the RING's wiring — many
accounts sharing the same small set of targets — is a structural
signature. Community-flavored embeddings would bury the fakes inside the
target community; BFS-ish walks surface them, because what the walk
records is the local wiring, and accounts with identical wiring end up
adjacent in embedding space regardless of which community they parasitize.
Conversely, when an analyst wants to know which LEGITIMATE community a
suspicious account is embedded in (for takedown prioritization), the
DFS-ish table answers. Having both tables from one method, with
parameters that are interpretable rather than magical, is why node2vec
remains a standard first tool for graph anomaly work. The module's
equivalence check also matters operationally: at p=q=1 node2vec IS
DeepWalk, so a team can keep one implementation and reproduce its
DeepWalk baseline by setting two numbers to one — we verify that claim
mechanically (uniform transition tables, visit-count correlation 0.99
against a plain uniform walker) rather than trusting the paper's
footnote. That mechanical habit — verify the reduction, then use it — is
what lets an analyst team standardize on one walker implementation and
still cite both baselines honestly in their reports.

3. Questions This Module Answers
--------------------------------
Conceptual
- What is a second-order random walk, and how does it differ from the
  first-order walks of DeepWalk?
- What do the return parameter p and the in-out parameter q control,
  step by step?
- Which setting is "BFS-like" and which is "DFS-like", and which notion
  of similarity does each favor (structural equivalence vs homophily)?
- Why does p=q=1 reduce exactly to DeepWalk's uniform walk?

Practical / Hands-On
- How do I generate a walk corpus with BiasedRandomWalker and train
  SkipGramTrainer on it?
- What happens when I start a walk at an isolated node?
- What if my graph is triangle-free (the walker's previous node shares
  no neighbors with the current one)?
- What happens when window >= walk_length, and how is it clamped?
- How do I reproduce every number in this module? (Fixed seeds listed.)

Mathematical
- What are the three transition weights alpha(t, x | v) = 1/p, 1, 1/q and
  when does each apply?
- Why is the first step from the start node uniform?
- Why does the skip-gram start at loss ~ln(|V|) and what does the loss
  level say about walk entropy?
- Why does the BFS-ish setting reach a LOWER skip-gram loss than the
  DFS-ish one on the same graph?

Debugging & Failure Modes
- p <= 0 or q <= 0: what raises, and where (pydantic ValidationError)?
- Empty graph, or a graph with nodes but no edges: what happens?
- A walk that hits a dead end: what does the walker return?
- Why are my structurally-equivalent pairs not positively similar?
  (the twins advantage lesson)

Evaluation
- How is the DeepWalk-equivalence claim checked statistically?
- Why evaluate with a fixed classification split across embedding seeds?
- What does the twins "advantage" metric (corresponding minus random
  cross-pairs) capture that raw cosine does not?

4. Assumptions
--------------
Environment (verified in this sandbox): Python 3.12.16; numpy 2.1.3;
pandas 2.2.3; scipy 1.14.1; scikit-learn 1.5.2; matplotlib 3.9.2;
networkx 3.6.1; pydantic 2.12.5. torch / torch_geometric are NOT
installed; the optional comparison is behind a try/except ImportError
guard that prints an informational message and continues (the absent
path is the one exercised here).

Data format: adjacency is a dict mapping int node id -> sorted list of
int neighbor ids (we treat graphs as UNWEIGHTED for walking — the walk
bias comes from p and q, not from edge weights; this differs from module
07, where LINE consumed the karate tie-strength weights directly, and
we state the contrast rather than guess). Node ids need not be
contiguous but must be keys in the adjacency dict.

Determinism: main() calls set_global_seed(42); every stochastic object
takes its own seed and uses numpy.random.default_rng. Fixed seed
offsets used below (and printed at run time): karate classification
embedding seeds 100*s + 7 for s in {0,1,2}; twins experiment seeds
200*s + 11; link prediction seeds 77 + s; DeepWalk-equivalence walker
seed 42 (corpus 10 walks per node, length 10) versus a plain uniform
walker also seeded 42; first-step check 3000 trials seeded 7 on both
sides; Exercise 1 grid seed 31; traced walks in Figure 1 seed 13.

Interpretation choices for ambiguous parts of the card (stated, never
silently guessed):
- p/q direction follows the PAPER (arXiv:1607.00653): with d(t,x) the
  graph distance between the previous node t and the candidate x, the
  unnormalized transition weight is alpha = 1/p if x == t (return),
  1 if d(t,x) == 1 (adjacent to where we came from), 1/q if d(t,x) == 2
  (not adjacent to t, since x is always adjacent to v). Hence q > 1
  keeps the walk CLOSE to t (BFS-like, favors structural equivalence)
  and q < 1 pushes the walk OUTWARD (DFS-like, favors homophily); low p
  additionally favors immediate returns (also local/BFS-ish). NOTE: the
  module brief's parenthetical summary swaps the structural/homophily
  labels relative to the paper; the brief also says to follow the
  paper's definitions, so we adopt the paper's mapping and report the
  measurements as they come.
- "Structurally equivalent" on the twins graph is measured as the
  ADVANTAGE: mean cosine similarity of corresponding pairs MINUS mean
  cosine of random non-corresponding cross-community pairs. Absolute
  cosines are dominated by a community axis (the two cliques end up
  strongly separated under BFS-ish walks and merged under DFS-ish
  ones), so the advantage — not raw similarity — is the structural
  signal; we report both.
- The first step from the start node is uniform over its neighbors
  (there is no previous node yet, so alpha is undefined); the official
  node2vec implementation does the same.
- A walk stops early at a dead end (no further neighbors) and returns
  the partial path; a start node with no neighbors yields a length-1
  walk [start] (documented, not an error).
- If window >= walk_length, the effective window is clamped to
  walk_length - 1 with a printed warning (a length-L walk has at most
  L-1 context offsets on either side).
- Skip-gram uses the FULL softmax over the vocabulary (module-06
  design): with 34-13-node vocabularies the exact softmax is cheap, and
  negative sampling is deliberately left to module 07. Initial loss is
  therefore ~ln(|V|). The vertex representation is the INPUT matrix W;
  the output/context matrix is auxiliary (module 06's convention).
- Karate classification uses one fixed stratified split
  (test_size=0.4, random_state=12345); the three seeds vary only the
  walk generation and embedding training. Majority baseline 0.5.
- The twins "BFS-ish"/"DFS-ish" settings are (p=0.25, q=4) and
  (p=4, q=0.25): the first is doubly local (low return threshold AND
  high in-out penalty), the second doubly outward. The karate sweep
  also includes (p=1, q=1) (DeepWalk) and (p=0.25, q=0.25) (return-heavy
  mixed setting suggested by the brief).
- Self-loops are dropped from adjacency lists with a warning (a walker
  that may stay put would distort the d(t,x) cases).

5. Source Datasets
------------------
- Zachary's karate club (primary dataset). Loaded with
  networkx.karate_club_graph() (bundled with NetworkX, BSD-3 licensed
  package). Origin: W. W. Zachary, "An Information Flow Model for
  Conflict and Fission in Small Groups", Journal of Anthropological
  Research 33, 452-473 (1977). 34 nodes, 78 edges, node attribute
  "club" in {"Mr. Hi", "Officer"} (17 + 17). The graph also ships an
  edge "weight" attribute (tie strength 1-7) which this module IGNORES
  for walking (module 07 uses it for LINE's weighted objective — the
  two modules' treatments differ on purpose and both are documented).
- Twins graph (synthetic, generated in-file by make_twins_graph()):
  9 nodes. Clique A on nodes {0,1,2,3} (all 6 edges), clique B on
  nodes {4,5,6,7} (all 6 edges), and a single bridge node 8 with edges
  (0,8) and (8,4). Corresponding (structurally identical) pairs:
  (0,4), (1,5), (2,6), (3,7) — clique members at the same position,
  and (8,8) trivially (the bridge is self-corresponding). Peripheral
  corresponding pairs are 4 hops apart (e.g. 1-0-8-4-5). Schema: undirected
  unweighted edge list; node roles documented in the generator.
- Path graph P10 for the triangle-free edge case: nx.path_graph(10)
  (NetworkX built-in generator; a chain 0-1-...-9 with no triangles).
- ELI5 toy graph (in-file): 5 nodes, edges (0,1), (1,2), (2,3), (3,0),
  (0,4), (1,4) — a square plus a triangle sharing edge (0,1), chosen so
  all three transition-weight cases (return, d=1, d=2) appear at one
  junction.
No external downloads; no fabricated names, URLs, or licenses.

6. Working Code Map
-------------------
Below the docstring:
- set_global_seed(seed): seeds random and numpy globally.
- Term / Glossary (pydantic): jargon registry with print_glossary() and
  lookup().
- Node2VecConfig (pydantic): p, q, walk_length, walks_per_node, window,
  dim, epochs, lr, seed, all range-validated (p > 0, q > 0,
  walk_length >= 2, walks_per_node >= 1, window >= 1, dim >= 2,
  epochs >= 1, 0 < lr < 1).
- build_adjacency(G): networkx graph -> {node: sorted neighbor list},
  dropping self-loops with a warning.
- BiasedRandomWalker (dataclass): memoized second-order transition
  tables keyed by (previous, current); walk(start, length);
  walk_corpus(walks_per_node, walk_length). Validates graph contents,
  start ids, p and q.
- SkipGramTrainer (dataclass): numpy skip-gram with FULL softmax
  (module-06 design, self-contained here); train(corpus, epochs, window)
  records per-epoch mean loss.
- train_node2vec(config, adjacency): DRY driver — clamps the window
  (with warning), generates the corpus, trains, and returns embeddings,
  loss history, the walker, and the effective window.
- uniform_walk_corpus(adjacency, ...): a plain first-order uniform
  walker used ONLY by the DeepWalk-equivalence check.
- deepwalk_equivalence_check(): exact uniformity of p=q=1 transition
  tables + statistical visit-count and first-step checks.
- evaluate_classification(emb, labels): fixed-split logistic-regression
  accuracy (DRY, used by experiments and exercises).
- karate_classification_experiment(): 4 (p, q) settings x 3 seeds.
- make_twins_graph() / twins_experiment(): the structural-equivalence
  task (advantage per seed for BFS-ish vs DFS-ish).
- demonstrate_edge_cases(): 16 wrapped cases.
- eli5_walkthrough(): 5-node toy narration.
- make_walks_figure / make_loss_figure / make_embeddings_figure /
  make_twins_figure: the four module figures (dpi=150).
- Exercise1Solution / Exercise2Solution / Exercise3Solution: runnable
  solutions (DataFrames; Exercise 1 also plots a heatmap).
- optional_pyg_comparison(): guarded torch_geometric.nn.Node2Vec
  comparison (prints info and returns when absent).
- main(): driver ending in the SELF-CHECK block.

7. ELI5 Code Walkthrough
------------------------
eli5_walkthrough() uses a 5-node toy (a square 0-1-2-3 plus a triangle
0-1-4) and narrates, one print per step, as if speaking to a
five-year-old: (a) it prints the graph and stands "at" node 0 having
just come from node 1; (b) it prints the three transition weights for
every candidate next node — RETURN gets weight 1/p, a node that also
touches where we came from gets weight 1, and a brand-new node gets
weight 1/q — and shows the normalized hop probabilities for a BFS-ish
setting (p=0.25, q=4: run straight back 76% of the time) versus a
DFS-ish setting (p=4, q=0.25: march outward to the new node 76% of the
time); (c) it takes a real 6-step walk with each setting (same seed)
and prints the two diaries — the BFS-ish one dithers locally, the
DFS-ish one streaks across the square; (d) it narrates skip-gram
learning for center 0 predicting context 1: prints p(1|0) before (about
1/5 = 0.200, since a fresh model guesses uniformly), after ONE real
SkipGramTrainer update (a barely visible nudge at four decimals), and
after 51 updates (clearly raised — repeated co-occurrence is what a
whole corpus provides). All numbers come from the real classes.

8. Visualization
----------------
Files saved to the CURRENT working directory at dpi=150:
- fig_08_n2v_walks.png — INPUT/PROCESSING. Karate club with one traced
  8-step walk per panel: left panel BFS-ish (p=0.25, q=4) — the walk
  lingers near its start; right panel DFS-ish (p=4, q=0.25) — the walk
  streaks outward. Arrows show the step order; the start node is
  enlarged; identical layout in both panels for comparison.
- fig_08_n2v_loss.png — PROCESSING. Per-epoch skip-gram loss for all
  four settings. Measured levels differ by walk bias: BFS-ish reaches
  the lowest loss (2.208 -> 2.136; local contexts are predictable),
  return-heavy next (2.787 -> 2.745), DeepWalk (2.829 -> 2.790), and
  DFS-ish the highest (3.004 -> 2.978; wandering contexts are high
  entropy).
- fig_08_n2v_embeddings.png — OUTCOME. Three PCA panels of the 16-dim
  embeddings (DeepWalk, BFS-ish, DFS-ish), one point per karate node,
  colored/markered by club; the two clubs form separated clouds in all
  three (measured accuracies 0.98 / 0.93 / 0.83).
- fig_08_n2v_twins.png — INPUT + OUTCOME. Left: the twins graph (two
  K4 cliques, bridge node 8, corresponding pairs annotated). Right:
  grouped bars of mean cosine similarity for corresponding pairs vs
  random cross-community pairs under BFS-ish and DFS-ish settings, with
  per-seed dots; the BFS-ish advantage is positive every seed, the
  DFS-ish advantage negative every seed (measured).
- fig_08_n2v_ex1_grid.png — Exercise 1 output. 3x3 heatmap of karate
  classification accuracy over p in {0.25, 1, 4} (rows) and q in
  {0.25, 1, 4} (columns) at a deliberately small budget, annotated
  cell by cell.

9. Expected Outcomes
--------------------
All values below were actually measured in THIS environment (Python
3.12.16, numpy 2.1.3, scikit-learn 1.5.2) with the fixed seeds in
section 4 and the shared budget (dim=16, walk_length=10,
walks_per_node=8, window=3, epochs=5, lr=0.2); they are deterministic,
so treat deviations beyond +/-0.02 on accuracies as a sign something
changed. Losses and correlations are exact.

Karate node classification (logistic regression on the 16-dim input
embeddings, fixed stratified split test_size=0.4, random_state=12345,
majority baseline 0.500; accuracy per embedding seed, mean over 3):
- DeepWalk (p=1, q=1): [0.929, 1.000, 1.000], mean 0.976.
- BFS-ish (p=0.25, q=4): [0.929, 1.000, 0.857], mean 0.929.
- DFS-ish (p=4, q=0.25): [0.857, 0.929, 0.714], mean 0.833.
- Return-heavy (p=0.25, q=0.25): [0.857, 0.857, 0.857], mean 0.857.
Every setting and every seed clears the 0.5 baseline; the spread
between settings (0.83-0.98) is one-to-two test nodes at this scale —
the honest reading is "karate homophily is easy; the p/q tradeoff
shows up in the structural task", which is what the twins experiment
isolates.

Skip-gram loss (first epoch -> final epoch, per setting): DeepWalk
2.829 -> 2.790; BFS-ish 2.208 -> 2.136; DFS-ish 3.004 -> 2.978;
return-heavy 2.787 -> 2.745. All strictly decrease. The BFS-ish level
is lowest because staying local makes contexts predictable (this is the
walk-entropy interpretation, and the module measures it rather than
asserting it).

Twins structural-equivalence experiment (3 seeds; advantage = mean
cosine of corresponding pairs minus mean cosine of random
cross-community pairs):
- BFS-ish (0.25, 4): cos(corresponding) [-0.842, -0.625, -0.572],
  cos(cross) [-0.901, -0.708, -0.664], advantage [+0.060, +0.082,
  +0.092] — positive for every seed.
- DFS-ish (4, 0.25): cos(corresponding) [+0.035, +0.104, -0.374],
  cos(cross) [+0.062, +0.108, -0.327], advantage [-0.027, -0.004,
  -0.047] — negative for every seed.
Reading (as measured): BFS-ish walks keep the two cliques strongly
separated (large negative cross cosines) while consistently ranking the
structurally identical pairs as the closest cross-community pairs;
DFS-ish walks merge the two cliques (cosines near zero or positive, and
cross pairs slightly CLOSER than corresponding ones) — the community
signal overwrites the structural one. This matches the paper's
BFS -> structural equivalence / DFS -> homophily mapping.

DeepWalk equivalence (p=q=1): every memoized transition table is
EXACTLY uniform (156 (t, v) tables checked); visit-count correlation
between the biased walker (p=q=1) and a plain uniform walker over 10
walks per node x length 10, both seeded 42, measured 0.9888;
first-step distributions from node 0 over 3000 trials (seed 7 both
sides) correlate at 1.0000 with max absolute deviation from the
uniform 1/16 measured 0.0088.

Link prediction (Exercise 3, DeepWalk setting, the same hide-16-edges
protocol as module 07, seeds 77+s): AUC per seed [0.578, 0.621, 0.598],
mean 0.599 — above random for every seed but below module 07's measured
LINE numbers on the same split (first-order 0.702, second-order 0.759,
concat 0.708, measured by 07_line.py in this environment); the printed
comparison is qualitative and we do not claim a controlled benchmark
(the training budgets differ).

Exercise 1 grid (small budget: walks_per_node=6, walk_length=8,
epochs=2, seed 31): accuracies (rows p in {0.25, 1, 4}, columns q in
{0.25, 1, 4}):
  [[0.786, 0.786, 0.857], [0.786, 0.929, 0.857], [0.786, 0.929, 1.000]]
All nine cells clear the 0.5 baseline (min 0.786). With two epochs of
training the grid is noisy on purpose — the exercise is about running
the sweep and noticing how sensitive small-budget results are, not
about crowning a winner.

Exercise 2 memoization (measured): a 136-walk corpus touches 155
distinct (t, v) pairs; the from-scratch memoized function reproduces
the walker's tables exactly (0 missing keys); 20,000 lookups take
4.2 ms memoized versus 349.3 ms recomputed — an 82.8x speedup.

Total runtime of main(): about 15-20 seconds on this machine (measured
17.0 s).

10. Exercises
-------------
Exercise 1 — Sweep the (p, q) grid. Run the karate classification task
for all 9 combinations p in {0.25, 1, 4} x q in {0.25, 1, 4} at a small
budget (walks_per_node=6, walk_length=8, epochs=2) and plot the accuracy
heatmap. HINT: iterate the 9 configs from one base Node2VecConfig with
model_copy(update={...}); keep the budget small so the sweep stays fast,
and remember one test node is worth 0.071 accuracy at this split size —
do not over-read single-cell differences.
Exercise 2 — Memoize the transition probabilities yourself. Write a
standalone function that returns the transition probability vector for a
(previous, current) pair, caching results in a dict keyed by the pair,
and verify it matches BiasedRandomWalker's internal tables exactly.
HINT: dict keyed by (t, v); reuse np.isin(candidate_neighbors,
adjacency[t]) for the d(t,x)==1 case; time repeated lookups against
recomputation to see the speedup.
Exercise 3 — Link prediction with node2vec, compared with LINE. Hide 16
karate edges (fixed split, the same protocol as module 07), train
node2vec on the remaining graph, score held-out edges and sampled
non-edges with sigmoid of the embedding dot product, and compare the
AUC qualitatively with the LINE numbers printed by 07_line.py. HINT:
sigmoid on embedding dot products; embeddings = the skip-gram input
matrix W; report what you measure — the methods' training budgets
differ, so treat the comparison as qualitative.

Solutions live in the EXERCISE SOLUTIONS section of the code
(Exercise1Solution, Exercise2Solution, Exercise3Solution dataclasses).
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import networkx as nx
from pydantic import BaseModel, Field, field_validator
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import matplotlib

# Headless-safe backend: this sandbox has no DISPLAY, so matplotlib must use
# the non-interactive "Agg" renderer BEFORE pyplot is imported, unless the
# user explicitly set MPLBACKEND.
if not os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def show_figure() -> None:
    """Call plt.show() ONLY when the backend is interactive (never on Agg)."""
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


def set_global_seed(seed: int = 42) -> None:
    """Seed Python's random and numpy's legacy global RNG. Every stochastic
    class also takes its own explicit seed (numpy.random.default_rng),
    which is what makes section 9 exactly reproducible."""
    random.seed(seed)
    np.random.seed(seed)


def section(title: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def _warn(msg: str) -> None:
    print(f"  [warn] {msg}")


def cosine(A: np.ndarray, a: int, b: int) -> float:
    x, y = A[a], A[b]
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


# ---------------------------------------------------------------------------
# Glossary (pydantic)
# ---------------------------------------------------------------------------

class Term(BaseModel):
    name: str
    eli5: str
    formal_definition: str
    everyday_example: str


class Glossary(BaseModel):
    terms: list[Term]

    def print_glossary(self) -> None:
        print("Glossary (jargon used in this module)")
        print("-" * 78)
        for t in self.terms:
            print(f"* {t.name}")
            print(f"    ELI5:     {t.eli5}")
            print(f"    Formal:   {t.formal_definition}")
            print(f"    Example:  {t.everyday_example}")

    def lookup(self, name: str) -> Term:
        needle = name.strip().lower()
        for t in self.terms:
            if needle in t.name.lower():
                return t
        raise KeyError(f"glossary has no term matching {name!r}")


def build_glossary() -> Glossary:
    return Glossary(terms=[
        Term(
            name="random walk",
            eli5="A trip around the graph where each hop picks a random "
                 "neighbor.",
            formal_definition="A Markov chain on the graph's nodes whose "
                              "states are visited nodes; walk-based "
                              "embeddings turn sampled walks into 'sentences' "
                              "for a language model.",
            everyday_example="Wandering a city turning at random at every "
                             "intersection, and writing down every street "
                             "you pass."),
        Term(
            name="second-order random walk",
            eli5="A walk that remembers where it JUST came from and lets "
                 "that influence the next step.",
            formal_definition="A walk whose next-node distribution conditions "
                              "on both the current node v and the previous "
                              "node t: P(x | t, v), not just P(x | v).",
            everyday_example="A tourist who avoids immediately retracing "
                             "their steps — or who loves to."),
        Term(
            name="return parameter (p)",
            eli5="The dial controlling how much the walk wants to run "
                 "straight back to where it came from.",
            formal_definition="alpha(t, x=t | v) = 1/p: small p makes "
                              "immediate returns likely (local, BFS-ish "
                              "behavior); large p discourages them.",
            everyday_example="The 'go back for the umbrella' instinct — p "
                             "is how strong that instinct is."),
        Term(
            name="in-out parameter (q)",
            eli5="The dial controlling whether the walk prefers NEW "
                 "territory or familiar territory.",
            formal_definition="alpha(t, x | v) = 1/q when x is adjacent to v "
                              "but NOT to t (d(t,x)=2): q > 1 keeps the walk "
                              "near t (BFS-ish, structural); q < 1 pushes it "
                              "outward (DFS-ish, homophily).",
            everyday_example="At a fork, q decides between the street you "
                             "know (small q drags you onward and outward)."),
        Term(
            name="BFS / DFS (breadth-/depth-first)",
            eli5="BFS circles the block; DFS hikes across town.",
            formal_definition="Two exploration strategies: BFS enumerates the "
                              "immediate neighborhood (captures structural "
                              "equivalence), DFS ventures far (captures "
                              "homophily); p and q interpolate node2vec "
                              "between them.",
            everyday_example="Circling your hotel vs hiking to the far side "
                             "of the city."),
        Term(
            name="structural equivalence",
            eli5="Two nodes are 'twins' if their local wiring is identical, "
                 "even if they are far apart.",
            formal_definition="Nodes u, w are structurally equivalent when "
                              "they have identical/similar neighborhoods; in "
                              "embedding terms, similarity of local-context "
                              "distributions rather than community "
                              "membership.",
            everyday_example="Two school cooks in different cities: same "
                             "role, same routine, never met."),
        Term(
            name="homophily",
            eli5="Birds of a feather: connected or nearby nodes belong to "
                 "the same group.",
            formal_definition="The tendency of links to connect similar "
                              "nodes; in embedding terms, proximity within "
                              "the same dense region/community.",
            everyday_example="One lunch table for the chess club, another "
                             "for the football team."),
        Term(
            name="skip-gram",
            eli5="Learn a word by the company it keeps — here, learn a node "
                 "by the nodes it appears next to in walks.",
            formal_definition="A word2vec objective: for each (center, "
                              "context) pair maximize log softmax over the "
                              "vocabulary of the context's score given the "
                              "center's input vector; trained by SGD.",
            everyday_example="Guessing a puzzle word from the words around "
                             "the blank."),
        Term(
            name="softmax",
            eli5="Turns a list of scores into a fair list of probabilities "
                 "that sum to one.",
            formal_definition="softmax(s)_j = exp(s_j) / sum_k exp(s_k); the "
                              "skip-gram predicts its context with a softmax "
                              "over the whole vocabulary, so its initial loss "
                              "is ln(|V|) when scores are ~0.",
            everyday_example="Cutting a pie so everyone gets a slice "
                             "proportional to their score."),
        Term(
            name="window (context size)",
            eli5="How far left and right in the walk sentence the learner "
                 "looks for context words.",
            formal_definition="For a center at walk position i, the contexts "
                              "are positions i-window .. i+window excluding "
                              "i (clipped at the walk ends; clamped to "
                              "walk_length - 1).",
            everyday_example="Reading two words to each side of the blank, "
                             "not the whole sentence."),
        Term(
            name="corpus",
            eli5="The pile of walk sentences the learner reads.",
            formal_definition="A list of walks (node-id sequences), "
                              "walks_per_node walks starting from every node, "
                              "each of length walk_length (shorter at dead "
                              "ends).",
            everyday_example="A stack of tour diaries."),
        Term(
            name="transition probability",
            eli5="The chance the walk hops to each candidate next node.",
            formal_definition="The normalized alpha weights over the current "
                              "node's neighbors: P(x | t, v) = alpha(t, x | "
                              "v) / sum over neighbors of alpha.",
            everyday_example="The pie-chart of where you go next."),
        Term(
            name="memoization",
            eli5="Computing something once and writing the answer on a "
                 "sticky note instead of recomputing.",
            formal_definition="Caching function results keyed by their "
                              "arguments (here a dict keyed by the (previous, "
                              "current) pair), trading memory for speed.",
            everyday_example="Keeping the multiplication table on your desk "
                             "instead of re-deriving 7x8 each time."),
        Term(
            name="cosine similarity",
            eli5="Do two lists of numbers point the same way? 1 = same "
                 "direction, 0 = unrelated, -1 = opposite.",
            formal_definition="cos(a, b) = a.b / (||a|| ||b||); the standard "
                              "similarity for comparing embeddings in the "
                              "twins experiment.",
            everyday_example="Compass bearings: two hikers heading the same "
                             "compass direction."),
        Term(
            name="DeepWalk",
            eli5="node2vec's older cousin: plain uniform walks, no steering "
                 "dials.",
            formal_definition="Perozzi et al. 2014: truncated uniform random "
                              "walks + skip-gram; node2vec with p=q=1 is "
                              "exactly DeepWalk, which this module verifies "
                              "mechanically.",
            everyday_example="The tourist who flips a fair coin at every "
                             "corner."),
    ])


# ---------------------------------------------------------------------------
# Config (pydantic)
# ---------------------------------------------------------------------------

class Node2VecConfig(BaseModel):
    """All hyperparameters for one node2vec training run."""
    p: float = Field(default=1.0, description="return parameter")
    q: float = Field(default=1.0, description="in-out parameter")
    walk_length: int = Field(default=10, description="nodes per walk (>= 2)")
    walks_per_node: int = Field(default=8,
                                description="walks started from each node")
    window: int = Field(default=3, description="skip-gram context window")
    dim: int = Field(default=16, description="embedding dimension")
    epochs: int = Field(default=5, description="passes over the corpus")
    lr: float = Field(default=0.2, description="skip-gram learning rate")
    seed: int = Field(default=42, description="RNG seed")

    @field_validator("p", "q")
    @classmethod
    def _pq_positive(cls, v: float) -> float:
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"p/q must be finite and > 0, got {v}")
        return v

    @field_validator("walk_length")
    @classmethod
    def _walk_length_ok(cls, v: int) -> int:
        if v < 2:
            raise ValueError(f"walk_length must be >= 2 (a walk needs at "
                             f"least a start and one hop), got {v}")
        return v

    @field_validator("walks_per_node", "window", "epochs")
    @classmethod
    def _positive_ints(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"walks_per_node/window/epochs must be >= 1, "
                             f"got {v}")
        return v

    @field_validator("dim")
    @classmethod
    def _dim_ok(cls, v: int) -> int:
        if v < 2:
            raise ValueError(f"dim must be >= 2, got {v}")
        return v

    @field_validator("lr")
    @classmethod
    def _lr_ok(cls, v: float) -> float:
        if not np.isfinite(v) or not (0.0 < v < 1.0):
            raise ValueError(f"lr must be in the open interval (0, 1), got "
                             f"{v}")
        return v

    @field_validator("seed")
    @classmethod
    def _seed_ok(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"seed must be >= 0, got {v}")
        return v


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------

def build_adjacency(G: nx.Graph) -> dict:
    """networkx graph -> {node: sorted int neighbor list}; drops self-loops
    with a warning (a walker that may stay put would distort the d(t,x)
    weight cases)."""
    adj: dict = {}
    n_self_loops = 0
    for node in G.nodes():
        nbrs = []
        for nb in G.neighbors(node):
            if nb == node:
                n_self_loops += 1
                continue
            nbrs.append(int(nb))
        adj[int(node)] = sorted(nbrs)
    if n_self_loops:
        _warn(f"dropped {n_self_loops} self-loop adjacency entries: a walker "
              f"that may stay put would break the d(t,x) weight cases")
    return adj


def make_twins_graph():
    """Synthetic twins graph: clique A = {0,1,2,3}, clique B = {4,5,6,7},
    bridge node 8 with edges (0,8) and (8,4). Corresponding (structurally
    identical) cross pairs: (0,4), (1,5), (2,6), (3,7). Returns
    (networkx graph, adjacency dict, corresponding pairs, cross pairs)."""
    edges = []
    for a in range(4):
        for b in range(a + 1, 4):
            edges.append((a, b))
            edges.append((4 + a, 4 + b))
    edges += [(0, 8), (8, 4)]
    G = nx.Graph()
    G.add_nodes_from(range(9))
    G.add_edges_from(edges)
    adj = build_adjacency(G)
    corr_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
    cross_pairs = [(a, b) for a in range(4) for b in range(4, 8)
                   if (a, b) not in corr_pairs]
    return G, adj, corr_pairs, cross_pairs


# ---------------------------------------------------------------------------
# BiasedRandomWalker: the second-order walk with memoized transitions
# ---------------------------------------------------------------------------

@dataclass
class BiasedRandomWalker:
    """Second-order biased random walker (the heart of node2vec).

    At a step that arrived at v from t, the next node x is drawn from
    v's neighbors with weights (paper Eq. 2, before normalization):
        alpha(t, x | v) = 1/p   if x == t            (return)
                          1     if d(t, x) == 1      (adjacent to t)
                          1/q   if d(t, x) == 2      (not adjacent to t;
                                                       x is adjacent to v)
    Since every candidate x is a neighbor of v, d(t,x) is at most 2, and
    all weights are strictly positive — the normalized probabilities are
    always well-defined (no division by zero, even on triangle-free
    graphs where the d=2 case is the only option besides returning).

    Transition tables are memoized per (t, v) pair — Exercise 2 rebuilds
    this caching from scratch and verifies it. The first hop from the
    start node is uniform (there is no previous node yet).
    """
    adjacency: dict = field(default_factory=lambda: build_adjacency(
        nx.path_graph(4)))
    p: float = 1.0
    q: float = 1.0
    seed: int = 42

    rng: np.random.Generator = field(init=False)
    _memo: dict = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        if not np.isfinite(self.p) or self.p <= 0:
            raise ValueError(f"p must be finite and > 0, got {self.p}")
        if not np.isfinite(self.q) or self.q <= 0:
            raise ValueError(f"q must be finite and > 0, got {self.q}")
        if not isinstance(self.adjacency, dict):
            raise TypeError(f"adjacency must be a dict node -> neighbor "
                            f"list, got {type(self.adjacency).__name__}")
        if len(self.adjacency) == 0:
            raise ValueError("empty graph: adjacency has no nodes; a walker "
                             "needs at least one node")
        for node, nbrs in self.adjacency.items():
            if not isinstance(node, (int, np.integer)):
                raise TypeError(f"node ids must be int, got "
                                f"{type(node).__name__}: {node!r}")
            try:
                nbr_arr = np.asarray(sorted(set(int(x) for x in nbrs)),
                                     dtype=int)
            except TypeError:
                raise TypeError(f"adjacency[{node!r}] must be a collection "
                                f"of int node ids, got {nbrs!r}")
            for nb in nbr_arr:
                if int(nb) not in self.adjacency:
                    raise ValueError(
                        f"adjacency[{node!r}] lists {int(nb)!r} as a "
                        f"neighbor, but that id is not a node key — the "
                        f"adjacency is inconsistent")
            self.adjacency[int(node)] = [int(x) for x in nbr_arr]
        self.rng = np.random.default_rng(self.seed)

    # -- transition tables (memoized) --------------------------------------
    def transition_options(self, t: int, v: int):
        """(neighbor ids, normalized probabilities) for the hop v -> x,
        given the walk arrived at v from t. Memoized per (t, v)."""
        key = (t, v)
        cached = self._memo.get(key)
        if cached is not None:
            return cached
        nbrs = np.asarray(self.adjacency[v], dtype=int)
        nbrs_of_t = np.asarray(self.adjacency[t], dtype=int)
        # Case weights: return (x == t): 1/p; adjacent to t: 1; else: 1/q.
        # np.isin implements the d(t, x) == 1 test among v's neighbors.
        weights = np.where(
            nbrs == t, 1.0 / self.p,
            np.where(np.isin(nbrs, nbrs_of_t), 1.0, 1.0 / self.q))
        probs = weights / weights.sum()   # always > 0: every case is > 0
        self._memo[key] = (nbrs, probs)
        return nbrs, probs

    # -- walking -------------------------------------------------------------
    def walk(self, start, length: int) -> list:
        """One walk from `start` of at most `length` nodes. An isolated
        start yields the length-1 walk [start]; a dead end ends the walk
        early (documented behavior, not an error)."""
        if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
            raise TypeError(f"start must be an integer node id, got "
                            f"{type(start).__name__}: {start!r}")
        start = int(start)
        if start not in self.adjacency:
            raise ValueError(f"unknown start node {start!r}: not a key of "
                             f"the adjacency dict")
        if not isinstance(length, int) or length < 1:
            raise ValueError(f"length must be an int >= 1, got {length!r}")
        path = [start]
        nbrs = self.adjacency[start]
        if len(nbrs) == 0:
            return path                     # isolated start: length-1 walk
        # First hop: uniform over the start's neighbors (no previous node).
        cur = int(self.rng.choice(nbrs))
        path.append(cur)
        prev = start
        while len(path) < length:
            if len(self.adjacency[cur]) == 0:
                break                       # dead end: stop early
            options, probs = self.transition_options(prev, cur)
            nxt = int(self.rng.choice(options, p=probs))
            path.append(nxt)
            prev, cur = cur, nxt
        return path

    def walk_corpus(self, walks_per_node: int, walk_length: int) -> list:
        """walks_per_node walks from EVERY node (shuffled node order), each
        of at most walk_length nodes — the DeepWalk/node2vec corpus."""
        corpus = []
        keys = list(self.adjacency.keys())
        for _ in range(walks_per_node):
            order = list(keys)
            self.rng.shuffle(order)
            for s in order:
                corpus.append(self.walk(s, walk_length))
        return corpus

    def isolated_nodes(self) -> list:
        return [n for n, nbrs in self.adjacency.items() if len(nbrs) == 0]


def uniform_walk_corpus(adjacency: dict, walks_per_node: int,
                        walk_length: int, seed: int) -> list:
    """A PLAIN first-order uniform walker (the DeepWalk baseline) used only
    by the equivalence check: next node = uniform over the current node's
    neighbors, no memory of the previous node."""
    rng = np.random.default_rng(seed)
    corpus = []
    keys = list(adjacency.keys())
    for _ in range(walks_per_node):
        order = list(keys)
        rng.shuffle(order)
        for s in order:
            path = [s]
            nbrs = adjacency[s]
            if len(nbrs) == 0:
                corpus.append(path)
                continue
            cur = int(rng.choice(nbrs))
            path.append(cur)
            while len(path) < walk_length:
                nbrs = adjacency[cur]
                if len(nbrs) == 0:
                    break
                cur = int(rng.choice(nbrs))
                path.append(cur)
            corpus.append(path)
    return corpus


# ---------------------------------------------------------------------------
# SkipGramTrainer: full softmax, module-06 design, self-contained
# ---------------------------------------------------------------------------

@dataclass
class SkipGramTrainer:
    """Numpy skip-gram with FULL softmax over the vocabulary.

    Same design as module 06 (kept self-contained here per the series
    rules): input matrix W (the vertex representation) and output/context
    matrix C, classic per-pair SGD, exact softmax — with 34-node
    vocabularies this is cheap and exact, and negative sampling is
    deliberately left to module 07 (LINE).
    """
    n_vocab: int = 34
    dim: int = 16
    lr: float = 0.2
    seed: int = 43
    init_scale: float = 0.01

    W: np.ndarray = field(init=False)
    C: np.ndarray = field(init=False)
    loss_history: list = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.n_vocab < 1:
            raise ValueError(f"n_vocab must be >= 1, got {self.n_vocab}")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0.0, self.init_scale, (self.n_vocab, self.dim))
        self.C = rng.normal(0.0, self.init_scale, (self.n_vocab, self.dim))

    def pair_step(self, center: int, context: int) -> float:
        """One classic SGD update for a (center, context) pair with full
        softmax; returns -log p(context | center) BEFORE the update."""
        h = self.W[center].copy()
        scores = self.C @ h
        scores -= scores.max()              # numerical stability
        exp = np.exp(scores)
        probs = exp / exp.sum()
        loss = -float(np.log(probs[context] + 1e-12))
        grad = probs.copy()                 # d loss / d scores
        grad[context] -= 1.0
        self.W[center] -= self.lr * (grad @ self.C)
        self.C -= self.lr * np.outer(grad, h)
        return loss

    def train(self, corpus: list, epochs: int, window: int) -> list:
        """Train over the corpus for `epochs` passes; records per-epoch
        mean per-pair loss. Raises ValueError if the corpus contains no
        (center, context) pairs at all (e.g., a graph with no edges)."""
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        n_pairs = sum(max(0, min(i, window) + min(len(w) - 1 - i, window))
                      for w in corpus for i in range(len(w)))
        if n_pairs == 0:
            raise ValueError(
                "corpus contains no (center, context) pairs — every walk has "
                "length 1, which happens when the graph has no edges")
        self.loss_history = []
        for _ in range(epochs):
            total, count = 0.0, 0
            for w in corpus:
                L = len(w)
                for i in range(L):
                    lo = max(0, i - window)
                    hi = min(L, i + window + 1)
                    for j in list(range(lo, i)) + list(range(i + 1, hi)):
                        total += self.pair_step(w[i], w[j])
                        count += 1
            self.loss_history.append(total / max(count, 1))
        return self.loss_history

    @property
    def embeddings(self) -> np.ndarray:
        """The vertex representation: the input matrix W (module-06
        convention; the output/context matrix is auxiliary)."""
        return self.W


def train_node2vec(config: Node2VecConfig, adjacency: dict) -> dict:
    """DRY driver: clamp the window (warn), generate the walk corpus,
    train the skip-gram, and return everything the experiments need."""
    effective_window = config.window
    if effective_window > config.walk_length - 1:
        effective_window = config.walk_length - 1
        _warn(f"window={config.window} >= walk_length={config.walk_length}: "
              f"clamped to {effective_window} (a length-L walk has at most "
              f"L-1 context offsets per side)")
    walker = BiasedRandomWalker(adjacency=adjacency, p=config.p, q=config.q,
                                seed=config.seed)
    corpus = walker.walk_corpus(config.walks_per_node, config.walk_length)
    sg = SkipGramTrainer(n_vocab=len(adjacency), dim=config.dim,
                         lr=config.lr, seed=config.seed + 1)
    sg.train(corpus, config.epochs, effective_window)
    return {"embeddings": sg.embeddings, "loss_history": sg.loss_history,
            "walker": walker, "effective_window": effective_window,
            "corpus": corpus, "config": config}


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_classification(emb: np.ndarray, labels: np.ndarray,
                            split_random_state: int = 12345) -> float:
    """Logistic-regression accuracy on ONE fixed stratified split
    (test_size=0.4) — the split is fixed so only the embedding varies
    across seeds."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        emb, labels, test_size=0.4, random_state=split_random_state,
        stratify=labels)
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(X_tr, y_tr)
    return float(clf.score(X_te, y_te))


def karate_classification_experiment(G: nx.Graph, base_config: Node2VecConfig,
                                     verbose: bool = True) -> dict:
    """Happy path (a): karate homophily under four (p, q) settings, three
    embedding seeds each, one fixed classification split."""
    adj = build_adjacency(G)
    labels = np.array([1 if G.nodes[i]["club"] == "Officer" else 0
                       for i in G.nodes()])
    settings = [("DeepWalk (p=1, q=1)", 1.0, 1.0),
                ("BFS-ish (p=0.25, q=4)", 0.25, 4.0),
                ("DFS-ish (p=4, q=0.25)", 4.0, 0.25),
                ("return-heavy (p=0.25, q=0.25)", 0.25, 0.25)]
    results = {}
    for name, p, q in settings:
        cfg = base_config.model_copy(update={"p": p, "q": q})
        accs, hist, emb0 = [], None, None
        for s in range(3):
            run = train_node2vec(
                cfg.model_copy(update={"seed": 100 * s + 7}), adj)
            accs.append(evaluate_classification(run["embeddings"], labels))
            if s == 0:
                hist = list(run["loss_history"])
                emb0 = run["embeddings"]
        results[name] = {"accs": accs, "loss": hist, "emb_seed0": emb0}
    if verbose:
        majority = float(np.bincount(labels).max()) / len(labels)
        print(f"  budget: dim={base_config.dim}, walk_length="
              f"{base_config.walk_length}, walks_per_node="
              f"{base_config.walks_per_node}, window={base_config.window}, "
              f"epochs={base_config.epochs}, lr={base_config.lr}")
        print(f"  majority-class baseline: {majority:.3f}")
        for name, r in results.items():
            print(f"  {name:32s}: acc per seed "
                  f"{np.round(r['accs'], 3).tolist()}  "
                  f"mean={float(np.mean(r['accs'])):.3f}  "
                  f"loss {r['loss'][0]:.3f} -> {r['loss'][-1]:.3f}")
        print("  reading: every setting clears the 0.5 baseline; differences "
              "are 1-2 test nodes at this scale. Karate homophily is\n"
              "         easy — the p/q tradeoff is isolated by the twins "
              "experiment below.")
    return results


def twins_experiment(base_config: Node2VecConfig, verbose: bool = True) -> dict:
    """Happy path (b): structural equivalence on the twins graph. For each
    setting we report mean cosine over the 4 corresponding pairs, mean
    cosine over the 12 random cross-community pairs, and the ADVANTAGE
    (corresponding minus cross) per seed."""
    G, adj, corr_pairs, cross_pairs = make_twins_graph()
    out = {}
    for name, p, q in (("BFS-ish (p=0.25, q=4)", 0.25, 4.0),
                       ("DFS-ish (p=4, q=0.25)", 4.0, 0.25)):
        rows = []
        for s in range(3):
            cfg = base_config.model_copy(
                update={"p": p, "q": q, "seed": 200 * s + 11})
            run = train_node2vec(cfg, adj)
            E = run["embeddings"]
            cs = float(np.mean([cosine(E, a, b) for a, b in corr_pairs]))
            xs = float(np.mean([cosine(E, a, b) for a, b in cross_pairs]))
            rows.append({"corr": cs, "cross": xs, "adv": cs - xs})
        out[name] = rows
    if verbose:
        print("  graph: clique A {0,1,2,3} + clique B {4,5,6,7} + bridge "
              "node 8 (edges 0-8, 8-4);")
        print("  corresponding (structurally identical) pairs: (0,4), "
              "(1,5), (2,6), (3,7) — 4 hops apart.")
        for name, rows in out.items():
            advs = [r["adv"] for r in rows]
            print(f"  {name:26s}: corr "
                  f"{np.round([r['corr'] for r in rows], 3).tolist()}  "
                  f"cross {np.round([r['cross'] for r in rows], 3).tolist()}"
                  f"  adv {np.round(advs, 3).tolist()}")
        bfs_advs = [r["adv"] for r in out["BFS-ish (p=0.25, q=4)"]]
        dfs_advs = [r["adv"] for r in out["DFS-ish (p=4, q=0.25)"]]
        print("  reading (paper mapping: BFS -> structural, DFS -> homophily):"
              " under BFS-ish walks the two cliques stay\n"
              "         strongly separated while the structurally identical "
              "pairs are consistently the CLOSEST cross-community\n"
              "         pairs (advantage positive every seed); under DFS-ish "
              "walks the cliques merge and the structural\n"
              "         resolution disappears (advantage negative every "
              "seed). Absolute cosines are dominated by the community\n"
              "         axis — the advantage, not raw similarity, is the "
              "structural signal.")
        _ = bfs_advs, dfs_advs
    return out


def deepwalk_equivalence_check(adjacency: dict, verbose: bool = True) -> dict:
    """The card's claim 'DeepWalk == node2vec with p=q=1', verified three
    ways: (1) every memoized transition table is EXACTLY uniform; (2)
    visit-count correlation between the p=q=1 walker and a plain uniform
    walker over identical corpus parameters; (3) first-step distributions
    from one start node agree with uniform."""
    walker = BiasedRandomWalker(adjacency=adjacency, p=1.0, q=1.0, seed=42)
    biased_corpus = walker.walk_corpus(10, 10)
    uniform_corpus = uniform_walk_corpus(adjacency, 10, 10, seed=42)
    counts_b = np.zeros(len(adjacency))
    counts_u = np.zeros(len(adjacency))
    id_map = {n: i for i, n in enumerate(sorted(adjacency))}
    for w in biased_corpus:
        for n in w:
            counts_b[id_map[n]] += 1
    for w in uniform_corpus:
        for n in w:
            counts_u[id_map[n]] += 1
    visit_corr = float(np.corrcoef(counts_b, counts_u)[0, 1])
    uniform_tables = all(
        np.allclose(probs, 1.0 / len(nbrs))
        for (t, v), (nbrs, probs) in walker._memo.items())

    # First-step check from node 0: 3000 trials, both seeded 7.
    start = 0
    walker2 = BiasedRandomWalker(adjacency=adjacency, p=1.0, q=1.0, seed=7)
    rng_u = np.random.default_rng(7)
    fb = {n: 0.0 for n in adjacency}
    fu = {n: 0.0 for n in adjacency}
    trials = 3000
    for _ in range(trials):
        fb[walker2.walk(start, 2)[1]] += 1
        fu[int(rng_u.choice(adjacency[start]))] += 1
    nbrs = adjacency[start]
    fbv = np.array([fb[n] for n in nbrs]) / trials
    fuv = np.array([fu[n] for n in nbrs]) / trials
    first_step_corr = float(np.corrcoef(fbv, fuv)[0, 1])
    max_dev = float(np.max(np.abs(fbv - 1.0 / len(nbrs))))
    res = {"uniform_tables": bool(uniform_tables),
           "n_tables": len(walker._memo),
           "visit_corr": visit_corr,
           "first_step_corr": first_step_corr,
           "first_step_max_dev": max_dev}
    if verbose:
        print(f"  p=q=1 transition tables exactly uniform: "
              f"{res['uniform_tables']} (checked {res['n_tables']} "
              f"memoized (t, v) tables)")
        print(f"  visit-count correlation vs plain uniform walker (10 walks/"
              f"node, length 10, both seeded 42): {visit_corr:.4f}")
        print(f"  first-step distributions from node 0 ({trials} trials): "
              f"correlation {first_step_corr:.4f}, max |dev from uniform| = "
              f"{max_dev:.4f} (uniform hop prob 1/{len(nbrs)} = "
              f"{1.0/len(nbrs):.4f})")
        print("  => with p=q=1 the second-order machinery collapses to "
              "DeepWalk's uniform walk, as the paper states.")
    return res


# ---------------------------------------------------------------------------
# Edge cases and failure scenarios
# ---------------------------------------------------------------------------

def demonstrate_edge_cases(base_config: Node2VecConfig) -> dict:
    """16 wrapped cases printing PASS (correct behavior) / FAIL."""
    results = {"passed": 0, "total": 0}

    def expect_raise(label, exc_type, fn):
        results["total"] += 1
        try:
            fn()
        except exc_type as e:
            results["passed"] += 1
            print(f"  [PASS] {label}: raised {type(e).__name__}: "
                  f"{str(e)[:90]}")
        except Exception as e:
            print(f"  [FAIL] {label}: expected {exc_type.__name__} but got "
                  f"{type(e).__name__}: {e}")
        else:
            print(f"  [FAIL] {label}: expected {exc_type.__name__}, nothing "
                  f"raised")

    def expect_ok(label, fn):
        results["total"] += 1
        try:
            fn()
            results["passed"] += 1
            print(f"  [PASS] {label}")
        except Exception as e:
            print(f"  [FAIL] {label}: unexpected {type(e).__name__}: {e}")

    print("  1) pydantic config validation (invalid values)")
    from pydantic import ValidationError
    expect_raise("p=0 -> ValidationError", ValidationError,
                 lambda: Node2VecConfig(p=0.0))
    expect_raise("q=-1 -> ValidationError", ValidationError,
                 lambda: Node2VecConfig(q=-1.0))
    expect_raise("walk_length=1 -> ValidationError", ValidationError,
                 lambda: Node2VecConfig(walk_length=1))
    expect_raise("window=0 -> ValidationError", ValidationError,
                 lambda: Node2VecConfig(window=0))
    expect_raise("lr=0 -> ValidationError (lr must be in (0,1))",
                 ValidationError, lambda: Node2VecConfig(lr=0.0))
    expect_raise("lr=1.0 -> ValidationError (open interval)", ValidationError,
                 lambda: Node2VecConfig(lr=1.0))
    expect_raise("dim=1 -> ValidationError", ValidationError,
                 lambda: Node2VecConfig(dim=1))

    print("  2) graph and walker validation (wrong types / invalid values)")
    expect_raise("empty graph (no nodes) -> ValueError", ValueError,
                 lambda: BiasedRandomWalker(adjacency={}))
    expect_raise("walker built directly with p=-2 -> ValueError",
                 ValueError,
                 lambda: BiasedRandomWalker(adjacency=build_adjacency(
                     nx.path_graph(4)), p=-2.0))
    expect_raise("adjacency value not a collection -> TypeError", TypeError,
                 lambda: BiasedRandomWalker(adjacency={0: None}))
    expect_raise("neighbor id missing from node keys -> ValueError",
                 ValueError,
                 lambda: BiasedRandomWalker(adjacency={0: [1]}))
    expect_raise("start id 999 -> ValueError", ValueError,
                 lambda: BiasedRandomWalker(adjacency=build_adjacency(
                     nx.path_graph(4))).walk(999, 5))
    expect_raise("string start -> TypeError", TypeError,
                 lambda: BiasedRandomWalker(adjacency=build_adjacency(
                     nx.path_graph(4))).walk("0", 5))

    print("  3) concept-specific extremes (documented behaviors)")

    def _isolated_start_case():
        w = BiasedRandomWalker(adjacency={0: [1], 1: [0], 2: [], 3: []})
        path = w.walk(3, 10)
        assert path == [3], f"expected length-1 walk [3], got {path}"
        print(f"       (walk from isolated node 3 = {path}, length "
              f"{len(path)})")
    expect_ok("walk from isolated node -> length-1 walk [start]",
              _isolated_start_case)

    def _no_edges_case():
        adj = {0: [], 1: []}
        walker = BiasedRandomWalker(adjacency=adj)
        corpus = walker.walk_corpus(2, 5)
        assert all(len(w) == 1 for w in corpus)
        try:
            SkipGramTrainer(n_vocab=2, dim=4).train(corpus, 1, 3)
        except ValueError as e:
            print(f"       (trainer raised as documented: {str(e)[:70]})")
            raise
    expect_raise("graph with nodes but NO edges -> trainer ValueError",
                 ValueError, _no_edges_case)

    def _triangle_free_case():
        # On a path graph every step's candidates are: return (1/p) or
        # d(t,x)=2 (1/q) — the d=1 case never occurs. Probabilities must
        # stay finite and normalized (no division by zero).
        adj = build_adjacency(nx.path_graph(10))
        for p, q in ((0.25, 4.0), (4.0, 0.25), (1.0, 1.0)):
            w = BiasedRandomWalker(adjacency=adj, p=p, q=q, seed=3)
            corpus = w.walk_corpus(3, 10)
            assert all(len(x) == 10 for x in corpus), "walks should be full"
            for (t, v), (nbrs, probs) in w._memo.items():
                assert np.isfinite(probs).all()
                assert abs(probs.sum() - 1.0) < 1e-9
        print("       (all transition tables finite, sum to 1, full-length "
              "walks for p/q in {0.25, 1, 4} combos)")
    expect_ok("triangle-free path graph: d(t,x)=2 case dominates, no "
              "zero-division", _triangle_free_case)

    def _window_clamp_case():
        cfg = Node2VecConfig(window=10, walk_length=4, walks_per_node=2,
                             epochs=1, seed=5)
        run = train_node2vec(cfg, build_adjacency(nx.karate_club_graph()))
        assert run["effective_window"] == 3, \
            "window should clamp to walk_length - 1"
        assert len(run["loss_history"]) == 1
    expect_ok("window=10 with walk_length=4 -> clamped to 3 with warning",
              _window_clamp_case)

    def _walk_length_2_case():
        cfg = Node2VecConfig(walk_length=2, walks_per_node=2, epochs=1,
                             seed=6)
        run = train_node2vec(cfg, build_adjacency(nx.karate_club_graph()))
        assert all(len(w) == 2 for w in run["corpus"])
        assert run["loss_history"][-1] > 0
    expect_ok("walk_length=2 (minimum) trains with 1 context per center",
              _walk_length_2_case)

    return results


# ---------------------------------------------------------------------------
# ELI5 walkthrough (toy data, one print per step)
# ---------------------------------------------------------------------------

def eli5_walkthrough() -> None:
    """Narrate the biased walk and one skip-gram step on a 5-node toy."""
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4)]
    G = nx.Graph(edges)
    adj = build_adjacency(G)
    print("  Toy graph: a square 0-1-2-3 plus a triangle 0-1-4.")
    print(f"    edges: {sorted(tuple(sorted(e)) for e in edges)}")
    print("\n  STEP 1: stand at node 0, having just come FROM node 1.")
    print("    Candidates for the next hop = neighbors of 0 = "
          f"{adj[0]}.")
    print("    The rule (node2vec's dial):")
    print("      - hop straight back to where we came from (node 1): "
          "weight 1/p")
    print("      - hop to a node that ALSO touches where we came from: "
          "weight 1")
    print("      - hop to a brand-new node (not touching node 1): weight "
          "1/q")
    print("    node 1 touches {0, 2, 4}, so among candidates {1, 3, 4}:")
    print("      node 1: return case; node 3: brand-new case; node 4: "
          "touches-1 case.")
    for name, p, q in (("BFS-ish (p=0.25, q=4)", 0.25, 4.0),
                       ("DFS-ish (p=4,  q=0.25)", 4.0, 0.25)):
        w = BiasedRandomWalker(adjacency=adj, p=p, q=q, seed=13)
        nbrs, probs = w.transition_options(1, 0)
        print(f"\n  STEP 2 ({name}): hop probabilities:")
        for n, pr in zip(nbrs, probs):
            tag = ("back to 1 (return)" if n == 1 else
                   ("new node 3 (outward)" if n == 3 else "node 4 (touches 1)"))
            print(f"      to {n}: {pr:.3f}   [{tag}]")
    print("\n  STEP 3: take a real 6-step walk with each setting (same "
          "seed, same start):")
    for name, p, q in (("BFS-ish", 0.25, 4.0), ("DFS-ish", 4.0, 0.25)):
        w = BiasedRandomWalker(adjacency=adj, p=p, q=q, seed=13)
        path = w.walk(0, 6)
        print(f"    {name:8s} diary: {path}  "
              f"({'lingers near the start' if len(set(path)) <= 3 else 'streaks outward'})")
    print("\n  STEP 4: the learner. Each walk is a 'sentence'; skip-gram "
          "makes nodes that appear in similar sentences similar.")
    sg = SkipGramTrainer(n_vocab=5, dim=8, lr=0.5, seed=99)
    print("    A fresh model guesses uniformly, so p(context=1 | "
          "center=0) should be about 1/5 = 0.200.")

    def _p10():
        h = sg.W[0].copy()
        scores = sg.C @ h
        pr = np.exp(scores - scores.max())
        return pr / pr.sum()
    print(f"    before:              p(1 | 0) = {_p10()[1]:.4f}")
    sg.pair_step(0, 1)
    print(f"    after 1 update:      p(1 | 0) = {_p10()[1]:.4f}  "
          "(a tiny nudge — one sentence is weak evidence)")
    for _ in range(50):
        sg.pair_step(0, 1)
    print(f"    after 51 updates:    p(1 | 0) = {_p10()[1]:.4f}  "
          "(repeated co-occurrence adds up — this is what a whole corpus does)")
    print("\n  STEP 5: the whole module in one line: choose p and q -> "
          "walks change -> sentences change -> embeddings change ->\n"
          "         'role' (BFS-ish) vs 'community' (DFS-ish) similarity "
          "falls out of the same pipeline.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_walks_figure(G: nx.Graph, base_config: Node2VecConfig) -> str:
    """INPUT/PROCESSING: one traced walk per panel for BFS-ish vs DFS-ish."""
    fname = "fig_08_n2v_walks.png"
    adj = build_adjacency(G)
    pos = nx.spring_layout(G, seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, (name, p, q) in zip(axes, (("BFS-ish (p=0.25, q=4)", 0.25, 4.0),
                                       ("DFS-ish (p=4, q=0.25)", 4.0, 0.25))):
        walker = BiasedRandomWalker(adjacency=adj, p=p, q=q, seed=13)
        path = walker.walk(0, 8)
        nx.draw_networkx_edges(G, pos, ax=ax, width=1.0,
                               edge_color="#c8c8c8")
        for step, (a, b) in enumerate(zip(path, path[1:])):
            ax.annotate("", xy=pos[b], xytext=pos[a],
                        arrowprops=dict(arrowstyle="-|>", color="#d7191c",
                                        lw=2.2,
                                        shrinkA=14, shrinkB=14))
            mid = (0.55 * np.asarray(pos[a]) + 0.45 * np.asarray(pos[b]))
            ax.text(mid[0], mid[1], str(step + 1), color="#d7191c",
                    fontsize=9, ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.12", fc="white",
                              ec="#d7191c", lw=0.7))
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#9ecae1",
                               node_size=280, edgecolors="#333333")
        nx.draw_networkx_nodes(G, pos, nodelist=[path[0]], ax=ax,
                               node_color="#f4a582", node_size=520,
                               edgecolors="#333333")
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
        uniq = len(set(path))
        ax.set_title(f"{name}\n8-step walk from node 0: {path} "
                     f"({uniq} distinct nodes)", fontsize=10)
        ax.set_axis_off()
    handles = [Patch(facecolor="#f4a582", edgecolor="#333",
                     label="start node"),
               Line2D([0], [0], color="#d7191c", lw=2.2,
                      label="walk steps (numbered)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle("Module 08 (node2vec): same graph, same seed, different "
                 "p and q", y=1.0)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


def make_loss_figure(karate_results: dict) -> str:
    """PROCESSING: per-epoch skip-gram loss for the four settings."""
    fname = "fig_08_n2v_loss.png"
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    colors = {"DeepWalk": "#2c7bb6", "BFS-ish": "#d7191c",
              "DFS-ish": "#7a5299", "return-heavy": "#66a61e"}
    for name, r in karate_results.items():
        short = name.split(" ")[0] if not name.startswith("return") \
            else "return-heavy"
        ax.plot(range(1, len(r["loss"]) + 1), r["loss"], "o-",
                color=colors[short],
                label=f"{name} (final {r['loss'][-1]:.3f})")
    ax.set_xlabel("epoch (pass over the walk corpus)")
    ax.set_ylabel("mean skip-gram loss per (center, context) pair (nats)")
    ax.set_title("Module 08 (node2vec): training loss by walk bias\n"
                 "(BFS-ish walks have predictable contexts, hence lower loss)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


def make_embeddings_figure(karate_results: dict, labels: np.ndarray) -> str:
    """OUTCOME: PCA of the embeddings for three settings, colored by club."""
    fname = "fig_08_n2v_embeddings.png"
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    names = ["DeepWalk (p=1, q=1)", "BFS-ish (p=0.25, q=4)",
             "DFS-ish (p=4, q=0.25)"]
    for ax, name in zip(axes, names):
        pts = PCA(n_components=2).fit_transform(karate_results[name][
            "emb_seed0"])
        for club, marker, color, cname in ((0, "o", "#d7191c", "Mr. Hi"),
                                           (1, "s", "#2c7bb6", "Officer")):
            m = labels == club
            ax.scatter(pts[m, 0], pts[m, 1], marker=marker, c=color, s=48,
                       alpha=0.85, edgecolors="#333333",
                       label=f"{cname} ({int(m.sum())})")
        acc = float(np.mean(karate_results[name]["accs"]))
        ax.set_title(f"{name}\nmean accuracy {acc:.3f} (baseline 0.5)",
                     fontsize=10)
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Module 08 (node2vec): karate embeddings separate the two "
                 "clubs under every setting", y=1.03)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


def make_twins_figure(twins_G: nx.Graph, twins_res: dict) -> str:
    """INPUT + OUTCOME: the twins graph and the similarity bars."""
    fname = "fig_08_n2v_twins.png"
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9),
                             gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    pos = nx.spring_layout(twins_G, seed=7)
    corr_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
    nx.draw_networkx_edges(twins_G, pos, ax=ax, edge_color="#c8c8c8",
                           width=1.4)
    for (a, b) in corr_pairs:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]],
                linestyle=":", color="#7a5299", lw=1.6, zorder=0)
    node_colors = ["#f4a582" if n in (0, 4, 8) else "#9ecae1"
                   for n in twins_G.nodes()]
    nx.draw_networkx_nodes(twins_G, pos, ax=ax, node_color=node_colors,
                           node_size=430, edgecolors="#333333")
    nx.draw_networkx_labels(twins_G, pos, ax=ax, font_size=10)
    ax.set_title("Twins graph: two K4 cliques + bridge node 8\n"
                 "(dotted purple = corresponding pairs, 4 hops apart)",
                 fontsize=10)
    ax.set_axis_off()

    ax = axes[1]
    settings = list(twins_res.keys())
    xs = np.arange(len(settings))
    width = 0.35
    for k, (key, color, label) in enumerate((
            ("corr", "#7a5299", "corresponding pairs"),
            ("cross", "#9ecae1", "random cross-community pairs"))):
        means = [float(np.mean([r[key] for r in twins_res[s]]))
                 for s in settings]
        errs = np.array([[float(np.mean([r[key] for r in twins_res[s]]) -
                                  min(r[key] for r in twins_res[s]))
                          for s in settings],
                         [float(max(r[key] for r in twins_res[s]) -
                                np.mean([r[key] for r in twins_res[s]]))
                          for s in settings]])
        ax.bar(xs + (k - 0.5) * width, means, width, color=color,
               edgecolor="#333", label=label, yerr=errs, capsize=4)
        for s_i, s in enumerate(settings):
            vals = [r[key] for r in twins_res[s]]
            ax.scatter([xs[s_i] + (k - 0.5) * width] * len(vals), vals,
                       color="#222", s=14, zorder=5)
    for s_i, s in enumerate(settings):
        adv = float(np.mean([r["adv"] for r in twins_res[s]]))
        ax.text(xs[s_i], 0.02, f"advantage {adv:+.3f}", ha="center",
                fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8dc",
                          ec="#999"))
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(["BFS-ish\n(p=0.25, q=4)", "DFS-ish\n(p=4, q=0.25)"])
    ax.set_ylabel("mean cosine similarity (dots = per-seed)")
    ax.set_title("Structural signal: corresponding pairs vs random cross "
                 "pairs\nBFS-ish advantage positive every seed; DFS-ish "
                 "negative every seed", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fname


# ===========================================================================
# EXERCISE SOLUTIONS
# ===========================================================================

@dataclass
class Exercise1Solution:
    """Sweep the 3x3 (p, q) grid at a deliberately small budget and plot
    the accuracy heatmap."""
    karate: nx.Graph = field(default_factory=nx.karate_club_graph)
    p_values: tuple = (0.25, 1.0, 4.0)
    q_values: tuple = (0.25, 1.0, 4.0)
    budget: dict = field(default_factory=lambda: dict(
        walks_per_node=6, walk_length=8, epochs=2, window=3, dim=16,
        lr=0.2))
    seed: int = 31

    def run(self) -> pd.DataFrame:
        adj = build_adjacency(self.karate)
        labels = np.array([1 if self.karate.nodes[i]["club"] == "Officer"
                           else 0 for i in self.karate.nodes()])
        rows = []
        for p in self.p_values:
            for q in self.q_values:
                cfg = Node2VecConfig(p=p, q=q, seed=self.seed, **self.budget)
                run = train_node2vec(cfg, adj)
                acc = evaluate_classification(run["embeddings"], labels)
                rows.append({"p": p, "q": q, "accuracy": acc,
                             "final_loss": run["loss_history"][-1]})
        df = pd.DataFrame(rows)
        print(df.round(3).to_string(index=False))
        print("  Note: with 2 training epochs and 6 walks per node this grid "
              "is intentionally noisy; one test node is worth 0.071\n"
              "  accuracy at this split size, so read the landscape, not "
              "single cells. The point is the mechanics of the sweep.")
        return df

    def plot(self, df: pd.DataFrame) -> str:
        fname = "fig_08_n2v_ex1_grid.png"
        grid = np.zeros((len(self.p_values), len(self.q_values)))
        for _, row in df.iterrows():
            grid[self.p_values.index(row["p"]),
                 self.q_values.index(row["q"])] = row["accuracy"]
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        im = ax.imshow(grid, cmap="RdYlBu_r", vmin=0.5, vmax=1.0)
        ax.set_xticks(range(len(self.q_values)))
        ax.set_xticklabels([str(q) for q in self.q_values])
        ax.set_yticks(range(len(self.p_values)))
        ax.set_yticklabels([str(p) for p in self.p_values])
        ax.set_xlabel("in-out parameter q")
        ax.set_ylabel("return parameter p")
        for i in range(len(self.p_values)):
            for j in range(len(self.q_values)):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center",
                        va="center", fontsize=10,
                        color="black" if 0.6 < grid[i, j] < 0.9 else "white")
        ax.set_title("Exercise 1: karate accuracy over the (p, q) grid\n"
                     "(small budget: 6 walks/node, length 8, 2 epochs)")
        fig.colorbar(im, ax=ax, label="classification accuracy")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return fname


@dataclass
class Exercise2Solution:
    """Rebuild the (t, v)-keyed memoization from scratch, verify it matches
    BiasedRandomWalker's internal tables, and measure the speedup of
    memoized lookups versus recomputation."""
    n_lookups: int = 20000
    seed: int = 13

    def run(self) -> pd.DataFrame:
        G = nx.karate_club_graph()
        adj = build_adjacency(G)
        walker = BiasedRandomWalker(adjacency=adj, p=0.25, q=4.0,
                                    seed=self.seed)
        corpus = walker.walk_corpus(4, 10)   # populate the walker's memo

        memo: dict = {}

        def transition_probs_from_scratch(t, v):
            key = (t, v)
            got = memo.get(key)
            if got is not None:
                return got
            nbrs = np.asarray(adj[v], dtype=int)
            nbrs_of_t = np.asarray(adj[t], dtype=int)
            w = np.where(nbrs == t, 1.0 / 0.25,
                         np.where(np.isin(nbrs, nbrs_of_t), 1.0,
                                  1.0 / 4.0))
            probs = w / w.sum()
            memo[key] = probs
            return probs

        # Populate the scratch memo over exactly the (t, v) pairs the
        # walker saw, then verify equality.
        pairs = []
        for walk in corpus:
            for a, b in zip(walk, walk[1:]):
                pairs.append((a, b))
        for (t, v) in pairs:
            transition_probs_from_scratch(t, v)
        matches = all(
            np.allclose(transition_probs_from_scratch(t, v), probs)
            for (t, v), (nbrs, probs) in walker._memo.items())
        missing = set(walker._memo.keys()) - set(memo.keys())

        # Timing: memoized lookups vs naive recomputation.
        keys = list(walker._memo.keys())
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(keys), self.n_lookups)
        t0 = time.perf_counter()
        for i in idx:
            transition_probs_from_scratch(*keys[i])
        t_memo = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        for i in idx:
            t, v = keys[i]
            nbrs = np.asarray(adj[v], dtype=int)
            nbrs_of_t = np.asarray(adj[t], dtype=int)
            w = np.where(nbrs == t, 1.0 / 0.25,
                         np.where(np.isin(nbrs, nbrs_of_t), 1.0, 1.0 / 4.0))
            _ = w / w.sum()
        t_naive = (time.perf_counter() - t0) * 1000
        df = pd.DataFrame([{
            "n_walks": len(corpus),
            "n_distinct_(t,v)_tables": len(walker._memo),
            "scratch_matches_walker": matches,
            "missing_keys": len(missing),
            f"memo_{self.n_lookups}_lookups_ms": round(t_memo, 2),
            f"naive_{self.n_lookups}_lookups_ms": round(t_naive, 2),
            "speedup": round(t_naive / max(t_memo, 1e-9), 1),
        }])
        print(df.to_string(index=False))
        print("  Why it matters: a length-L walk consults L-1 transition "
              "tables, and the same (t, v) pairs recur constantly\n"
              "  (especially with small p, which bounces between the same "
              "nodes); memoization makes each hop O(1) after the\n"
              "  first visit, at the cost of one small table per distinct "
              "(t, v) pair.")
        return df


@dataclass
class Exercise3Solution:
    """Link prediction on karate with node2vec (DeepWalk setting) under the
    same hide-16-edges protocol as module 07, plus a qualitative printed
    comparison with the LINE numbers measured by 07_line.py."""
    karate: nx.Graph = field(default_factory=nx.karate_club_graph)
    test_frac: float = 0.2
    seeds: tuple = (77, 78, 79)
    # Reference values MEASURED by 07_line.py in this environment (same
    # split protocol); quoted for the qualitative comparison only.
    line_reference = {"first-order (neg_k=1, ep=20)": 0.702,
                      "second-order (neg_k=10, ep=150)": 0.759,
                      "concat": 0.708}

    def run(self) -> pd.DataFrame:
        from scipy.special import expit
        G = self.karate
        n = G.number_of_nodes()
        all_edges = list(G.edges())
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(all_edges))
        n_test = int(round(self.test_frac * len(all_edges)))
        test_pairs = [all_edges[i] for i in idx[:n_test]]
        train_pairs = [all_edges[i] for i in idx[n_test:]]
        all_non_edges = [(i, j) for i in range(n)
                         for j in range(i + 1, n)
                         if not G.has_edge(i, j)]
        neg_pairs = [all_non_edges[i]
                     for i in rng.choice(len(all_non_edges), n_test,
                                         replace=False)]
        tG = nx.Graph()
        tG.add_nodes_from(range(n))
        tG.add_edges_from(train_pairs)
        adj = build_adjacency(tG)
        cfg = Node2VecConfig(p=1.0, q=1.0)
        rows = []
        for s in self.seeds:
            run = train_node2vec(cfg.model_copy(update={"seed": s}), adj)
            E = run["embeddings"]
            y, scores = [], []
            for (a, b) in test_pairs + neg_pairs:
                y.append(1 if (a, b) in set(test_pairs) else 0)
                scores.append(float(expit(E[a] @ E[b])))
            rows.append({"seed": s,
                         "auc": roc_auc_score(y, scores),
                         "final_loss": run["loss_history"][-1]})
        df = pd.DataFrame(rows)
        mean_auc = float(df["auc"].mean())
        print(df.round(3).to_string(index=False))
        print(f"  node2vec (p=q=1) mean AUC: {mean_auc:.3f}")
        print("  Qualitative comparison with module 07 (LINE, same split "
              "protocol, numbers measured by 07_line.py here):")
        for k, v in self.line_reference.items():
            print(f"    {k:34s}: {v:.3f}")
        print("  Reading: node2vec's skip-gram embeddings rank held-out "
              "edges above random non-edges for every seed, but the LINE\n"
              "  objectives — trained with per-order tuned budgets and "
              "negative sampling — score higher on this tiny graph.\n"
              "  This is NOT a controlled benchmark (training budgets and "
              "objectives differ); it is the qualitative comparison the\n"
              "  exercise asks for, reported as measured.")
        return df


# ---------------------------------------------------------------------------
# Optional guarded PyG comparison
# ---------------------------------------------------------------------------

def optional_pyg_comparison(base_config: Node2VecConfig) -> Optional[str]:
    """Compare against torch_geometric.nn.Node2Vec ONLY if torch and
    torch_geometric are importable. In this environment they are not, so
    the informational skip path is the one that runs (and the one tested)."""
    try:
        import torch                                              # noqa: F401
        from torch_geometric.nn import Node2Vec                  # noqa: F401
    except ImportError as e:
        print(f"  [info] torch / torch_geometric not installed "
              f"({type(e).__name__}: {e}); skipping the optional PyG "
              f"Node2Vec comparison. This module remains fully runnable "
              f"in pure numpy.")
        return None
    try:
        import torch
        from torch_geometric.nn import Node2Vec
        G = nx.karate_club_graph()
        edge_index = torch.tensor(list(G.edges()), dtype=torch.long).t().contiguous()
        model = Node2Vec(edge_index, embedding_dim=base_config.dim,
                         walk_length=base_config.walk_length,
                         context_size=base_config.window,
                         walks_per_node=base_config.walks_per_node,
                         p=base_config.p, q=base_config.q,
                         sparse=True)
        opt = torch.optim.SparseAdam(model.parameters(), lr=0.01)
        model.train()
        for _ in range(30):
            opt.zero_grad()
            loss = model.loss()
            loss.backward()
            opt.step()
        emb = model.embedding.weight.detach().numpy()
        labels = np.array([1 if G.nodes[i]["club"] == "Officer" else 0
                           for i in G.nodes()])
        acc = evaluate_classification(emb, labels)
        print(f"  [info] PyG Node2Vec trained (30 steps, SparseAdam); "
              f"karate accuracy on our fixed split: {acc:.3f}. Compare "
              f"with our numpy numbers in section 9.")
        return "pyg-ran"
    except Exception as e:            # never let the optional path break main
        print(f"  [info] PyG comparison attempted but skipped: "
              f"{type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------------------
# main() driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    set_global_seed(42)

    section("MODULE 08 — Node2Vec: Biased Random Walk Embeddings "
            "(Grover & Leskovec, WSDM 2016)")
    print("Tier 1 — Scratch / Classical Graph Foundations | category: "
          "Biased Random Walk Embedding | PyG class: "
          "torch_geometric.nn.Node2Vec (optional, guarded)")
    print("Pure numpy: second-order biased walks (p, q) + full-softmax "
          "skip-gram (module-06 design).")

    section("GLOSSARY")
    glossary = build_glossary()
    glossary.print_glossary()

    section("DATASET: Zachary's karate club (networkx built-in)")
    G = nx.karate_club_graph()
    labels = np.array([1 if G.nodes[i]["club"] == "Officer" else 0
                       for i in G.nodes()])
    print(f"  34 nodes / 78 edges; clubs: Mr. Hi "
          f"{int((labels == 0).sum())}, Officer {int((labels == 1).sum())}.")
    print("  Origin: W. W. Zachary (1977); bundled with NetworkX (BSD-3).")
    print("  Walked UNWEIGHTED here (module 07 used the tie-strength "
          "weights for LINE's weighted objective — see docstring section 4).")

    base_config = Node2VecConfig()

    section("HAPPY PATH (a) — KARATE HOMOPHILY: p/q SETTINGS VS ACCURACY")
    karate_results = karate_classification_experiment(G, base_config)

    section("HAPPY PATH (b) — STRUCTURAL EQUIVALENCE: THE TWINS GRAPH")
    twins_G, _, _, _ = make_twins_graph()
    twins_res = twins_experiment(base_config)

    section("EQUIVALENCE CHECK — p=q=1 IS EXACTLY DEEPWALK")
    adj = build_adjacency(G)
    eq = deepwalk_equivalence_check(adj)

    section("OPTIONAL PYG COMPARISON (guarded)")
    pyg_status = optional_pyg_comparison(base_config)

    section("EDGE CASES AND FAILURE SCENARIOS")
    ec = demonstrate_edge_cases(base_config)

    section("ELI5 CODE WALKTHROUGH (toy graph, real classes)")
    eli5_walkthrough()

    section("FIGURES")
    f1 = make_walks_figure(G, base_config)
    print(f"  saved {f1}")
    f2 = make_loss_figure(karate_results)
    print(f"  saved {f2}")
    f3 = make_embeddings_figure(karate_results, labels)
    print(f"  saved {f3}")
    f4 = make_twins_figure(twins_G, twins_res)
    print(f"  saved {f4}")

    section("EXERCISE SOLUTIONS")
    print("Exercise 1 — (p, q) grid sweep (small budget, seed 31):")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    print(f"  saved {ex1.plot(df1)}")
    print("\nExercise 2 — memoized transition probabilities from scratch:")
    ex2 = Exercise2Solution()
    df2 = ex2.run()
    print("\nExercise 3 — link prediction vs the LINE module (same split "
          "protocol):")
    ex3 = Exercise3Solution()
    df3 = ex3.run()

    # ---------------------------------------------------------------------
    section("SELF-CHECK")
    checks = {"n": 0, "ok": 0}

    def check(cond: bool, label: str) -> None:
        checks["n"] += 1
        assert cond, f"SELF-CHECK FAILED: {label}"
        checks["ok"] += 1
        print(f"  [OK] {label}")

    # 1. DeepWalk equivalence (the card's claim)
    check(eq["uniform_tables"] and eq["n_tables"] > 100,
          f"all {eq['n_tables']} p=q=1 transition tables are exactly uniform")
    check(eq["visit_corr"] > 0.9,
          f"visit-count correlation vs plain uniform walker = "
          f"{eq['visit_corr']:.4f} > 0.9")
    check(eq["first_step_corr"] > 0.9 and eq["first_step_max_dev"] < 0.03,
          f"first-step distributions agree (corr "
          f"{eq['first_step_corr']:.4f}, max dev "
          f"{eq['first_step_max_dev']:.4f} < 0.03)")

    # 2. Karate classification
    for name, r in karate_results.items():
        mean_acc = float(np.mean(r["accs"]))
        check(all(a > 0.5 for a in r["accs"]),
              f"{name}: every seed accuracy > 0.5 "
              f"{np.round(r['accs'], 3).tolist()}")
        check(mean_acc > 0.7,
              f"{name}: mean accuracy {mean_acc:.3f} > 0.7 (baseline 0.5)")
        check(r["loss"][-1] < r["loss"][0],
              f"{name}: skip-gram loss decreased ({r['loss'][0]:.3f} -> "
              f"{r['loss'][-1]:.3f})")

    # 3. Loss levels reflect walk entropy (BFS-ish lowest, DFS-ish highest)
    bfs_loss = karate_results["BFS-ish (p=0.25, q=4)"]["loss"][-1]
    dfs_loss = karate_results["DFS-ish (p=4, q=0.25)"]["loss"][-1]
    check(bfs_loss < dfs_loss,
          f"BFS-ish final loss {bfs_loss:.3f} < DFS-ish {dfs_loss:.3f} "
          f"(local walks have predictable contexts)")

    # 4. Twins structural signal
    bfs_rows = twins_res["BFS-ish (p=0.25, q=4)"]
    dfs_rows = twins_res["DFS-ish (p=4, q=0.25)"]
    check(all(r["adv"] > 0 for r in bfs_rows),
          f"twins BFS-ish advantage positive every seed "
          f"{np.round([r['adv'] for r in bfs_rows], 3).tolist()}")
    check(all(r["adv"] < 0.001 for r in dfs_rows),
          f"twins DFS-ish advantage ~non-positive every seed "
          f"{np.round([r['adv'] for r in dfs_rows], 3).tolist()}")
    check(float(np.mean([r["adv"] for r in bfs_rows])) >
          float(np.mean([r["adv"] for r in dfs_rows])),
          "twins: mean BFS-ish advantage > mean DFS-ish advantage "
          "(structural signal survives local walks, dies under outward "
          "walks — the paper's mapping, as measured)")

    # 5. Exercises
    check(bool(df2["scratch_matches_walker"].iloc[0]) and
          int(df2["missing_keys"].iloc[0]) == 0,
          "Exercise 2: scratch memoization matches the walker's tables "
          "exactly")
    check(float(df2["speedup"].iloc[0]) > 1.0,
          f"Exercise 2: memoized lookups faster than recomputation "
          f"(speedup {df2['speedup'].iloc[0]}x)")
    check(all(a > 0.5 for a in df1["accuracy"]),
          f"Exercise 1: all 9 grid cells beat the 0.5 baseline "
          f"(min {df1['accuracy'].min():.3f})")
    check(all(a > 0.5 for a in df3["auc"]),
          f"Exercise 3: node2vec LP AUC > 0.5 every seed "
          f"{np.round(df3['auc'].tolist(), 3).tolist()}")

    # 6. Edge cases and hygiene
    check(ec["passed"] == ec["total"],
          f"all {ec['total']} edge-case checks behaved as documented")
    check(np.isfinite(karate_results["DeepWalk (p=1, q=1)"]["emb_seed0"]).all(),
          "all embeddings finite")
    check(pyg_status is None or pyg_status == "pyg-ran",
          "optional PyG comparison completed without raising (informational "
          "skip path exercised here)")

    print(f"\nSELF-CHECK PASSED ({checks['ok']}/{checks['n']})")
    print(f"Total runtime: {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
