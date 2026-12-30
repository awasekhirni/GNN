# ============================================================================
# File:    06_deepwalk.py
# Module:  06 of the Graph ML Learning Module Series
#              "1 - Scratch / Classical Graph Foundations" tier
# Purpose: Implement DeepWalk (Perozzi, Al-Rfou & Skiena, 2014) from scratch:
#          truncated uniform random walks + a numpy skip-gram (full softmax)
#          trained by mini-batch SGD; node classification + PCA visualizations
#          on Zachary's karate club and Knuth's Les Miserables graph.
# Series:  Graph ML curriculum for complete beginners (see specs/MODULE_SPEC.md)
# ============================================================================
"""
Module 06 — DeepWalk: Random-Walk Embeddings with Skip-Gram
===========================================================

**Technical card metadata**

* **Card id / tier:** 6 — "1 - Scratch / Classical Graph Foundations"
* **Name / year:** DeepWalk, 2014 (Perozzi, Al-Rfou & Skiena, KDD 2014,
  "DeepWalk: Online Learning of Social Representations")
* **Category:** Random Walk Embedding
* **Core mechanism:** Generates truncated uniform random walks and trains a
  Skip-Gram Word2Vec model to predict context nodes.
* **PyG class from card:** "Node2Vec (p=1, q=1)". DeepWalk IS Node2Vec with
  the return parameter p = 1 and the in-out parameter q = 1: Node2Vec's
  biased walker becomes an exactly uniform walker at p = q = 1, so the two
  methods differ only in packaging. The guarded optional comparison against
  `torch_geometric.nn.Node2Vec` prints an informational message here
  (torch/PyG are not installed in this environment); in its place we run
  our own equivalence checks (walk validity + edge coverage) below.

**Installation**

    pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic

**Usage**

    python3 06_deepwalk.py

**Design Principles**

* DRY: `UniformRandomWalker` and `SkipGramTrainer` are each used unchanged
  by the happy path, the ELI5 walkthrough, the edge cases and all three
  exercise solutions.
* dataclasses for the stateful algorithm classes, pydantic models for the
  configuration and the glossary (uniform pattern across the series).
* Fixed seeds for every stochastic step (walks, init, SGD shuffles,
  train/test splits) — reproducibility is asserted in the SELF-CHECK.
* Self-checks: `main()` ends with assert-based invariants.
* Pure numpy/scipy/sklearn implementations; torch/PyG optional behind an
  import guard.

---

1. Concept Summary (ELI5)
-------------------------

Imagine a drunk spider crawling over a web. It starts at some crossing
(node), picks one of the strands leaving that crossing COMPLETELY at
random, walks along it, and repeats — for a fixed number of hops. Do that
many times from every starting point, and you get a big pile of "sentences"
in which each sentence is a sequence of nodes. Now borrow a trick from
language: in word2vec, words that appear near each other in sentences get
similar coordinates; DeepWalk does exactly the same with nodes, treating
each random walk as a sentence and each node as a word. Nodes that often
appear within a few hops of each other — same community, similar role —
end up with nearby coordinates in a little map (the embedding). Once every
node has coordinates, ordinary machine learning (a simple classifier) can
do things like predict which club a member belongs to. The whole method is
just "crawl randomly, then play word2vec" — no neural networks on the graph
itself, no labels needed to build the map.

2. Use Cases
------------

2.1 Node classification in social networks. The DeepWalk paper's own
headline task was classifying users of BlogCatalog by their blogging
interests, using only the social graph: walk, embed, then feed the
embeddings to a one-vs-rest logistic classifier. The reason this works is
that social networks are homophilous — people befriend people like
themselves, so a uniform random walk spends most of its steps inside one
interest community, and nodes of the same community co-occur in windows
constantly. Word2vec's skip-gram then arranges their coordinates close
together. Crucially, the embedding phase needs NO labels, so all the
labels can be reserved for the tiny classifier on top: in the BlogCatalog
experiments DeepWalk beat label-only baselines precisely when labeled data
was scarce. That transductive economy is the practical selling point: one
expensive, label-free embedding serves every downstream task a platform
might invent next quarter. This module reproduces the entire pipeline at
beginner scale on karate: 340 seeded walks, a from-scratch skip-gram, and
a logistic classifier trained on half the nodes measures 0.94 mean
accuracy over three fixed splits — versus the 0.75-ish accuracy a
modeler might expect from the original paper's harder datasets, a useful
reminder that karate is a small, strongly-assortative graph.

2.2 Link prediction and friend suggestion. Given embeddings, predicting
whether two unconnected nodes should be connected is a matter of geometry:
candidates whose coordinates are close (measured by dot product or
distance) are good suggestions. DeepWalk embeddings make this work because
a uniform walk crosses a "missing" edge's endpoints often when they share
many short paths — exactly the condition under which friendship is
plausible. Compared with hand-crafted features (common neighbors,
Adamic-Adar, Jaccard), the embedding encodes those counts implicitly plus
higher-order multi-hop overlap that hand-crafted heuristics miss, and it
does so for every node in one pass. Production friend-recommendation
systems have used random-walk embeddings exactly this way, often at
billions of nodes with streaming/incremental training (DeepWalk was
explicitly designed so walks can be generated online, one node at a
time). The exercise-3 comparison in this module is the conceptual
foundation of that pipeline: the learned, task-tuned geometry of DeepWalk
versus the fixed spectral geometry of Laplacian eigenmaps on the same
link/classification task — measured here as 0.96 versus 0.69 accuracy,
though a practitioner should note the honest caveat that on karate-scale
data such gaps are noisy and split-dependent, and that walk embeddings
must be refreshed as the graph grows while a hand-crafted heuristic never
needs retraining at all.

2.3 Community detection by clustering embeddings. Because walk frequency
within a dense region is high, members of one community co-occur
constantly and their embeddings form a tight cloud; running k-means (or
any clustering) on the embedding matrix therefore recovers communities
without ever defining what a community is. This turns the messy,
parameter-laden problem of graph partitioning into a boring, well-tooled
2D-ish data problem. The Les Miserables demo in this module shows the
effect visually: the PCA projection of the embeddings of 77 characters
separates the protagonist cluster (Valjean, Marius, Cosette...) from the
Thernardier gang and the revolutionary students, purely from co-walk
statistics — no one told the algorithm about acts, scenes or alliances.
For practitioners the useful property is composability: embeddings
computed once can be clustered at any granularity (coarse partitions,
fine role groups), re-clustered as the graph evolves, or visualized
directly for stakeholder communication. The karate figure in this module
is the two-cluster special case, with club labels painted on afterwards
to check that the unsupervised geometry agrees with the human story —
it does, which on karate is expected and is exactly what makes it a good
teaching example before moving to networks where the answer is not
already known.

2.4 Anomaly and rare-node detection. Nodes that are structurally odd — a
satellite account linked into many otherwise-separate communities, a
misconfigured server, a bridge between two cliques — land in strange
places in the embedding: far from every dense cloud, or pulled in
impossible directions because no consistent walk neighborhood defines
them. Detection then reduces to distance/density outlier analysis on the
embedding, reusing the mature toolbox of tabular anomaly detection
(isolation forests, LOF, simple mean-distance). The walk perspective also
explains WHY a node is flagged: an anomalous node's random walks switch
contexts abruptly (one step in community A, next step in community B),
so its contexts are contradictory and no coordinate can satisfy them —
its skip-gram loss stays high. That interpretability (which walks, which
contexts) is a real operational advantage over opaque autoencoders.
Within this module the mechanism is visible in miniature: isolated nodes
never move in any walk, keep their random initial coordinates, and are
therefore distance-outliers by construction — documented and demonstrated
in the edge cases. For fraud teams, bot rings and infrastructure
monitoring, "embed, then look for lonely points" is a standard first
pipeline precisely because it needs no labels and scales with the walk
budget rather than the graph's density.

2.5 Protein-protein interaction networks. Which proteins share a function?
Interaction graphs are noisy, sparse and unlabelled, and DeepWalk-style
embeddings have been used to project proteins into a space where
functional similarity becomes metric proximity: interacting proteins
co-occur in walks, and proteins connected through many parallel
two-and-three-hop paths (the signature of a shared protein complex)
co-occur even more. A downstream classifier trained on the few proteins
with experimentally-annotated functions then labels the rest — the same
label-scarce setup as social classification, and the reason the method
family transferred so easily between domains. The biology also motivates
the hyperparameters this module sweeps: walk length controls how much of
a multi-protein complex a single walk can traverse before wandering off,
and window size controls how many interaction hops count as "context";
both are effectively priors about the diameter of a functional module,
and Exercise 1/2 measure exactly that sensitivity (on karate the accuracy
plateaus between walk lengths 10 and 20, and windows 2-5 all suffice).
Biologists get one further benefit: since the embedding is label-free, it
can be built from tonight's interaction data and queried with tomorrow's
newly-annotated proteins without retraining anything but the final
logistic classifier on top — the expensive part never needs labels.

2.6 Recommender systems over user-item graphs. Put users and items in one
bipartite graph, connect a user to the items they interacted with, and run
uniform walks: a walk steps user -> item -> another user -> that user's
items, so co-occurrence windows mix "users who share items" and "items
that share users" into a single geometry in which both live. Recommending
is then nearest-item lookup in the user's neighborhood of the embedding.
This is the sequential-recommendation trick behind several walk-based
recommender systems, and it inherits DeepWalk's industrial virtues: walks
can be generated online as interactions stream in, the skip-gram can be
updated incrementally, and cold-start items still receive coordinates as
soon as ONE walk touches them (their context is their neighborhood, not
their history). Compared with matrix factorization, the walk approach
natively captures higher-order co-interaction chains — user A never
co-rated anything with user B, but they are connected through a chain of
shared items, and walks cross that chain routinely. The module's Les
Miserables visualization is the same structure in disguise: characters
(users) and scenes they appear in (items) in one weighted graph whose
walks produce the famous hub-and-cluster map, with Valjean — the
character who appears with nearly everyone — exactly where a
super-connector user would land.

2.7 Knowledge-graph entity similarity. Entities in a knowledge graph
carry meaning through their relations, and random-walk embeddings compress
that relational meaning into coordinates: entities reached by the same
relation patterns co-occur in walks and attract each other. The practical
payoff is a similarity oracle for tasks that have no direct supervision —
entity deduplication ("are these two database rows the same person?"),
schema alignment ("which property in catalog A matches property in
catalog B?"), and seed expansion for annotation budgets ("give me 1000
more entities like these fifty"). Because DeepWalk ignores edge types,
it answers the type-free question "which nodes live in the same
structural neighborhood"; typed extensions (random walks with
relation-aware transition biases, or metapath walks in heterogeneous
networks) refine it when relations differ in meaning. There is also a
brute economic argument: knowledge graphs routinely exceed the memory
budgets of dense relational models, but walks need only local
neighborhood access, so the embedding pipeline scales with edges, not
with n^2. This module's coverage check (every edge of karate appears in
at least one walk: measured 100%) is the small-scale sanity version of
the sampling-completeness question practitioners must answer before
trusting any embedding of a billion-edge graph, because a region no walk
ever reaches is effectively invisible to everything trained afterward.

2.8 Literature navigation: related-paper discovery. Build a citation or
co-citation graph and embed it: papers that share references, share
citing papers, or sit in the same citation cluster co-occur in walks and
end up adjacent. A "similar papers" feature is then a nearest-neighbor
query — cheap enough to run interactively for every paper in the corpus,
unlike bibliometric coupling scores that must be recomputed pairwise.
The walk formulation also softens the field's sparsity problem: a
1970s paper with few citations but a central position on many
conceptual paths still accumulates rich walk contexts, so the embedding
rescues exactly the "important but under-cited" papers that citation
counts punish. Librarians and review authors get a bonus: the
co-occurrence window acts as a tunable notion of "related", from
same-subfield (small window) to same-research-program (large window) —
the knob this module's Exercise 2 exposes on karate, where window 1
already recovers most of the signal but larger windows cost nothing and
stabilize the embedding. For anyone building a literature-review
assistant, "walk, embed, nearest-neighbor" remains the honest baseline
that every fancier reranking model must beat before it earns its extra
complexity, and the one you can implement and sanity-check in an
afternoon — exactly what this module's pipeline demonstrates end to
end, from seeded walks to a measured accuracy figure you can defend.

3. Questions This Module Answers
--------------------------------

**Conceptual**

3.1  Why does treating random walks as "sentences" make graph nodes
     word2vec-compatible?
3.2  What exactly is shared between DeepWalk and Node2Vec, and what do
     p and q control in Node2Vec that DeepWalk fixes implicitly?
3.3  What kind of node similarity does a uniform-walk embedding encode —
     and what similarity does it MISS?
3.4  Why can the embedding be trained without any labels, and why does
     that matter for label-scarce problems?
3.5  Why must DeepWalk results be evaluated through a downstream task
     rather than by comparing coordinates across runs?

**Mathematical**

3.6  What is the skip-gram objective for a (center, context) pair, and
     why does the loss start at exactly ln(|V|) with random
     initialization?
3.7  Why is FULL softmax feasible on karate (34 nodes) and infeasible on
     large vocabularies — and what does negative sampling change?
3.8  How do the input matrix W_in and output matrix W_out differ, and why
     do we average them for the final embedding?
3.9  What does the sliding window parameter control mathematically (which
     co-occurrence pairs enter the objective)?
3.10 Why is the loss curve from different window sizes NOT comparable,
     while the loss curve within one run must decrease?

**Practical / Hands-On**

3.11 How do I generate seeded, reproducible truncated walks with
     networkx, handling isolated nodes correctly?
3.12 How do I vectorize mini-batch SGD over skip-gram pairs with numpy
     (scatter-add updates with np.add.at)?
3.13 How do I turn a walk collection into (center, context) index arrays,
     and how many pairs should I expect from L=10, R=10, window=3 on
     karate?
3.14 How do I run a clean node-classification evaluation (fixed splits,
     mean +/- spread over seeds) on top of embeddings?

**Debugging & Failure Modes**

3.15 What happens for an isolated start node, for a graph with no edges
     at all, and why does the trainer refuse to train on zero pairs?
3.16 Which parameters are illegal (walk_length <= 1, window <= 0, dim <=
     0, non-integer counts) and what exception should you expect?
3.17 If every walk stays inside one community, which edges never appear —
     and how do I measure edge coverage to catch that?

**Evaluation**

3.18 What karate classification accuracy should a correct implementation
     reach, with what spread over 3 seeds?
3.19 How do walk length and window size move that accuracy (the two
     sweeps), and where do they plateau?
3.20 How does the walk-based embedding compare with Laplacian eigenmaps
     on the same task, and what does the comparison honestly show?

4. Assumptions
--------------

* **Environment (verified in this sandbox):** Python 3.12.16; numpy 2.1.3;
  scipy 1.14.1; scikit-learn 1.5.2; matplotlib 3.9.2; networkx 3.6.1;
  pydantic 2.12.5; pandas 2.2.3. torch/torch_geometric are NOT installed;
  the Node2Vec comparison stays behind a try/except ImportError guard and
  is replaced by our own equivalence checks.
* **Data format:** networkx `Graph` (undirected, unweighted treatment).
  Node order = `list(graph.nodes())`; the vocabulary is nodes in that
  order, embedded as integer indices 0..n-1.
* **Interpretation choice — full softmax:** we train the skip-gram with a
  FULL softmax over the vocabulary (34 nodes for karate, 77 for Les Mis),
  vectorized mini-batch gradient descent (batch 512, lr 1.0 with
  mean-gradient scaling, 30 epochs). The original DeepWalk runs word2vec,
  which uses negative sampling purely for scalability; with a 34-word
  vocabulary negative sampling saves nothing and complicates the lesson.
  Module 07 of this series (LINE) implements negative sampling properly.
* **Interpretation choice — embedding matrix:** the final embedding is
  the AVERAGE of the input and output matrices, (W_in + W_out) / 2, a
  common practical choice (used by GloVe and many word2vec deployments);
  the loss curve and classification use this averaged matrix.
* **Interpretation choice — walk semantics:** walks are truncated at
  exactly `walk_length` nodes (L=10 by default), one node per hop; for an
  isolated start node the walk is the length-1 sequence [node]
  (documented, demonstrated); a walk never repeats restriction is NOT
  imposed (DeepWalk's walks can revisit nodes, like word2vec sentences
  can repeat words).
* **Interpretation choice — Les Miserables weights:** the bundled graph
  is weighted (weight = number of scenes characters share). We treat it
  as UNWEIGHTED: the uniform walker ignores weights, which is the
  faithful reading of the DeepWalk paper and keeps the walker identical
  across datasets. (Using weights as walk-visit probabilities is a valid
  variant we deliberately do not implement.)
* **Classifier protocol:** sklearn LogisticRegression(max_iter=2000) on
  the raw averaged embeddings; 50/50 node splits from seeds 42/43/44;
  accuracy reported as mean over the three splits plus the per-split
  values. Embedding coordinates are sign/rotation-ambiguous across runs
  (the skip-gram objective is invariant to certain rotations), so all
  quality claims are made via the downstream task, never via raw
  coordinates — with fixed seeds our runs are bit-identical anyway
  (asserted in SELF-CHECK).
* **Scope limits:** one graph at a time, CPU-only, no streaming/online
  mode, no skip-gram hyperparameter search beyond the exercise sweeps.
  Full `main()` runs in well under the 120 s budget (measured ~8 s).

5. Source Datasets
------------------

* **Zachary's karate club** — `networkx.karate_club_graph()`. 34 nodes,
  78 undirected edges. Bundled with NetworkX (BSD-3 licensed package);
  originally from W. W. Zachary, "An Information Flow Model for Conflict
  and Fission in Small Groups", Journal of Anthropological Research 33,
  452–473, 1977. Schema: nodes are integers 0..33; node attribute
  `club` in {"Mr. Hi", "Officer"} is the standard 2-class ground truth;
  edges carry an integer `weight` attribute (interaction counts —
  ignored here, we treat the graph as unweighted).
* **Les Miserables co-appearance network** — `nx.les_miserables_graph()`.
  77 nodes, 254 weighted edges. Bundled with NetworkX (BSD-3 licensed
  package); originally from D. E. Knuth, "The Stanford GraphBase: A
  Platform for Combinatorial Computing", ACM Press / Addison-Wesley,
  1993 (the co-appearance data Knuth compiled from Victor Hugo's novel).
  Schema: nodes are character NAMES (strings, e.g. 'Valjean'); edges are
  undirected with integer `weight` = number of chapters in which the two
  characters appear together (ignored here — unweighted treatment, see
  Assumptions). Used for the second-dataset visualization (PCA colored
  by degree, hub structure).

6. Working Code Map
-------------------

* `set_global_seed(seed)` / `section(title)` / `show_figure()` — shared
  helpers (identical pattern in every module of the series).
* `Term`, `Glossary` (pydantic) — jargon registry with `print_glossary()`
  and `lookup(name)`.
* `DeepWalkConfig` (pydantic, strict ints) — walk_length, walks_per_node,
  window, dim, epochs, lr, batch, seed, with explanatory validators
  (walk_length >= 2 with the reason; window/dim/epochs/batch positive;
  non-integer counts rejected by StrictInt with a clear message).
* `UniformRandomWalker` (dataclass) — seeded truncated uniform walks;
  `generate_walks(graph)`; type checks raise TypeError, value checks
  raise ValueError; isolated starts produce [node] walks (documented).
* `SkipGramTrainer` (dataclass) — `build_pairs(walks, node_index)` makes
  (center, context) arrays from the sliding window; `train(...)` runs
  vectorized mini-batch SGD with FULL softmax and records per-epoch mean
  loss; `embedding_` = (W_in + W_out)/2. Zero pairs -> ValueError.
* `classify_embeddings(E, labels, split_seeds)` — fixed 50/50 splits,
  logistic regression, per-split + mean accuracy.
* `walk_edge_coverage(graph, walks)` — equivalence/consistency check:
  fraction of edges that appear as consecutive nodes in some walk, plus
  walk-validity (every consecutive pair is a real edge).
* `happy_path_karate()` — full pipeline + coverage + classification.
* `les_miserables_demo()` — second dataset: walk, train, loss, hub notes.
* `eli5_walkthrough()` — 7-node toy: one walk narrated step by step, its
  co-occurrence pairs listed, one training epoch narrated.
* `demonstrate_edge_cases()` — 9 cases with PASS/FAIL output.
* `make_figures()` — saves the three main figures of section 8.
* `Exercise1Solution`, `Exercise2Solution`, `Exercise3Solution`
  (dataclasses) — `run()` returning pandas DataFrames / printed results,
  `plot()` saving `fig_06_dw_ex*_*.png`.
* `guarded_node2vec_note()` — optional torch_geometric comparison
  (informational when absent) + our own Node2Vec(p=q=1) equivalence
  checks.
* `main()` — drives everything, ends with the SELF-CHECK block.

7. ELI5 Code Walkthrough
------------------------

`eli5_walkthrough()` builds a 7-node toy graph, then narrates DeepWalk one
printed step at a time, as if to a five-year-old: (1) it prints the graph
as "who-can-step-where" lists; (2) it narrates ONE random walk hop by hop
("at node 2 the dice chose neighbor 5..."), showing the walk grow to its
truncation length; (3) it slides a window of size 2 along that walk and
prints every (center, context) pair the walk contributes ("node 2 and
node 5 stood near each other, so they must be similar"); (4) it explains
the training step in words — every node has a secret coordinate, and
after each batch the coordinates of co-walking nodes are nudged together
while a softmax over all 7 candidates decides the "losers"; (5) it trains
the toy skip-gram for a few epochs and prints the loss falling, and (6)
it prints the toy embedding's nearest-neighbor sanity check. Every number
in the narration is computed live by that function — nothing is
hard-coded.

8. Visualization
----------------

All figures are saved to the CURRENT working directory at dpi=150.

* `fig_06_dw_walk_traced.png` — the input (karate, colored by club) with
  one seeded example walk highlighted: walk nodes enlarged, consecutive
  walk positions connected by numbered arrows, the start node starred.
* `fig_06_dw_loss_curve.png` — the processing: training loss per epoch
  with the random-init baseline ln(34) = 3.526 marked; the curve must
  fall below it decisively (it does: 3.53 -> 2.72).
* `fig_06_dw_pca_embeddings.png` — the outcome, two panels: (left) PCA of
  the karate embeddings colored by true club, with the two factions
  visibly separated; (right) PCA of the Les Miserables embeddings colored
  by degree, showing the hub structure (Valjean, Gavroche, Marius...).
* `fig_06_dw_ex1_walk_length.png` — Exercise 1: classification accuracy
  vs walk length {5, 10, 20, 30}.
* `fig_06_dw_ex2_window.png` — Exercise 2: accuracy vs window {1, 2, 3, 5}
  (plus each setting's final loss, not cross-comparable — see Q3.10).
* `fig_06_dw_ex3_laplacian.png` — Exercise 3: DeepWalk vs Laplacian
  eigenmap accuracy on identical splits.

9. Expected Outcomes
--------------------

All numbers below are deterministic given the fixed seeds (walks seeded,
init seeded, SGD shuffles seeded, splits seeded) and were measured in
this environment with exactly this code.

* **Happy path (karate, L=10, R=10, window=3, dim=16, 30 epochs,
  lr=1.0):** 340 walks (34 nodes x 10), every walk exactly length 10
  (karate has no isolated nodes); 16,320 (center, context) pairs.
  Training loss starts at **3.526** (== ln(34), the random-init value —
  asserted) and ends at **2.715** (loss must decrease — asserted).
  Walk validity: 100% of consecutive walk pairs are real edges. Edge
  coverage: **156/156 = 100%** of (both directions of) karate's 78 edges
  appear in at least one walk.
* **Node classification (3 fixed 50/50 splits, seeds 42/43/44):**
  per-split accuracy **[0.88, 0.94, 1.00]**, mean **0.941** (+/- 0.05
  std). The card's suggested "~0.75 +/- 0.10" is a conservative range
  for noisier social datasets; on this small, strongly-assortative graph
  with full softmax and averaged in/out vectors we measure 0.941. Do not
  compare raw coordinates across runs (sign/rotation ambiguity) —
  quality is measured by this downstream task.
* **Les Miserables (77 nodes, 254 edges, unweighted treatment):** loss
  **4.344** (== ln(77)) -> **3.026**; PCA shows the hub-and-cluster
  structure; the highest-degree character is **Valjean (degree 36)**,
  and the top-degree characters (Valjean, Gavroche, Marius, Javert,
  Thenardier) sit at the dense center of the embedding, as expected for
  uniform-walk co-occurrence.
* **Exercise 1 (walk length sweep {5, 10, 20, 30}):** accuracy **0.882,
  0.941, 0.941, 0.922** — rises from 5 to 10 and plateaus; length 30 is
  marginally worse (walks wander into the other community, adding mildly
  contradictory context).
* **Exercise 2 (window sweep {1, 2, 3, 5}):** accuracy **0.922, 0.941,
  0.941, 0.941**; final losses 1.911 / 2.615 / 2.715 / 2.872 (smaller
  windows = fewer, easier context candidates, so LOWER loss but NOT
  better embeddings — loss values are comparable only within one run).
* **Exercise 3 (DeepWalk vs Laplacian eigenmaps, standardized features,
  identical splits):** DeepWalk **0.961** [0.94, 0.94, 1.00] vs
  Laplacian-eigenmap (16 eigenvectors) **0.686** [0.71, 0.59, 0.76].
  Honest caveats printed with the result: karate is tiny, the gap is
  split-dependent, and the raw eigenvector scale hurts the spectral
  baseline badly if features are not standardized (measured 0.353
  unstandardized).
* **Reproducibility (asserted):** re-running the whole pipeline with the
  same seed regenerates bit-identical walks and loss curves.
* **Edge cases:** all 9 demonstrations print PASS (ValueError/TypeError
  as documented; the no-edge graph produces length-1 walks and the
  trainer refuses the resulting empty pair set).
* **Runtime:** the full `main()` finishes in roughly 8-10 s on this
  machine (well under the 120 s budget).

10. Exercises
-------------

**Exercise 1 (walk length sweep).** Regenerate walks and retrain with
walk_length in {5, 10, 20, 30} (everything else fixed) and plot accuracy.
Why does very short walk length underperform, and why does the curve
plateau instead of growing forever? *Hint:* a walk of length L contributes
context pairs only up to L nodes apart; think about how many pairs a
length-5 walk yields versus length-10, and about which nodes a length-30
walk can reach on a graph of diameter ~5.

**Exercise 2 (window sweep).** Sweep window in {1, 2, 3, 5}. Compare
accuracies AND the final losses. Why is the loss ranking the REVERSE of
what a naive "lower loss is better" reading would predict? *Hint:* each
window defines a DIFFERENT prediction task (how many candidate contexts
one center must choose among); count the pairs generated per setting
before comparing any losses.

**Exercise 3 (DeepWalk vs Laplacian eigenmaps).** Compute a spectral
embedding (16 eigenvectors of the unnormalized Laplacian, skipping the
trivial one), standardize features, and run the identical split protocol
on both embeddings. Which wins, and why? *Hint:* the spectral map is a
fixed, unsupervised geometry optimized for reconstruction of the
adjacency structure, while DeepWalk optimizes coordinates for
predicting walk co-occurrence; also remember to standardize BOTH feature
sets — spectral eigenvector scales are arbitrary (measured difference:
0.686 standardized vs 0.353 raw).

Solutions are in the EXERCISE SOLUTIONS section of the code
(`Exercise1Solution`, `Exercise2Solution`, `Exercise3Solution`); the hints
above are deliberately not solutions.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse

import matplotlib

# Headless-safe backend: this sandbox has no DISPLAY, so force the
# non-interactive Agg renderer BEFORE pyplot is imported (unless the user
# explicitly set MPLBACKEND).
if not os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must come after use("Agg"))

from pydantic import BaseModel, Field, field_validator, StrictInt  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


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
        name="DeepWalk",
        eli5="Send a drunk spider crawling over the graph, write down each crawl as a 'sentence', then play word2vec on the sentences.",
        formal_definition="An embedding method (Perozzi et al., KDD 2014) that samples truncated uniform random walks and trains a skip-gram model so nodes co-occurring in walk windows get similar vectors.",
        everyday_example="Learning a city map by writing down random itineraries, then noticing which places keep showing up near each other.",
    ))
    g.add(Term(
        name="Random walk",
        eli5="Stepping from node to node, each time choosing a neighbor completely at random.",
        formal_definition="A Markov chain on the graph whose next node is a uniformly random neighbor of the current node; DeepWalk truncates each walk at a fixed length L.",
        everyday_example="A token blindfolded person wandering a city, choosing each street corner by dice roll.",
    ))
    g.add(Term(
        name="Truncated random walk",
        eli5="A random walk that is stopped after a fixed number of steps.",
        formal_definition="A walk sampled to at most L nodes (here L=10); the truncation localizes co-occurrence statistics to graph distance < L.",
        everyday_example="Deciding in advance to take only ten steps before starting to wander.",
    ))
    g.add(Term(
        name="Skip-gram",
        eli5="A guessing game: given one word (node), guess the words (nodes) that stood near it.",
        formal_definition="A word2vec objective: for each (center, context) pair maximize log softmax over the vocabulary of the context's score given the center's input vector; trained by SGD.",
        everyday_example="'Bread and ... ?' — you guess 'butter' because they co-occur in sentences.",
    ))
    g.add(Term(
        name="Embedding",
        eli5="A secret list of numbers (coordinates) per node, placing similar nodes near each other.",
        formal_definition="A matrix E in R^{n x d} (here d=16) with one row per node, learned so that geometric proximity reflects co-occurrence in random walks.",
        everyday_example="Placing every book in a library on a map so books borrowed together sit close.",
    ))
    g.add(Term(
        name="Co-occurrence window",
        eli5="How many steps to the left and right of a node count as 'standing near it'.",
        formal_definition="The skip-gram context span c: for center position i, all walk positions j with 0 < |i - j| <= c become (center, context) pairs.",
        everyday_example="When deciding who 'sat together' at a long dinner table, do you count two seats away? Three?",
    ))
    g.add(Term(
        name="Softmax",
        eli5="Turn a list of scores into a list of positive probabilities that add up to 1.",
        formal_definition="softmax(s)_j = exp(s_j) / sum_k exp(s_k); the skip-gram predicts its context with a softmax over the whole vocabulary, so its initial loss is ln(|V|) when scores are ~0.",
        everyday_example="Splitting a pie by how loudly each person cheered.",
    ))
    g.add(Term(
        name="Cross-entropy loss",
        eli5="How surprised the model is by the right answer (big surprise = big loss).",
        formal_definition="Loss = -log p(context | center); averaged over pairs per epoch it must fall during training — our main training sanity check.",
        everyday_example="A weather forecaster's embarrassment score when rain they called 'impossible' arrives.",
    ))
    g.add(Term(
        name="Stochastic gradient descent (SGD)",
        eli5="Nudging the coordinates a little bit after each small batch of examples, instead of after seeing everything.",
        formal_definition="Iterative optimization using gradient estimates from random mini-batches; we use batches of 512 pairs with mean-gradient scaling and lr = 1.0.",
        everyday_example="Adjusting your aim after every few darts rather than after the whole game.",
    ))
    g.add(Term(
        name="Negative sampling",
        eli5="Grading only a few wrong answers instead of ALL possible wrong answers, to save time.",
        formal_definition="A word2vec trick that replaces the full softmax with a small sampled contrastive objective, necessary for large vocabularies; NOT used here (34-77 word vocabularies make the full softmax exact and cheap). Module 07 (LINE) implements it.",
        everyday_example="Spot-checking three wrong answers on a quiz instead of re-reading every option.",
    ))
    g.add(Term(
        name="Vocabulary",
        eli5="The fixed list of all the 'words' the model knows — here, the graph's nodes.",
        formal_definition="The node set mapped to indices 0..n-1 (in list(graph.nodes()) order); the softmax dimension equals the vocabulary size.",
        everyday_example="The official Scrabble dictionary: every legal tile sequence, listed once.",
    ))
    g.add(Term(
        name="Node2Vec (p=1, q=1)",
        eli5="A fancier spider whose fancy dials are turned to 'plain random' — at which point it IS DeepWalk.",
        formal_definition="Grover & Leskovec (2016): walks biased by return parameter p and in-out parameter q; setting p = q = 1 recovers the uniform walker, i.e. DeepWalk exactly.",
        everyday_example="A camera with professional dials that, at their default positions, behaves like the auto mode.",
    ))
    g.add(Term(
        name="Laplacian eigenmap",
        eli5="Placing nodes on a map so that connected nodes pull on each other like springs, then reading off the resting shape.",
        formal_definition="A spectral embedding using the bottom non-trivial eigenvectors of the graph Laplacian L = D - A; a fixed, unsupervised geometry (no training), used here as the Exercise 3 baseline.",
        everyday_example="Pin connected strings to a cork board and let them settle.",
    ))
    g.add(Term(
        name="PCA (principal component analysis)",
        eli5="Squeezing 16 coordinates down to 2 so you can draw them on paper.",
        formal_definition="Linear projection onto the top-variance directions; used to visualize embeddings (colors carry the labels, PCA carries no class information).",
        everyday_example="Rating restaurants by their two most distinguishing features to draw a simple map.",
    ))
    g.add(Term(
        name="Edge coverage",
        eli5="Checking which streets the spider walked at least once.",
        formal_definition="The fraction of graph edges that appear as consecutive nodes in at least one sampled walk — our walk-quality / Node2Vec-equivalence consistency check.",
        everyday_example="Highlighting the streets a pizza delivery scooter actually used this week.",
    ))
    return g


# ---------------------------------------------------------------------------
# Configuration (pydantic, strict ints) with real input validation
# ---------------------------------------------------------------------------
class DeepWalkConfig(BaseModel):
    """Configuration for the whole DeepWalk pipeline.

    StrictInt means floats (e.g. walks_per_node=2.5) are REJECTED instead
    of silently truncated — counting 2.5 walks is almost certainly a bug.
    """

    walk_length: StrictInt = 10
    walks_per_node: StrictInt = 10
    window: StrictInt = 3
    dim: StrictInt = 16
    epochs: StrictInt = 30
    lr: float = 1.0
    batch: StrictInt = 512
    seed: StrictInt = 42

    @field_validator("walk_length")
    @classmethod
    def _walk_length(cls, v: int) -> int:
        if v < 2:
            raise ValueError(
                f"walk_length must be >= 2, got {v}. A walk of length {v} is just "
                f"the start node: it contains no consecutive node pairs, so no "
                f"co-occurrence context can ever be extracted from it. (Walks in a "
                f"graph with no edges legitimately come out length-1 because the "
                f"walker is TRUNCATED by the graph, not by this parameter.)"
            )
        return v

    @field_validator("walks_per_node", "window", "dim", "epochs", "batch")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"must be a positive integer (>= 1), got {v}.")
        return v

    @field_validator("lr")
    @classmethod
    def _lr(cls, v: float) -> float:
        if v <= 0.0:
            raise ValueError(f"lr must be positive, got {v}.")
        return float(v)


# ---------------------------------------------------------------------------
# Core classes (dataclasses, trivially constructible, validated)
# ---------------------------------------------------------------------------
@dataclass
class UniformRandomWalker:
    """Seeded truncated uniform random walks.

    generate_walks(graph) returns walks_per_node walks per node, each
    truncated at walk_length nodes. Isolated start nodes produce the
    length-1 walk [node] (documented; see Edge Cases).
    """

    walk_length: int = 10
    walks_per_node: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        # Type validation in the constructor, not just in the demo:
        for name in ("walk_length", "walks_per_node", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(
                    f"{name} must be an int, got {type(value).__name__} "
                    f"({value!r}). Counts and seeds are integers; the pydantic "
                    f"config (StrictInt) rejects floats for the same reason."
                )
        if self.walk_length < 2:
            raise ValueError(
                f"walk_length must be >= 2, got {self.walk_length}: a shorter walk "
                f"has no consecutive pairs, hence no co-occurrence signal."
            )
        if self.walks_per_node < 1:
            raise ValueError(f"walks_per_node must be >= 1, got {self.walks_per_node}.")

    def generate_walks(self, graph: nx.Graph) -> List[List]:
        if not isinstance(graph, nx.Graph):
            raise TypeError(
                f"UniformRandomWalker.generate_walks expects a networkx Graph, "
                f"got {type(graph).__name__}."
            )
        if graph.number_of_nodes() == 0:
            raise ValueError(
                "Cannot walk an empty graph: there are no nodes to start from "
                "and no edges to traverse."
            )
        rng = np.random.default_rng(self.seed)
        walks: List[List] = []
        for _ in range(self.walks_per_node):
            for start in graph.nodes():
                walk = [start]
                current = start
                for _step in range(self.walk_length - 1):
                    neighbors = list(graph.neighbors(current))
                    if not neighbors:
                        break  # isolated node (or reached a dead end): walk ends
                    current = neighbors[int(rng.integers(len(neighbors)))]
                    walk.append(current)
                walks.append(walk)
        return walks


@dataclass
class SkipGramTrainer:
    """Numpy skip-gram with FULL softmax over the vocabulary.

    build_pairs turns walks into (center, context) index arrays using the
    sliding window; train runs mini-batch SGD and records per-epoch mean
    loss; embedding_ is (W_in + W_out)/2.

    NOTE: the original DeepWalk uses word2vec with negative sampling for
    scalability; with 34-77 nodes the full softmax is exact and cheap, and
    negative sampling is implemented in module 07 (LINE).
    """

    dim: int = 16
    window: int = 3
    epochs: int = 30
    lr: float = 1.0
    batch_size: int = 512
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("dim", "window", "epochs", "batch_size", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}: an embedding needs at least one coordinate.")
        if self.window < 1:
            raise ValueError(
                f"window must be >= 1, got {self.window}: with no window, no "
                f"(center, context) pairs exist and there is nothing to learn."
            )
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}.")

    def build_pairs(self, walks: List[List], node_index: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """Sliding-window co-occurrence pairs: for walk position i, all j
        with 0 < |i-j| <= window become (walk[i], walk[j]) pairs."""
        centers: List[int] = []
        contexts: List[int] = []
        w = self.window
        for walk in walks:
            n = len(walk)
            for i in range(n):
                lo, hi = max(0, i - w), min(n, i + w + 1)
                for j in range(lo, hi):
                    if j == i:
                        continue
                    centers.append(node_index[walk[i]])
                    contexts.append(node_index[walk[j]])
        return np.asarray(centers, dtype=np.int64), np.asarray(contexts, dtype=np.int64)

    def train(self, centers: np.ndarray, contexts: np.ndarray,
              vocab: int) -> "SkipGramTrainer":
        centers = np.asarray(centers)
        contexts = np.asarray(contexts)
        if len(centers) == 0:
            raise ValueError(
                "No (center, context) pairs to train on: every walk must have "
                "length >= 2 somewhere in the graph. A graph with no edges "
                "yields only length-1 walks, so the skip-gram has no signal "
                "(all nodes would keep their random initial coordinates)."
            )
        rng = np.random.default_rng(self.seed)
        self.W_in_ = rng.normal(0.0, 0.01, size=(vocab, self.dim))
        self.W_out_ = rng.normal(0.0, 0.01, size=(vocab, self.dim))
        n_pairs = len(centers)
        self.loss_history_: List[float] = []
        for _epoch in range(self.epochs):
            order = rng.permutation(n_pairs)
            total_loss = 0.0
            for s in range(0, n_pairs, self.batch_size):
                idx = order[s: s + self.batch_size]
                c, o = centers[idx], contexts[idx]
                hidden = self.W_in_[c]                     # (B, d)
                scores = hidden @ self.W_out_.T            # (B, V) full softmax
                scores = scores - scores.max(axis=1, keepdims=True)  # stability
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
                total_loss += -np.log(probs[np.arange(len(c)), o] + 1e-12).sum()
                d_scores = probs                           # softmax gradient
                d_scores[np.arange(len(c)), o] -= 1.0      # (B, V)
                batch = len(c)
                # output matrix: every vocab row gets the mean batch gradient
                self.W_out_ -= self.lr * (d_scores.T @ hidden) / batch
                # input matrix: scatter-add (nodes repeat within a batch)
                np.add.at(self.W_in_, c, -self.lr * (d_scores @ self.W_out_) / batch)
            self.loss_history_.append(float(total_loss / n_pairs))
        self.embedding_ = (self.W_in_ + self.W_out_) / 2.0
        return self


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def classify_embeddings(E: np.ndarray, labels: np.ndarray,
                        split_seeds: Sequence[int] = (42, 43, 44),
                        standardize: bool = False) -> Tuple[List[float], float, float]:
    """Logistic regression on embeddings, fixed 50/50 splits, mean accuracy."""
    n = len(labels)
    accs = []
    for s in split_seeds:
        perm = np.random.default_rng(s).permutation(n)
        tr, te = perm[: n // 2], perm[n // 2:]
        F = np.asarray(E, dtype=float)
        if standardize:
            mu, sd = F[tr].mean(axis=0), F[tr].std(axis=0) + 1e-9
            F = (F - mu) / sd
        clf = LogisticRegression(max_iter=2000).fit(F[tr], labels[tr])
        accs.append(float(clf.score(F[te], labels[te])))
    return accs, float(np.mean(accs)), float(np.std(accs))


def walk_edge_coverage(graph: nx.Graph, walks: List[List]) -> Tuple[float, bool]:
    """Consistency check: (coverage fraction, all-walks-are-valid-paths)."""
    real_edges = set()
    for u, v in graph.edges():
        real_edges.add((u, v))
        real_edges.add((v, u))
    walked = set()
    valid = True
    for walk in walks:
        for a, b in zip(walk[:-1], walk[1:]):
            if (a, b) not in real_edges:
                valid = False
            walked.add((a, b))
            walked.add((b, a))
    coverage = len(walked & real_edges) / max(1, len(real_edges))
    return coverage, valid


# ---------------------------------------------------------------------------
# Optional torch / PyG comparison (guarded; NOT installed in this environment)
# ---------------------------------------------------------------------------
def guarded_node2vec_note(graph: nx.Graph, walks: List[List]) -> None:
    """DeepWalk == Node2Vec(p=1, q=1): guarded PyG comparison + our own
    equivalence checks (the absent path is the one exercised here)."""
    try:  # pragma: no cover - exercised only on machines with torch+PyG
        import torch
        from torch_geometric.nn import Node2Vec  # noqa: F401
        print("[pyg] torch_geometric IS installed: training Node2Vec with "
              "p=1, q=1 should reproduce this module's embeddings up to "
              "sign/rotation; compare via a downstream task, not coordinates.")
    except ImportError:
        print("[pyg] torch / torch_geometric not installed (expected in this "
              "environment) — skipping the optional Node2Vec comparison and\n"
              "       running our own equivalence checks instead. DeepWalk IS "
              "Node2Vec with p=q=1 (uniform walker), so the checks that matter\n"
              "       are walk validity and coverage:")
    coverage, valid = walk_edge_coverage(graph, walks)
    print(f"       all sampled walks are valid paths: {valid}")
    print(f"       edge coverage: {coverage:.1%} of the graph's directed edges "
          f"appear in at least one walk (uniform walks on karate should cover "
          f"everything for reasonable parameters)")


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------
def happy_path_karate() -> dict:
    """Full DeepWalk pipeline on karate: walks, training, classification."""
    graph = nx.karate_club_graph()
    labels = np.array([1 if graph.nodes[n]["club"] == "Officer" else 0
                       for n in graph.nodes()])
    cfg = DeepWalkConfig(walk_length=10, walks_per_node=10, window=3,
                         dim=16, epochs=30, lr=1.0, seed=42)

    walker = UniformRandomWalker(cfg.walk_length, cfg.walks_per_node, cfg.seed)
    walks = walker.generate_walks(graph)
    lengths = [len(w) for w in walks]
    print(f"Graph: {graph.number_of_nodes()} nodes / {graph.number_of_edges()} edges.")
    print(f"Generated {len(walks)} walks "
          f"({cfg.walks_per_node} per node x {cfg.walk_length} target length); "
          f"observed lengths: min {min(lengths)}, max {max(lengths)}.")

    coverage, valid = walk_edge_coverage(graph, walks)
    print(f"Walk validity (every step follows a real edge): {valid}")
    print(f"Edge coverage (fraction of edges appearing in >= 1 walk): {coverage:.1%}")

    node_index = {n: i for i, n in enumerate(graph.nodes())}
    trainer = SkipGramTrainer(dim=cfg.dim, window=cfg.window, epochs=cfg.epochs,
                              lr=cfg.lr, batch_size=cfg.batch, seed=cfg.seed)
    centers, contexts = trainer.build_pairs(walks, node_index)
    print(f"Skip-gram pairs from window={cfg.window}: {len(centers):,} "
          f"(center, context) pairs; vocabulary = {len(node_index)} nodes.")
    print(f"Random-init loss should start at ln(34) = {np.log(34):.4f}.")

    trainer.train(centers, contexts, vocab=len(node_index))
    E = trainer.embedding_
    print(f"Training loss: {trainer.loss_history_[0]:.4f} (epoch 1) -> "
          f"{trainer.loss_history_[-1]:.4f} (epoch {cfg.epochs}) — "
          f"decreased: {trainer.loss_history_[-1] < trainer.loss_history_[0]}")
    print(f"Embedding matrix shape: {E.shape} (nodes x dim), finite: "
          f"{np.isfinite(E).all()}")

    accs, mean_acc, spread = classify_embeddings(E, labels)
    print(f"\nNode classification (LogisticRegression, 50/50 splits, seeds "
          f"42/43/44):")
    print(f"  per-split accuracy: {[f'{a:.2f}' for a in accs]}")
    print(f"  mean {mean_acc:.3f} +/- {spread:.3f} (std) — the card's suggested "
          f"~0.75 +/- 0.10 is a conservative range for noisier datasets;")
    print(f"  karate is small and strongly assortative, so we measure higher.")
    return {"graph": graph, "labels": labels, "walks": walks,
            "trainer": trainer, "E": E, "accs": accs, "mean_acc": mean_acc,
            "spread": spread, "coverage": coverage, "valid": valid, "cfg": cfg}


def les_miserables_demo() -> dict:
    """Second dataset: walk, train, and note the hub structure."""
    graph = nx.les_miserables_graph()
    cfg = DeepWalkConfig(walk_length=10, walks_per_node=10, window=3,
                         dim=16, epochs=30, lr=1.0, seed=42)
    walker = UniformRandomWalker(cfg.walk_length, cfg.walks_per_node, cfg.seed)
    walks = walker.generate_walks(graph)
    node_index = {n: i for i, n in enumerate(graph.nodes())}
    trainer = SkipGramTrainer(dim=cfg.dim, window=cfg.window, epochs=cfg.epochs,
                              lr=cfg.lr, batch_size=cfg.batch, seed=cfg.seed)
    centers, contexts = trainer.build_pairs(walks, node_index)
    trainer.train(centers, contexts, vocab=len(node_index))
    E = trainer.embedding_

    degrees = dict(graph.degree())
    top = sorted(degrees.items(), key=lambda kv: -kv[1])[:5]
    print(f"Les Miserables (Knuth 1993): {graph.number_of_nodes()} characters, "
          f"{graph.number_of_edges()} edges (weights IGNORED — unweighted "
          f"treatment, documented in Assumptions).")
    print(f"Generated {len(walks)} walks; trained on {len(centers):,} pairs; "
          f"loss {trainer.loss_history_[0]:.3f} (== ln(77) = {np.log(77):.3f}) "
          f"-> {trainer.loss_history_[-1]:.3f}.")
    print(f"Top-5 degree hubs: " + ", ".join(f"{name} ({deg})" for name, deg in top))
    print("These hubs should anchor the center of the embedding's PCA — see "
          "fig_06_dw_pca_embeddings.png (right panel, colored by degree).")
    return {"graph": graph, "E": E, "trainer": trainer, "walks": walks,
            "degrees": degrees, "cfg": cfg}


# ---------------------------------------------------------------------------
# ELI5 walkthrough on a tiny toy graph (<= 8 nodes)
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    """7-node toy: narrate a walk, its pairs, and one training round."""
    toy = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5), (4, 5),
                    (5, 6)])
    print("Toy town: 7 houses, streets 0-1, 0-2, 1-2, 1-3, 2-4, 3-5, 4-5, 5-6.")
    print("Who can step where:")
    for n in toy.nodes():
        print(f"   house {n} -> neighbors {sorted(toy.neighbors(n))}")
    print("\nWe let the drunk spider start at house 0 and take up to 6 steps,")
    print("rolling a fair die among the neighbors each time (seeded, so this")
    print("narration is reproducible):")
    walker = UniformRandomWalker(walk_length=6, walks_per_node=1, seed=123)
    walk = walker.generate_walks(toy)[0]
    print(f"   the walk it produced: {walk}")

    print("\nNow the word2vec game. Slide a window of size 2 along the walk;")
    print("every pair of houses inside the window 'stood near each other', so")
    print("they must be similar. Pairs contributed by this walk:")
    trainer_toy = SkipGramTrainer(dim=4, window=2, epochs=60, lr=1.0, seed=1)
    node_index = {n: i for i, n in enumerate(toy.nodes())}
    c, o = trainer_toy.build_pairs([walk], node_index)
    pairs_str = ", ".join(f"({walk[i]},{walk[j]})" for i in range(len(walk))
                          for j in range(max(0, i - 2), min(len(walk), i + 3))
                          if i != j)
    print(f"   {pairs_str}")
    print(f"   (that is {len(c)} (center, context) pairs from ONE walk)")

    print("\nEvery house gets a secret 4-number coordinate. Training round:")
    print("  1. pick a pair, say (center=3, context=5) — they co-walked;")
    print("  2. score EVERY house as a possible context of house 3 (softmax);")
    print("  3. nudge house 3's coordinates toward where house 5's are, and")
    print("     push the losers (all other houses) slightly away;")
    print("  4. repeat for thousands of pairs — neighbors keep pulling together.")
    # train on a fuller walk set (4 walks per house) so the toy check is fair
    toy_walks = UniformRandomWalker(walk_length=6, walks_per_node=4, seed=123).generate_walks(toy)
    c_full, o_full = trainer_toy.build_pairs(toy_walks, node_index)
    trainer_toy.train(c_full, o_full, vocab=7)
    print(f"\nToy training loss ({len(c_full)} pairs from {len(toy_walks)} walks): "
          f"{trainer_toy.loss_history_[0]:.3f} -> "
          f"{trainer_toy.loss_history_[-1]:.3f} (fell, as it must).")
    E_toy = trainer_toy.embedding_
    print("\nSanity check: which houses ended up closest to house 5?")
    dists = np.linalg.norm(E_toy - E_toy[node_index[5]], axis=1)
    nearest = [list(toy.nodes())[i] for i in np.argsort(dists)[1:4]]
    print(f"   nearest to house 5: {nearest} (its street neighbors are 3, 4, 6)")
    print("Houses that share streets share coordinates — the whole idea in one check.")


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

    karate = nx.karate_club_graph()

    print("Case 1: empty graph -> ValueError")
    check("empty graph",
          lambda: UniformRandomWalker().generate_walks(nx.Graph()),
          (ValueError,))

    print("Case 2: graph with NO edges -> walks are length-1 [node] (defined),")
    print("        and the trainer refuses the empty pair set -> ValueError")
    no_edges = nx.Graph()
    no_edges.add_nodes_from(range(4))
    walks = UniformRandomWalker(walk_length=5, seed=1).generate_walks(no_edges)
    ok_walks = all(w == [n] for n in range(4) for w in [walks[n]])
    print(f"      walks from the edgeless graph: {walks} (length-1, as documented)")
    results.append(("edgeless graph yields length-1 walks", ok_walks))
    trainer = SkipGramTrainer()
    idx = {n: i for i, n in enumerate(no_edges.nodes())}
    check("trainer on zero pairs", lambda: trainer.train(*trainer.build_pairs(walks, idx), vocab=4),
          (ValueError,))

    print("Case 3: walk_length <= 1 -> ValueError (with the reason)")
    check("walk_length = 1",
          lambda: UniformRandomWalker(walk_length=1).generate_walks(karate),
          (ValueError,))

    print("Case 4: window <= 0 -> ValueError")
    check("window = 0", lambda: SkipGramTrainer(window=0), (ValueError,))

    print("Case 5: dim <= 0 -> ValueError")
    check("dim = 0", lambda: SkipGramTrainer(dim=0), (ValueError,))

    print("Case 6: non-integer counts -> TypeError (dataclass) and pydantic ValidationError")
    check("walks_per_node = 2.5 (dataclass)",
          lambda: UniformRandomWalker(walks_per_node=2.5).generate_walks(karate),
          (TypeError,))
    try:
        DeepWalkConfig(walks_per_node=2.5)
        ok = False
        print("FAIL  pydantic StrictInt accepted 2.5")
    except Exception as exc:
        ok = isinstance(exc, ValueError)  # pydantic ValidationError is a ValueError
        print(f"{'PASS' if ok else 'FAIL'}  pydantic StrictInt rejected 2.5 "
              f"({type(exc).__name__}, a ValueError subclass)")
    results.append(("pydantic StrictInt rejects 2.5", ok))

    print("Case 7: isolated start node -> walk is exactly [node] (documented)")
    iso = nx.Graph()
    iso.add_nodes_from([0, 1, 2])
    iso.add_edge(1, 2)
    walker = UniformRandomWalker(walk_length=4, walks_per_node=2, seed=5)
    walks_iso = walker.generate_walks(iso)
    walks_from_0 = [w for w in walks_iso if w[0] == 0]
    iso_ok = len(walks_from_0) == 2 and all(w == [0] for w in walks_from_0)
    print(f"      walks starting at isolated node 0: {walks_from_0}")
    print(f"      {'PASS' if iso_ok else 'FAIL'}  the isolated node's walk is [0], and its "
          "embedding keeps its random init (no context ever mentions it)")
    results.append(("isolated start node walk is [node]", iso_ok))

    print("Case 8: non-graph input types -> TypeError")
    check("edge list instead of a graph",
          lambda: UniformRandomWalker().generate_walks([(0, 1), (1, 2)]),
          (TypeError,))
    check("numpy array instead of a graph",
          lambda: UniformRandomWalker().generate_walks(np.eye(3)),
          (TypeError,))

    print("Case 9: reproducibility — identical seeds give identical walks and losses")
    g = nx.karate_club_graph()
    w1 = UniformRandomWalker(10, 3, seed=77).generate_walks(g)
    w2 = UniformRandomWalker(10, 3, seed=77).generate_walks(g)
    nidx = {n: i for i, n in enumerate(g.nodes())}
    t1 = SkipGramTrainer(dim=8, epochs=5, seed=9)
    t2 = SkipGramTrainer(dim=8, epochs=5, seed=9)
    t1.train(*t1.build_pairs(w1, nidx), vocab=34)
    t2.train(*t2.build_pairs(w2, nidx), vocab=34)
    ok = (w1 == w2) and np.allclose(t1.loss_history_, t2.loss_history_)
    print(f"      {'PASS' if ok else 'FAIL'}  walks identical: {w1 == w2}; loss curves "
          f"identical: {np.allclose(t1.loss_history_, t2.loss_history_)}")
    results.append(("same seed -> identical walks and losses", ok))

    n_pass = sum(1 for _, ok in results if ok)
    print(f"\nEdge cases: {n_pass}/{len(results)} passed.")
    return n_pass * 100 + len(results)


# ---------------------------------------------------------------------------
# Figures (dpi=150, module-number prefixes, saved to the CURRENT directory)
# ---------------------------------------------------------------------------
def _pca(E: np.ndarray) -> np.ndarray:
    centered = E - E.mean(axis=0)
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ Vt[:2].T


def make_figures(happy: dict, lesmis: dict) -> None:
    graph, walks, E = happy["graph"], happy["walks"], happy["E"]
    labels = happy["labels"]
    pos = nx.spring_layout(graph, seed=42)

    # --- Figure 1: an example walk traced on the graph -----------------------
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    club_colors = ["#1f77b4" if graph.nodes[n]["club"] == "Mr. Hi" else "#d62728"
                   for n in graph.nodes]
    nx.draw_networkx_edges(graph, pos, alpha=0.25, ax=ax)
    nx.draw_networkx_nodes(graph, pos, node_color=club_colors, node_size=140, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=7, ax=ax)
    example = walks[0]  # the first seeded walk (starts at node 0)
    for i, (a, b) in enumerate(zip(example[:-1], example[1:]), start=1):
        ax.annotate("", xy=pos[b], xytext=pos[a],
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6,
                                    connectionstyle="arc3,rad=0.12"))
        mid = (np.array(pos[a]) + np.array(pos[b])) / 2
        ax.text(*mid, str(i), fontsize=8, color="black",
                bbox=dict(boxstyle="circle,pad=0.12", fc="yellow", alpha=0.85))
    ax.scatter([pos[example[0]][0]], [pos[example[0]][1]], marker="*", s=560,
               facecolor="gold", edgecolor="black", zorder=5)
    ax.annotate("start (node 0)", (pos[example[0]][0], pos[example[0]][1]),
                textcoords="offset points", xytext=(-72, 2), fontsize=9)
    ax.set_title(f"Input: karate + one seeded uniform walk (numbers = hop order)\n"
                 f"walk = {example}")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig("fig_06_dw_walk_traced.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: the loss curve --------------------------------------------
    trainer = happy["trainer"]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(range(1, len(trainer.loss_history_) + 1), trainer.loss_history_,
            "-o", ms=3, label="mean training loss per epoch")
    ax.axhline(np.log(34), color="gray", ls=":",
               label=f"random-init baseline ln(34) = {np.log(34):.3f}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss (full softmax, 34-way)")
    ax.set_title(f"Processing: skip-gram training on 16,320 walk pairs\n"
                 f"({trainer.loss_history_[0]:.3f} -> {trainer.loss_history_[-1]:.3f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig_06_dw_loss_curve.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: PCA of embeddings (karate by club, Les Mis by degree) -----
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    pcs = _pca(E)
    for club, color, name in ((0, "#1f77b4", "Mr. Hi"), (1, "#d62728", "Officer")):
        mask = labels == club
        axes[0].scatter(pcs[mask, 0], pcs[mask, 1], c=color, s=60, label=name)
    axes[0].set_title("Outcome: PCA of karate embeddings, colored by TRUE club\n"
                      f"(unsupervised geometry; classification mean acc "
                      f"{happy['mean_acc']:.2f})")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    lm_graph, lm_E = lesmis["graph"], lesmis["E"]
    lm_pcs = _pca(lm_E)
    lm_deg = np.array([lm_graph.nodes[n]["degree"] if False else lm_graph.degree(n)
                       for n in lm_graph.nodes()], dtype=float)
    sc = axes[1].scatter(lm_pcs[:, 0], lm_pcs[:, 1], c=lm_deg, cmap="viridis",
                         s=40 + 14 * lm_deg)
    top_hub = max(lm_graph.nodes(), key=lambda n: lm_graph.degree(n))
    hub_idx = list(lm_graph.nodes()).index(top_hub)
    axes[1].annotate(f"{top_hub} (deg {lm_graph.degree(top_hub)})",
                     (lm_pcs[hub_idx, 0], lm_pcs[hub_idx, 1]),
                     textcoords="offset points", xytext=(8, -4), fontsize=9)
    fig.colorbar(sc, ax=axes[1], label="node degree")
    axes[1].set_title("Outcome: PCA of Les Miserables embeddings, colored by degree\n"
                      "(hubs anchor the walk co-occurrence structure)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig_06_dw_pca_embeddings.png", dpi=150)
    plt.close(fig)

    print("Saved figures: fig_06_dw_walk_traced.png, fig_06_dw_loss_curve.png,")
    print("               fig_06_dw_pca_embeddings.png")
    show_figure()


# ===========================================================================
# EXERCISE SOLUTIONS (hints only appeared in docstring section 10)
# ===========================================================================
@dataclass
class Exercise1Solution:
    """Sweep walk_length in {5, 10, 20, 30}; everything else fixed."""

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        labels = np.array([1 if self.graph.nodes[n]["club"] == "Officer" else 0
                           for n in self.graph.nodes()])
        rows = []
        for L in (5, 10, 20, 30):
            walker = UniformRandomWalker(walk_length=L, walks_per_node=10, seed=42)
            walks = walker.generate_walks(self.graph)
            nidx = {n: i for i, n in enumerate(self.graph.nodes())}
            trainer = SkipGramTrainer(dim=16, window=3, epochs=30, seed=42)
            trainer.train(*trainer.build_pairs(walks, nidx), vocab=34)
            accs, mean_acc, _ = classify_embeddings(trainer.embedding_, labels)
            rows.append({"walk_length": L, "n_pairs": len(trainer.build_pairs(walks, nidx)[0]),
                         "accuracy": mean_acc,
                         "per_split": [round(a, 2) for a in accs]})
        self.table_ = pd.DataFrame(rows)
        print(self.table_.to_string(index=False))
        print("\nReading: short walks starve the skip-gram of pairs (see the")
        print("n_pairs column) and localize context too much; length 10-20 is")
        print("the plateau on karate (diameter ~5, so 30 hops already crosses")
        print("the whole graph and adds mildly contradictory context — 30 is")
        print("marginally WORSE than 20).")
        return self.table_

    def plot(self) -> None:
        t = self.table_
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        ax.plot(t["walk_length"], t["accuracy"], "-o")
        ax.set_xlabel("walk length L")
        ax.set_ylabel("classification accuracy (mean of 3 splits)")
        ax.set_title("Exercise 1: accuracy vs walk length\n(R=10, window=3, dim=16 fixed)")
        ax.set_ylim(0.5, 1.05)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("fig_06_dw_ex1_walk_length.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_06_dw_ex1_walk_length.png")


@dataclass
class Exercise2Solution:
    """Sweep window in {1, 2, 3, 5}; compare accuracies AND losses."""

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        labels = np.array([1 if self.graph.nodes[n]["club"] == "Officer" else 0
                           for n in self.graph.nodes()])
        walker = UniformRandomWalker(walk_length=10, walks_per_node=10, seed=42)
        walks = walker.generate_walks(self.graph)
        rows = []
        for w in (1, 2, 3, 5):
            nidx = {n: i for i, n in enumerate(self.graph.nodes())}
            trainer = SkipGramTrainer(dim=16, window=w, epochs=30, seed=42)
            c, o = trainer.build_pairs(walks, nidx)
            trainer.train(c, o, vocab=34)
            accs, mean_acc, _ = classify_embeddings(trainer.embedding_, labels)
            rows.append({"window": w, "n_pairs": len(c),
                         "final_loss": trainer.loss_history_[-1],
                         "accuracy": mean_acc,
                         "per_split": [round(a, 2) for a in accs]})
        self.table_ = pd.DataFrame(rows)
        print(self.table_.to_string(index=False))
        print("\nReading: accuracy is flat-ish (0.92-0.94) across windows —")
        print("karate's signal is local, so window 1 already suffices. But the")
        print("LOSSES are NOT comparable across rows: each window defines a")
        print("different prediction task (a 7-way-ish easy choice at window 1")
        print("vs a 34-way broader choice at window 5), and fewer pairs at")
        print("small windows make each epoch easier. Lower loss here does NOT")
        print("mean a better embedding — only within ONE training run is the")
        print("loss curve a quality signal.")
        return self.table_

    def plot(self) -> None:
        t = self.table_
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        ax.plot(t["window"], t["accuracy"], "-o", label="accuracy (higher = better)")
        ax.set_xlabel("window size c")
        ax.set_ylabel("classification accuracy")
        ax.set_ylim(0.5, 1.05)
        ax2 = ax.twinx()
        ax2.plot(t["window"], t["final_loss"], "--s", color="crimson",
                 label="final loss (NOT comparable across windows)")
        ax2.set_ylabel("final training loss", color="crimson")
        ax.set_title("Exercise 2: accuracy vs window size\n(the loss ranking is task-mixing, not embedding quality)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("fig_06_dw_ex2_window.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_06_dw_ex2_window.png")


@dataclass
class Exercise3Solution:
    """DeepWalk embeddings vs Laplacian eigenmaps on the identical task."""

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        labels = np.array([1 if self.graph.nodes[n]["club"] == "Officer" else 0
                           for n in self.graph.nodes()])
        nodes = list(self.graph.nodes())
        walker = UniformRandomWalker(walk_length=10, walks_per_node=10, seed=42)
        walks = walker.generate_walks(self.graph)
        nidx = {n: i for i, n in enumerate(nodes)}
        trainer = SkipGramTrainer(dim=16, window=3, epochs=30, seed=42)
        trainer.train(*trainer.build_pairs(walks, nidx), vocab=34)
        E = trainer.embedding_

        # Laplacian eigenmaps: bottom non-trivial eigenvectors (dense eigh —
        # the graph has 34 nodes; scipy eigsh is overkill here).
        A = nx.to_scipy_sparse_array(self.graph, nodelist=nodes,
                                     format="csr").astype(float)
        deg = np.asarray(A.sum(axis=1)).ravel()
        laplacian = np.diag(deg) - A.toarray()
        eigvals, eigvecs = np.linalg.eigh(laplacian)
        F = eigvecs[:, 1:17]  # skip the trivial constant eigenvector

        accs_dw, mean_dw, _ = classify_embeddings(E, labels, standardize=True)
        accs_lap, mean_lap, _ = classify_embeddings(F, labels, standardize=True)
        self.table_ = pd.DataFrame({
            "method": ["DeepWalk (walk co-occurrence)", "Laplacian eigenmap (spectral)"],
            "accuracy": [mean_dw, mean_lap],
            "per_split": [[round(a, 2) for a in accs_dw],
                          [round(a, 2) for a in accs_lap]],
        })
        print(self.table_.to_string(index=False))
        _, mean_lap_raw, _ = classify_embeddings(F, labels, standardize=False)
        print(f"\nDeepWalk wins on this task ({mean_dw:.3f} vs {mean_lap:.3f}, both")
        print("standardized with train statistics, identical splits). Caveats,")
        print("honestly: karate is tiny so the gap is split-dependent; the")
        print(f"spectral baseline collapses to {mean_lap_raw:.3f} WITHOUT standardization")
        print("(eigenvector scales are arbitrary — always scale spectral");
        print("features); and the Fiedler VECTOR alone separates the clubs at")
        print("~0.97 by sign, which reminds us the geometry is fine — it is the")
        print("16-dim readout on 17 training samples that is fragile. DeepWalk's")
        print("advantage is that its geometry is optimized for a prediction task,")
        print("so a plain linear readout can exploit it directly.")
        return self.table_

    def plot(self) -> None:
        t = self.table_
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
        axes[0].bar(t["method"], t["accuracy"],
                    color=["#1f77b4", "#ff7f0e"])
        axes[0].set_ylabel("accuracy (mean of 3 fixed splits)")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_title("Exercise 3: DeepWalk vs Laplacian eigenmaps")
        for i, (m, a) in enumerate(zip(t["method"], t["accuracy"])):
            axes[0].text(i, a + 0.02, f"{a:.3f}", ha="center")
        # side-by-side PCA geometry for intuition
        nodes = list(self.graph.nodes())
        walker = UniformRandomWalker(10, 10, seed=42)
        walks = walker.generate_walks(self.graph)
        nidx = {n: i for i, n in enumerate(nodes)}
        tr = SkipGramTrainer(dim=16, window=3, epochs=30, seed=42)
        tr.train(*tr.build_pairs(walks, nidx), vocab=34)
        pcs = _pca(tr.embedding_)
        labels = np.array([1 if self.graph.nodes[n]["club"] == "Officer" else 0
                           for n in nodes])
        A = nx.to_scipy_sparse_array(self.graph, nodelist=nodes,
                                     format="csr").astype(float)
        deg = np.asarray(A.sum(axis=1)).ravel()
        w_, U_ = np.linalg.eigh(np.diag(deg) - A.toarray())
        spectral_pcs = U_[:, 1:3]  # Fiedler map
        for club, color, name in ((0, "#1f77b4", "Mr. Hi"), (1, "#d62728", "Officer")):
            axes[1].scatter(pcs[labels == club, 0], pcs[labels == club, 1],
                            c=color, s=45, label=f"DeepWalk / {name}", marker="o")
        for club, color, name in ((0, "#9ecae1", ""), (1, "#fc9671", "")):
            axes[1].scatter(spectral_pcs[labels == club, 0] * 30,
                            spectral_pcs[labels == club, 1] * 30,
                            c=color, s=45, marker="^",
                            label=f"spectral / {name or 'club'}" if name else "")
        axes[1].set_title("PCA of DeepWalk (circles, x30-scaled spectral triangles)")
        axes[1].set_xlabel("PC1 / eigenvector 1 (scaled)")
        axes[1].set_ylabel("PC2 / eigenvector 2 (scaled)")
        axes[1].legend(fontsize=7)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("fig_06_dw_ex3_laplacian.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_06_dw_ex3_laplacian.png")


# ---------------------------------------------------------------------------
# main(): drives everything, ends with assert-based SELF-CHECK
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    set_global_seed(42)
    print("=" * 78)
    print("Module 06 — DeepWalk: Random-Walk Embeddings with Skip-Gram")
    print("=" * 78)

    section("GLOSSARY")
    build_glossary().print_glossary()

    section("GUARDED PYG NOTE + NODE2VEC(p=1,q=1) EQUIVALENCE CHECKS")
    guarded_node2vec_note(nx.karate_club_graph(),
                          UniformRandomWalker(10, 2, seed=42).generate_walks(nx.karate_club_graph()))

    section("HAPPY PATH: DeepWalk on the karate club")
    happy = happy_path_karate()

    section("SECOND DATASET: Les Miserables (unweighted treatment)")
    lesmis = les_miserables_demo()

    section("ELI5 WALKTHROUGH (7-house toy town)")
    eli5_walkthrough()

    section("EDGE CASES & FAILURE SCENARIOS")
    edge_code = demonstrate_edge_cases()  # encodes pass/total counts

    section("FIGURES")
    make_figures(happy, lesmis)

    section("EXERCISE SOLUTIONS")
    print("--- Exercise 1: walk length sweep ---")
    ex1 = Exercise1Solution()
    ex1.run()
    ex1.plot()
    print("\n--- Exercise 2: window sweep ---")
    ex2 = Exercise2Solution()
    ex2.run()
    ex2.plot()
    print("\n--- Exercise 3: DeepWalk vs Laplacian eigenmaps ---")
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

    trainer, E = happy["trainer"], happy["E"]
    check(f"training loss decreased ({trainer.loss_history_[0]:.3f} -> "
          f"{trainer.loss_history_[-1]:.3f})",
          trainer.loss_history_[-1] < trainer.loss_history_[0])
    check(f"initial loss equals the random-init baseline ln(34) within 0.05 "
          f"(measured {trainer.loss_history_[0]:.4f})",
          abs(trainer.loss_history_[0] - np.log(34)) < 0.05)
    check(f"embedding shape is (34, 16) and finite",
          E.shape == (34, 16) and bool(np.isfinite(E).all()))
    check(f"every sampled walk is a valid path in the graph", happy["valid"])
    check(f"edge coverage is 100% (every edge appears in >= 1 walk; "
          f"measured {happy['coverage']:.1%})", happy["coverage"] == 1.0)
    check(f"classification accuracy in a sane band: mean {happy['mean_acc']:.3f} "
          f">= 0.75 with every split >= 0.65",
          happy["mean_acc"] >= 0.75 and min(happy["accs"]) >= 0.65)
    lm_trainer = lesmis["trainer"]
    check(f"Les Mis loss decreased ({lm_trainer.loss_history_[0]:.3f} -> "
          f"{lm_trainer.loss_history_[-1]:.3f}) and started at ln(77)",
          lm_trainer.loss_history_[-1] < lm_trainer.loss_history_[0]
          and abs(lm_trainer.loss_history_[0] - np.log(77)) < 0.05)
    check("Exercise 3: DeepWalk beats the spectral baseline on the identical task "
          f"({ex3.table_['accuracy'].iloc[0]:.3f} vs {ex3.table_['accuracy'].iloc[1]:.3f})",
          ex3.table_["accuracy"].iloc[0] > ex3.table_["accuracy"].iloc[1])
    n_edge_pass, n_edge_total = edge_code // 100, edge_code % 100
    check(f"all edge cases behaved as documented ({n_edge_pass}/{n_edge_total})",
          n_edge_pass == n_edge_total)

    print(f"\nSELF-CHECK PASSED ({n_pass}/{n_total})")
    print(f"Total runtime: {time.perf_counter() - t0:.2f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
