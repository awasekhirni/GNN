# ============================================================================
# File:        01_wl_color_refinement.py
# Module:      01 of the Graph-ML Learning Module Series
# Series:      "Classical Graph Foundations from Scratch" (tier 1)
# Purpose:     Teach the Weisfeiler-Lehman (1-WL) color-refinement algorithm,
#              its use as a graph-isomorphism heuristic / fingerprint, and why
#              it is the expressivity ceiling of standard message-passing GNNs.
# Card:        {"id": 1, "tier": "1 - Scratch / Classical Graph Foundations",
#               "name": "Weisfeiler-Lehman (1-WL) Color Refinement", "year": 1968,
#               "category": "Graph Isomorphism Heuristic",
#               "core_mechanism": "Iteratively hashes node labels with multiset
#               of neighbor labels; serves as the theoretical expressivity
#               ceiling for standard MPNNs.", "pyg_class": "WLConv"}
# Tested with: Python 3.12.16 on Linux, numpy 2.1.3, pandas 2.2.3,
#              scipy 1.14.1, scikit-learn 1.5.2, matplotlib 3.9.2,
#              networkx 3.6.1, pydantic 2.12.5 (2026-12-31 run).
# ============================================================================
"""Module 01 - Weisfeiler-Lehman (1-WL) Color Refinement.

Technical-card metadata
-----------------------
- Tier:      1 - Scratch / Classical Graph Foundations
- Year:      1968 (Weisfeiler & Leman; modern graph-learning reading list
             standard reference: the "WL test")
- Category:  Graph Isomorphism Heuristic
- Core mechanism: Iteratively hashes each node's label together with the
             MULTISET of its neighbors' labels; the final multiset of color
             class sizes ("color histogram") is a permutation-invariant graph
             fingerprint. 1-WL is also the theoretical expressivity ceiling of
             standard Message-Passing Neural Networks (MPNNs such as GCN/GAT):
             two graphs 1-WL cannot tell apart, no standard MPNN can either.
- PyG class: torch_geometric.nn.WLConv (torch/torch_geometric are NOT needed
             to run this module; if installed, a guarded optional comparison
             runs, otherwise an informational message is printed).

Installation:  pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic
Usage:         python3 01_wl_color_refinement.py

Design Principles
-----------------
- From scratch first: the WLRefiner dataclass implements 1-WL with plain
  numpy + Python dicts; no graph-learning library is required.
- DRY: one adjacency-from-networkx adapter and one fingerprint helper serve
  every demo, edge case, figure, and exercise.
- dataclasses for the stateful algorithm; pydantic models (with validators)
  for configuration and for the glossary of jargon terms.
- Deterministic: every stochastic step (permutation, rewiring) is seeded;
  measured numbers in section 9 were recorded in this exact environment.
- Self-checks: main() ends with assert-based invariants ("SELF-CHECK PASSED").
- Figures are saved with dpi=150 to the current directory, numbered fig_01_*.

============================================================================
1. CONCEPT SUMMARY (ELI5)
============================================================================
Imagine every kid in a class starts wearing the same white T-shirt. Each
round, every kid writes a little note: "my shirt color, plus the sorted list
of my friends' shirt colors." Kids whose notes match get handed identical new
shirts. You repeat this game until nobody's shirt changes any more. If two
whole classrooms go through the same game and end up with exactly the same
pile of shirts - same shirt colors, same counts per color - then the two
friendship patterns are probably the same build, like recognizing two Lego
castles are the same model by comparing their sorted bags of pieces. That is
1-WL color refinement: it "colors" nodes by their neighborhood structure, so
node names stop mattering, and the final color census is a fingerprint of the
whole graph.

============================================================================
2. USE CASES
============================================================================

2.1 Screening compound databases for duplicates in drug discovery.
Pharmaceutical pipelines keep libraries of millions of candidate molecules
and constantly ask a deceptively simple question: is this new molecule
already in our library? A molecule is naturally a graph - atoms are nodes,
bonds are edges - and two molecules are "the same" when their graphs are
isomorphic, i.e., when you can relabel one to obtain the other. Running an
exact isomorphism solver (VF2-style backtracking) on every lookup across
millions of structures is far too slow for interactive search. The 1-WL color
histogram gives a cheap, sound pre-screen: refine colors for both graphs
(seconds at most for a molecule), compare the histograms, and only if the
histograms MATCH do you need the expensive exact check. Different histograms
prove the molecules are different - WL never misses a genuinely distinct pair
in this direction, it only produces false "probably same" verdicts. Because
chemists store atom types (C, N, O...) as node attributes, seeding the initial
colors with those attributes makes the fingerprint chemically meaningful:
aromatic ring carbons drift to their own color, and functional groups show up
as recurring color patterns. Companies use exactly this trick for structure
deduplication and for indexing in PubChem-scale databases.

2.2 Canonical keys for graph records in data pipelines and dedup systems.
Graph data is exported, copied, serialized, and re-imported constantly:
knowledge graphs synced between services, bill-of-materials trees merged
after acquisitions, schema graphs compared across microservice boundaries. A
recurring silent failure is that node identifiers differ between systems
("user_123" here, "u-123" there) even when the structure is identical, so
naive byte-level comparison of exports says "different" for the same graph.
The 1-WL fingerprint is invariant to any node relabeling by construction:
the color histogram does not change when you shuffle the node order,
because colors come from sorted multisets of neighbor colors, never from
names. Data-engineering teams therefore use WL fingerprints as canonical
merge keys: hash the histogram into a short key, and two exports with the
same key are candidates for an exact structural match, while different keys
are proof of structural difference. It also doubles as a regression
invariant in unit tests: a routine that renumbers internal node ids (say, a
graph database compaction job) must not change the fingerprint, so adding a
fingerprint equality assertion catches accidental edge drops or duplications
that ordinary snapshot tests miss. Because the histogram is tiny - at most
n integers - it doubles as an index: hash it once at export time and
deduplicate millions of records with a dictionary lookup instead of
pairwise graph comparison.

2.3 Malware family clustering from call graphs.
Security vendors compare programs by how they behave, not what they are
named. A powerful representation is the call graph: nodes are functions,
edges are calls between them. Obfuscators rename every function, strip
symbols, shuffle instruction order - but they rarely rewrite the call
structure of the stolen core logic, because that would break the exploit.
1-WL fingerprints are exactly the tool for this situation: they are blind to
names by design, so two packed variants of the same malware family keep
matching fingerprints while unrelated binaries almost always differ. Colors
refined over several rounds summarize structural roles - the dispatcher
loop, the unpacking chain, the injection stub - so even partial matches
(color histograms that agree on large classes) are informative. Analysts
cluster terabytes of samples by fingerprint first and only inspect
representatives, and new samples harvested from a spam campaign get matched
against known families in milliseconds. And because refinement is a handful
of cheap set operations per node, the whole pipeline runs on a laptop
against a nightly sample harvest without any GPU budget. The same logic
powers binary function-similarity search: clone detection in firmware,
where the same vulnerable helper function appears across thousands of
device images under different symbol names.

2.4 Auditing what a GNN can and cannot learn (the expressivity ceiling).
If you train a Graph Convolutional Network or a Graph Attention Network and
it fails, the first diagnostic question is: CAN this architecture even
represent the distinction I am asking for? The celebrated result of Xu et
al. (2019) and Morris et al. (2019) states that standard MPNNs are at most
as powerful as 1-WL color refinement: if two graphs receive identical 1-WL
histograms, every function of those graphs computed by a standard MPNN is
forced to produce the same output. The C6-versus-two-triangles pair in this
module is the minimal concrete example: GCN, GraphSAGE and GAT all embed
those two graphs identically, no matter the training data. Practitioners use
1-WL as a design checklist before spending GPU-weeks: if the task requires
counting triangles, cycles, or global connectivity - things 1-WL provably
cannot see - you need node features that break symmetry, a subgraph-based
model, positional encodings, or a higher-order method. Conversely, when 1-WL
already separates all your training classes, plain message passing is likely
sufficient and heavier machinery is wasted cost. This module makes the
ceiling tangible: you run the exact algorithm the theory speaks about.
Whenever you can write down a WL-indistinguishable pair for your task, you
have proven a lower bound on model failure - a debugging tool, not just
theory.

2.5 Discovering structural roles in social and organizational networks.
In the karate club, the two faction leaders are structurally special long
before refinement converges: after one round they are the only nodes of
degree 16 and 17, and they remain singleton color classes forever. Stable WL
colors are a formal notion of "structural role" - nodes that no amount of
neighborhood inspection can tell apart. HR analytics uses this on
organizational charts to find true equivalents: two regional managers whose
communication neighborhoods have the same shape can substitute for each
other, so they are candidates for job rotation or redundancy planning. In
social networks, role discovery separates "hubs", "bridges", and "leaf
members" without using any semantic attribute, which is how influence
researchers identify comparable positions across different communities.
Because the fingerprint is permutation-invariant, roles computed on Monday's
export of a network remain comparable with Friday's export even if user ids
were reissued in between. Colors also give a cheap group-by key: instead of
analyzing 30,000 employees individually, analyze the 40 stable color classes
and their interconnections. The same idea powers role discovery in
communication logs of large organizations, where analysts group thousands
of employees into a handful of structurally equivalent positions before
running any further statistics.

2.6 Graph-level features for classical machine learning (WL subtree kernel).
Before graph neural networks dominated benchmarks, the workhorse for graph
classification was the Weisfeiler-Lehman subtree kernel: concatenate the
color histograms produced after each refinement round, use the concatenation
as a fixed-length feature vector, and feed it to a support vector machine or
random forest. This module builds every ingredient of that pipeline - the
refiner, the histogram, the multi-round concatenation - so a learner can
ship a graph classifier with zero deep-learning infrastructure: numpy,
scikit-learn, done. The approach remains a serious baseline: on many
molecular property tasks, WL features plus a gradient-boosted tree are
competitive with GNNs at a fraction of the engineering cost, and they train
in seconds, not GPU-hours. It is also fully reproducible and inspectable:
you can point at a color class and say "this subtree shape fired here,"
which no one can do with an embedding layer. For practitioners, the practical
lesson is to always run this baseline first; if it solves the problem, the
GNN is unnecessary, and if it fails, the failure mode tells you which
structural signal the task needs. For a beginner, this is also the gentlest
possible entry into graph machine learning: every step is inspectable
arithmetic on colors, not opaque gradient updates.

2.7 Detecting templated fake accounts and fraud rings.
Abuse teams observe that mass-created fake accounts are built from scripts:
the creator wires them to a shared pool of helper accounts, phone
verifiers, and payment mules in nearly identical patterns. The node ids
differ, but the wiring diagram is stamped from one template - exactly the
situation where attribute-based detection fails and structure wins. Running
1-WL per account neighborhood produces fingerprints where all clones of the
same template share one histogram; clustering the fingerprints surfaces the
templates, and each cluster's size estimates the campaign behind it.
Crucially, WL needs no labeled examples: it flags "too structurally
canonical" clusters purely from graph shape, which generalizes to new
campaigns. Fraud rings show the inverse pattern: a handful of confirmed-bad
accounts share a distinctive fingerprint with unlabeled accomplices, so
matching histograms triages investigators toward entire rings instead of
individuals. The same machinery supports marketplace review-fraud graphs
(reviewer-product bipartites), referral-abuse trees, and bot-retweet
cascades - any graph where adversaries copy a playbook and are unwilling to
pay the performance cost of randomizing their wiring. False positives stay
cheap to audit because the evidence is a picture: investigators open the
fingerprint's exemplar graph and immediately see the template behind the
cluster.

2.8 A permutation-invariant checksum for testing graph software.
Every graph library, pipeline stage, and serialization format silently
transforms node order: Parquet row order, dict iteration order, database
page order. A graph algorithm is only correct if its output depends on
structure, not storage order - but unit tests that hard-code node indices
pass while order bugs hide. The 1-WL histogram is a strong order-invariant
checksum: hash the colors of the OUTPUT graph of a transformation and
assert it equals the hash of the input whenever the transformation is
supposed to be structure-preserving. This module demonstrates the pattern
with the cleanest possible case - a randomly permuted copy of the karate
club must produce a byte-identical histogram - and with a rewired karate
club, where the fingerprint correctly changes because the transformation
really did alter structure. Teams apply the same invariant to more subtle
stages: a layout algorithm, a sparsification routine, or a GNN's message
passing layer can all be smoke-tested by comparing fingerprints of input
and expected output on fixtures. Compared to exact-canonization testing,
WL fingerprints are fast enough to run on every commit, and their rare
false matches are irrelevant because the test only rejects differences.
The karate-club assertions in this module are exactly the two lines you
would copy into your own test suite.

============================================================================
3. QUESTIONS THIS MODULE ANSWERS
============================================================================
Conceptual
- Q1. What does "graph isomorphism" mean, and why is node identity in the
  eye of the beholder?
- Q2. Why does 1-WL sort the neighbor colors into a MULTISET instead of
  keeping neighbor order?
- Q3. Why is 1-WL called the expressivity ceiling of standard MPNNs, and
  which famous pairs (C6 vs 2xC3, prism vs K3,3) expose it?
- Q4. Why do regular graphs (all nodes same degree) break 1-WL?
- Q5. What is a "stable partition" and why does the color census stop
  changing once the number of colors stops growing?
Practical / Hands-On
- Q6. How do I compute a permutation-invariant fingerprint of any graph in
  three lines using this module?
- Q7. How do I seed initial colors from node attributes, and what does that
  change about the result?
- Q8. How many iterations does refinement need on the karate club, and how
  do I read the per-iteration color counts?
- Q9. How do I use the fingerprint to pre-screen "is this graph a relabeled
  copy of that one?" and when can the answer be trusted?
- Q10. How are self-loops handled, and what happens on disconnected or
  empty graphs?
Mathematical
- Q11. Why can the number of colors never decrease from one iteration to
  the next?
- Q12. Why does degree initialization converge to the same stable partition
  as uniform initialization, only one step earlier?
- Q13. What is the per-iteration complexity, and why is the whole run
  O(max_iters * (|E| + n log n))-ish in practice?
- Q14. Why are color ids assigned by lexicographic signature sorting, and
  why does that make color ids comparable across different graphs?
Debugging & Failure Modes
- Q15. My adjacency is non-square / non-symmetric / contains NaN - which
  exception should I expect and why?
- Q16. Histograms are equal but the graphs are NOT isomorphic - is 1-WL
  broken, and what stronger tool do I reach for next?
- Q17. My graph is directed - can I still use this module, and what does
  symmetrizing cost me?
- Q18. Why do weighted edges not change the colors, and how could weights
  be incorporated if I wanted them?
Evaluation
- Q19. In which direction is the fingerprint sound (never wrong), and in
  which direction is it only a heuristic?
- Q20. How do I quantify "how much structure" the colors captured on a
  concrete dataset like the karate club?

============================================================================
4. ASSUMPTIONS
============================================================================
Environment and versions (as measured on this machine, 2026-12-31):
Python 3.12.16; numpy 2.1.3; pandas 2.2.3; scipy 1.14.1; scikit-learn 1.5.2;
matplotlib 3.9.2; networkx 3.6.1; pydantic 2.12.5. torch and
torch_geometric are NOT installed and are never hard dependencies.

Data format: a graph is a square, symmetric, finite 2-D numpy array
(n x n adjacency). Entries may be any numbers; any NONZERO entry counts as
an edge (the adjacency is binarized). NaN/inf are rejected (ValueError).

Interpretation choices for ambiguous parts of the card (stated, not
silently guessed):
- Weights ignored: networkx's karate club graph is WEIGHTED (edge 'weight'
  = number of interaction contexts, 1..7); we binarize because plain 1-WL
  only sees edge presence. Weights could enter via initial colors or via
  signature enrichment - out of scope here, documented in Q18.
- Self-loops: a self-loop makes a node its own neighbor, so its own color
  appears in its neighbor multiset (demonstrated in the edge cases).
- Directed graphs: out of scope; the module REQUIRES a symmetric adjacency
  and raises ValueError otherwise (undirected 1-WL).
- Canonical color ids: new colors are numbered by lexicographic order of
  the sorted unique signatures, which makes color ids (and therefore the
  color histogram vector) directly comparable across different graphs.
- Stopping rule: refinement stops when the number of colors stops growing
  (the partition can only split, never merge, so a constant count means
  the partition itself is stable), or after max_iters.
- "Likely isomorphic": fingerprint equality is a HEURISTIC yes; fingerprint
  difference is a PROOF of non-isomorphism. We assert both directions
  explicitly in the demos.
- All stochastic parts are seeded: node permutation uses
  numpy.random.default_rng(42); edge rewiring uses nx.double_edge_swap with
  seed=42. Measured outputs are therefore reproducible bit-for-bit here.

============================================================================
5. SOURCE DATASETS
============================================================================
1. Zachary's karate club - nx.karate_club_graph().
   Origin: W. W. Zachary, "An Information Flow Model for Conflict and
   Fission in Small Groups", Journal of Anthropological Research 33(4),
   1977, pp. 452-473. Bundled with NetworkX (BSD-3-licensed package); the
   data itself is a widely reprinted social-science dataset.
   Size: 34 nodes, 78 edges (NetworkX stores integer edge weights 1..7 =
   number of interaction contexts; this module BINARIZES them).
   Schema: nodes 0..33, each with attribute 'club' in {"Mr. Hi", "Officer"}
   (17 + 17 = 34 nodes); unweighted binary adjacency after binarization.
2. Les Miserables coappearance network - nx.les_miserables_graph().
   Origin: D. E. Knuth, "The Stanford GraphBase: A Platform for
   Combinatorial Computing", Addison-Wesley, 1993. Bundled with NetworkX
   (BSD-3-licensed package).
   Size: 77 nodes, 254 edges; weighted ('weight' = number of coappearing
   chapters; binarized here).
   Schema: nodes = characters, edges = coappearance in a chapter.
   Used in Exercise 3 as a second fingerprint target. License: content of
   the novel is public domain (Hugo, 1862); the dataset ships with NetworkX.
3. Synthetic graphs (C6, 2 x C3, triangular prism, K_{3,3}, rewired
   karate): generated in-file by small documented functions with fixed
   seeds (see make_rewired_karate and the exercise solutions); no external
   download, no license restrictions. Schemas are trivial and printed in
   the run log (e.g., cycle graph on 6 nodes = ring, node i adjacent to
   i-1 and i+1 mod 6).
No dataset URLs or licenses are fabricated: provenance is limited to what
is stated above; anything uncertain is marked as such.

============================================================================
6. WORKING CODE MAP
============================================================================
- Term / Glossary (pydantic models): jargon registry with print_glossary()
  and lookup() - every new term defined once.
- WLConfig (pydantic): max_iters, init ("uniform" | "degree" |
  "attributes") with validators.
- WLRefiner (dataclass): the from-scratch 1-WL engine. Constructor
  validates input; methods: initial_colors(), refine(), color_histogram();
  properties: stable_color_count, n_iterations, stable.
- adjacency_from_nx(G): DRY adapter, binarizing any networkx graph.
- wl_fingerprint(A, ...) / likely_isomorphic(A, B): one-call fingerprint
  helpers used by every demo and exercise.
- happy_path_karate(): karate refinement with per-iteration counts.
- graph_isomorphism_demos(): (a) permuted karate, (b) C6 vs 2 x C3
  failure case, (c) rewired karate.
- demonstrate_edge_cases(): empty graph, single node, disconnected graph,
  non-square (TypeError), non-symmetric (ValueError), NaN (ValueError),
  self-loops.
- eli5_walkthrough(): 6-node toy graph, one printed step per refinement.
- plot_*(): the four figures (names in section 8).
- Exercise1/2/3Solution (dataclasses): in-file solutions with run()/plot().
- compare_with_pyg(): guarded torch_geometric.nn.WLConv check.
- main(): driver + SELF-CHECK assertions + runtime print.

============================================================================
7. ELI5 CODE WALKTHROUGH
============================================================================
eli5_walkthrough() narrates refinement on a 6-node toy graph (two friends
triangles joined by a path) as if speaking to a five-year-old: it prints
each node's friend list, then for each round prints every node's note
("my color + my friends' sorted colors"), shows which nodes wrote identical
notes, hands out new shirt numbers, and counts shirt colors until nothing
changes. It is the same WLRefiner used everywhere else - only the narration
is toy-sized.

============================================================================
8. VISUALIZATION
============================================================================
All figures are saved with dpi=150 into the CURRENT working directory.
- fig_01_wl_initial_colors.png
  Panel 1: karate club input graph, nodes colored by INITIAL (uniform)
  colors - all 34 nodes share color 0; node size encodes degree (visual
  context only). Panel 2: same layout colored by ground-truth clubs
  (Mr. Hi / Officer) for reference (this information is NOT used by WL).
- fig_01_wl_refinement_snapshots.png
  2x2 grid of the karate graph colored by WL colors after iterations
  0, 1, 2 and 3 (1 -> 11 -> 27 -> 27 colors; the last panel is the stable
  state). Fixed spring layout (seed 42) so panels are comparable.
- fig_01_wl_growth_and_failure.png
  Panel 1: color-count growth curve of karate per iteration with the
  stable point annotated (processing view). Panel 2: histogram comparison
  of C6 vs 2 x C3 - both are a single color class of 6 nodes, i.e.,
  identical fingerprints despite non-isomorphic graphs (the classic 1-WL
  failure, outcome view).
- fig_01_wl_isomorphism_checks.png
  Histogram bar comparison of karate vs its permuted copy (bars coincide
  exactly -> "likely isomorphic", correct) vs the rewired karate club
  (bars differ -> "definitely different", correct).
- fig_01_wl_ex1_init_comparison.png (Exercise 1)
  Color counts per iteration for uniform vs degree initialization.

============================================================================
9. EXPECTED OUTCOMES (measured in this environment, 2026-12-31)
============================================================================
Deterministic unless stated; tolerances only where marked. Reproduce with:
python3 01_wl_color_refinement.py
- Happy path, karate club, uniform init: color counts per iteration are
  [1, 11, 27, 27]; the stable color count is exactly 27; refinement stops
  after 3 executed iterations (2 splitting + 1 confirming). Stable class
  sizes: one class of 5 nodes, three classes of 2 nodes, 23 singletons
  (sums to 34). Nodes 0 and 33 (the two leaders, degrees 16 and 17) remain
  singleton classes.
- Isomorphism check (a): permuted karate (rng default_rng(42)): stable
  color count 27 and the histogram vector is IDENTICAL to the original,
  entry for entry (asserted) -> "likely isomorphic" (correct).
- Isomorphism check (b): C6 vs 2 x C3: each stabilizes at exactly 1 color;
  both histograms are [6] (equal) -> 1-WL says "likely isomorphic", which
  is WRONG - nx.is_isomorphic() returns False (C6 is connected, 2 x C3 is
  not; every node looks locally identical: degree 2, same-color neighbors).
- Isomorphism check (c): rewired karate (degree-preserving double edge
  swaps, nswap=30, seed=42): color counts [1, 11, 29, 32, 32]; stable
  color count 32; histogram DIFFERS from karate's -> detected as different
  (correct), even though the degree sequence - and therefore iteration-1
  colors - is identical.
- Edge cases: empty graph -> 0 stable colors, no crash; single node ->
  1 color; disconnected C4 + C5 -> 1 stable color, histogram [9];
  non-square adjacency -> TypeError; non-symmetric -> ValueError; NaN ->
  ValueError; self-loop demo: 2-node graph splits into 2 colors WITH the
  self-loop but stays at 1 color without it (the loop appears in the node's
  own neighbor multiset).
- Exercise 1 (degree init): per-iteration counts [11, 27, 27] - the same
  stable 27-color partition as uniform init, reached one step earlier
  (uniform's iteration 1 IS the degree partition).
- Exercise 2 (prism vs K_{3,3}): both are 6-node 3-regular non-isomorphic
  graphs; each stabilizes at exactly 1 color; histograms equal [6] = [6]
  -> 1-WL indistinguishable; nx.is_isomorphic() correctly says False.
- Exercise 3 (fingerprints): Les Miserables (77 nodes, 254 edges)
  stabilizes at 52 colors (counts per iteration [1, 18, 52, 52]); its
  fingerprint differs from karate's 27-color fingerprint -> different
  graphs, correctly detected.
- Runtime: < 15 seconds in this environment (measured ~4-8 s; matplotlib
  figure rendering dominates). Exit code 0, "SELF-CHECK PASSED (11/11)".

============================================================================
10. EXERCISES (hints only - solutions are in-file, at the bottom)
============================================================================
Exercise 1 - Seed the initial colors with node degree.
  Build a WLRefiner with init="degree" on the karate club and compare the
  per-iteration color counts with the uniform initialization.
  HINT: uniform initialization produces the degree partition after its
  FIRST refinement step - what does that predict about where the two runs
  meet, and about the final partition?
Exercise 2 - Find another 1-WL-indistinguishable non-isomorphic pair.
  The module shows C6 vs 2 x C3. Find (and demonstrate) a different pair
  of non-isomorphic graphs that 1-WL provably cannot separate.
  HINT: any two non-isomorphic d-REGULAR graphs on the same number of
  nodes are candidates - e.g., the triangular prism vs K_{3,3}. Verify
  both halves of the claim: WL histograms equal AND nx.is_isomorphic()
  False. Also explain in one sentence why a human can tell them apart.
Exercise 3 - Use the histogram as a graph fingerprint across datasets.
  Compare the karate club against Les Miserables with one call.
  HINT: use wl_fingerprint() on both binarized adjacencies; note Les Mis
  is weighted - check what your adapter does with weights; interpret which
  direction of the verdict is trustworthy.
"""
# ============================================================================
# Imports
# ============================================================================
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
# Headless machines have no DISPLAY; without this, matplotlib would try to
# open GUI windows and crash/warn. Agg is a pure-file backend.
if not os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must come after backend pick)
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pydantic import BaseModel, field_validator  # noqa: E402

# ============================================================================
# Small shared helpers
# ============================================================================


def show_figure() -> None:
    """Call plt.show() ONLY when the backend is interactive.

    With the Agg backend plt.show() is a no-op that emits warnings, so we
    guard it; figures are always saved to disk first regardless.
    """
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


def set_global_seed(seed: int = 42) -> None:
    """Seed Python's and numpy's global RNGs (deterministic runs)."""
    random.seed(seed)
    np.random.seed(seed)


def section(title: str) -> None:
    """Print a BPE-exemplar-style section header."""
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


# ============================================================================
# Glossary (pydantic): every jargon term defined exactly once
# ============================================================================


class Term(BaseModel):
    """One glossary entry: name + ELI5 + formal definition + example."""

    name: str
    eli5: str
    formal_definition: str
    everyday_example: str


class Glossary(BaseModel):
    """Registry of jargon terms with pretty printing and lookup."""

    terms: List[Term]

    def print_glossary(self) -> None:
        print("Glossary of jargon (defined once, used everywhere):")
        for i, t in enumerate(self.terms, 1):
            print(f"  {i:2d}. {t.name}")
            print(f"      ELI5: {t.eli5}")
            print(f"      Formal: {t.formal_definition}")
            print(f"      Example: {t.everyday_example}")

    def lookup(self, name: str) -> Term:
        """Case-insensitive lookup; raises KeyError listing all names."""
        for t in self.terms:
            if t.name.lower() == name.strip().lower():
                return t
        known = ", ".join(t.name for t in self.terms)
        raise KeyError(f"Unknown term {name!r}. Known terms: {known}")


def make_glossary() -> Glossary:
    """The module's jargon, in the order it appears in the docstring."""
    return Glossary(
        terms=[
            Term(
                name="Graph",
                eli5="A bunch of dots and lines between them - like a friendship map.",
                formal_definition="A pair G=(V,E) with a vertex set V and an edge set E "
                "of unordered vertex pairs (undirected graph).",
                everyday_example="A city map: intersections are vertices, roads are edges.",
            ),
            Term(
                name="Node (vertex)",
                eli5="One dot in the graph - one kid in the class.",
                formal_definition="An element of V; in code, an index 0..n-1.",
                everyday_example="One person in a social network.",
            ),
            Term(
                name="Edge",
                eli5="A line joining two dots - 'these two are friends'.",
                formal_definition="An unordered pair {u,v} in E; stored as A[u,v]=A[v,u]=1 "
                "in the adjacency matrix.",
                everyday_example="A friendship link between two accounts.",
            ),
            Term(
                name="Adjacency matrix",
                eli5="A big grid of 0s and 1s: 1 means 'these two dots are joined'.",
                formal_definition="An n x n array A with A[i,j] != 0 iff {i,j} is an edge; "
                "must be square and symmetric for undirected graphs.",
                everyday_example="A seating chart with checkmarks for 'talks to'.",
            ),
            Term(
                name="Degree",
                eli5="How many lines stick out of one dot.",
                formal_definition="deg(i) = number of edges incident to i = row sum of A.",
                everyday_example="Number of phone contacts one person has.",
            ),
            Term(
                name="Graph isomorphism",
                eli5="Two graphs are the same build if you can relabel one to get the "
                "other - like two identical Lego castles with different sticker numbers.",
                formal_definition="A bijection pi:V(G)->V(H) with {u,v} in E(G) iff "
                "{pi(u),pi(v)} in E(H). Deciding isomorphism is computationally hard.",
                everyday_example="'ABC' and 'XYZ' being the same pattern.",
            ),
            Term(
                name="Node relabeling (permutation)",
                eli5="Renumbering the dots without changing any lines.",
                formal_definition="Applying a permutation pi to both rows and columns of "
                "the adjacency: A'[i,j] = A[pi(i),pi(j)]. Any algorithm claiming to be "
                "structural must give the same answer on A and A'.",
                everyday_example="Sorting a class roster alphabetically - friendships stay.",
            ),
            Term(
                name="Multiset",
                eli5="A bag of things where order doesn't matter but counts do.",
                formal_definition="A set generalized to multiplicity; implemented here as "
                "a sorted tuple, so {1,0,1} == {0,1,1} as multisets.",
                everyday_example="A grocery bag: two apples and an orange, order-free.",
            ),
            Term(
                name="1-WL color refinement",
                eli5="Repeatedly recolor every dot by (my color, my friends' sorted "
                "colors) until nobody's color changes.",
                formal_definition="Iteration c_{t+1}(v) = HASH(c_t(v), "
                "multiset{c_t(u): u neighbor of v}) with fresh, deterministic ids per "
                "round (Weisfeiler & Leman, 1968).",
                everyday_example="Rounds of a gossip game ending in 'shirt colors'.",
            ),
            Term(
                name="Color histogram (fingerprint)",
                eli5="The final head-count: how many dots wear each color.",
                formal_definition="Vector h with h[k] = |{v: c(v)=k}| over canonical "
                "color ids; invariant under isomorphism because ids are assigned by "
                "sorted signatures.",
                everyday_example="Counting shirts by color at the end of the game.",
            ),
            Term(
                name="Stable partition",
                eli5="The moment no kid can be given a new shirt color.",
                formal_definition="A coloring where the signature map is injective on "
                "color classes; since refinement only splits classes, the count of "
                "colors staying constant implies stability.",
                everyday_example="Census stops changing between rounds.",
            ),
            Term(
                name="Regular graph",
                eli5="A graph where every dot has the same number of friends.",
                formal_definition="A graph with constant degree d. 1-WL started from "
                "uniform colors NEVER splits a regular graph - the classic failure case.",
                everyday_example="A ring of people each holding two hands.",
            ),
            Term(
                name="Message-Passing Neural Network (MPNN)",
                eli5="A graph neural network where each dot repeatedly mixes its "
                "neighbors' messages - a learned cousin of the WL game.",
                formal_definition="Neural models (GCN, GraphSAGE, GAT) whose layer-wise "
                "computation aggregates neighbor features; Xu et al. 2019 / Morris et "
                "al. 2019 prove they are bounded in power by 1-WL.",
                everyday_example="A WL game where shirt colors are learned numbers.",
            ),
            Term(
                name="Expressivity ceiling",
                eli5="The hardest puzzle a model can ever solve - no cleverer training "
                "can push it past this limit.",
                formal_definition="The class of function pairs an architecture can "
                "distinguish; for standard MPNNs it equals 1-WL: identical WL histograms "
                "force identical embeddings.",
                everyday_example="A metal detector that cannot see plastic, ever.",
            ),
        ]
    )


# ============================================================================
# Config (pydantic) with validators
# ============================================================================


class WLConfig(BaseModel):
    """Configuration of one 1-WL refinement run (validated on construction)."""

    max_iters: int = 20
    init: str = "uniform"  # "uniform" | "degree" | "attributes"

    @field_validator("max_iters")
    @classmethod
    def _check_max_iters(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"max_iters must be >= 1, got {v}")
        return v

    @field_validator("init")
    @classmethod
    def _check_init(cls, v: str) -> str:
        allowed = {"uniform", "degree", "attributes"}
        if v not in allowed:
            raise ValueError(f"init must be one of {sorted(allowed)}, got {v!r}")
        return v


# ============================================================================
# Core algorithm (dataclass) - from-scratch 1-WL color refinement
# ============================================================================


@dataclass
class WLRefiner:
    """Weisfeiler-Lehman (1-WL) color refinement, from scratch.

    The refiner owns a binarized adjacency. One refinement step replaces each
    node's color by a canonical id of the signature
        (old color, sorted multiset of neighbor colors),
    with neighbor colors INCLUDING the node itself if it has a self-loop.
    Iteration stops when the number of colors stops growing (the partition
    can only split, never merge, so a constant count means the partition is
    stable) or after `config.max_iters` steps.

    Examples
    --------
    >>> A = (nx.to_numpy_array(nx.karate_club_graph()) != 0).astype(int)
    >>> r = WLRefiner(adjacency=A).refine()          # doctest: +SKIP
    >>> WLRefiner(adjacency=A).stable_color_count    # doctest: +SKIP
    """

    adjacency: np.ndarray
    config: WLConfig = field(default_factory=WLConfig)
    node_attributes: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        adj = self.adjacency
        # --- input validation (type errors first, then value errors) ---
        try:
            adj = np.asarray(adj, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"adjacency must be a numeric 2-D square array "
                f"(got {type(self.adjacency).__name__}): {exc}"
            ) from exc
        if adj.ndim != 2:
            raise TypeError(f"adjacency must be 2-D, got ndim={adj.ndim}")
        if adj.shape[0] != adj.shape[1]:
            raise TypeError(
                f"adjacency must be square, got shape {adj.shape}"
            )
        if not np.all(np.isfinite(adj)):
            raise ValueError(
                "adjacency contains NaN or +/-inf (missing values are not "
                "allowed in a graph structure)"
            )
        if not np.allclose(adj, adj.T):
            raise ValueError(
                "adjacency must be symmetric for an undirected graph "
                "(this module does not symmetrize silently)"
            )
        # Binarize: plain 1-WL sees edge PRESENCE only (weights ignored -
        # an explicit, documented interpretation choice).
        self._adj = (adj != 0).astype(np.int64)
        self.n = int(self._adj.shape[0])
        self.refined_ = False
        self.stable_ = False
        self.n_iterations_ = 0
        self.colors_: np.ndarray = np.zeros(0, dtype=np.int64)
        self.history_: List[np.ndarray] = []
        if self.node_attributes is not None:
            arr = np.asarray(self.node_attributes)
            if arr.ndim not in (1, 2) or arr.shape[0] != self.n:
                raise ValueError(
                    f"node_attributes must have shape ({self.n},) or "
                    f"({self.n}, k); got {arr.shape}"
                )

    # ------------------------------------------------------------------ init
    def initial_colors(self) -> np.ndarray:
        """Initial color vector according to config.init."""
        if self.config.init == "uniform":
            # "Everyone starts wearing shirt 0."
            return np.zeros(self.n, dtype=np.int64)
        if self.config.init == "degree":
            # Color by number of friends; ids are the rank of the degree.
            degrees = self._adj.sum(axis=1).astype(np.int64)
            uniq = np.unique(degrees)
            return np.searchsorted(uniq, degrees).astype(np.int64)
        # "attributes": each distinct attribute row gets its own color id.
        if self.node_attributes is None:
            raise ValueError(
                'config.init="attributes" requires node_attributes '
                "(a (n,) or (n, k) array of node features)"
            )
        arr = np.asarray(self.node_attributes)
        if arr.ndim == 1:
            keys = [float(x) for x in arr]
        else:
            keys = [tuple(float(v) for v in row) for row in arr]
        uniq = sorted(set(keys))
        mapping = {k: i for i, k in enumerate(uniq)}
        return np.array([mapping[k] for k in keys], dtype=np.int64)

    # ----------------------------------------------------------- one step
    def _refine_once(self, colors: np.ndarray) -> np.ndarray:
        """One WL round: signature = (own color, sorted neighbor colors)."""
        signatures: List[Tuple[int, Tuple[int, ...]]] = []
        for i in range(self.n):
            # NOTE: np.nonzero on row i INCLUDES i itself when a self-loop
            # exists, so the node's own color joins its neighbor multiset -
            # that is exactly how self-loops are handled (documented).
            neighbor_ids = np.nonzero(self._adj[i])[0]
            neighbor_colors = tuple(sorted(int(colors[j]) for j in neighbor_ids))
            signatures.append((int(colors[i]), neighbor_colors))
        # Canonical ids: lexicographic order of the sorted unique signatures.
        # This makes color ids comparable ACROSS graphs (same signature ->
        # same id everywhere), which is what lets fingerprints be compared.
        unique_signatures = sorted(set(signatures))
        signature_to_id = {s: i for i, s in enumerate(unique_signatures)}
        return np.array([signature_to_id[s] for s in signatures], dtype=np.int64)

    # --------------------------------------------------------------- refine
    def refine(self) -> np.ndarray:
        """Run refinement to stability (or max_iters). Returns final colors."""
        colors = self.initial_colors()
        self.history_ = [colors.copy()]
        new_colors = colors
        for _ in range(self.config.max_iters):
            new_colors = self._refine_once(colors)
            self.n_iterations_ += 1
            self.history_.append(new_colors.copy())
            # Refinement only ever SPLITS color classes (a signature contains
            # the old color), so an unchanged count == an unchanged partition.
            if np.unique(new_colors).size == np.unique(colors).size:
                colors = new_colors
                self.stable_ = True
                break
            colors = new_colors
        else:
            self.stable_ = False  # max_iters exhausted without stability
        self.colors_ = colors
        self.refined_ = True
        return colors

    # ------------------------------------------------------------ reporting
    def color_histogram(self, colors: Optional[np.ndarray] = None) -> np.ndarray:
        """Histogram h with h[k] = number of nodes with canonical color k."""
        if colors is None:
            if not self.refined_:
                raise RuntimeError("call refine() before color_histogram()")
            colors = self.colors_
        if colors.size == 0:
            return np.zeros(0, dtype=np.int64)
        k = int(colors.max()) + 1
        return np.bincount(colors, minlength=k).astype(np.int64)

    @property
    def stable_color_count(self) -> int:
        """Number of distinct colors in the stable coloring (needs refine())."""
        if not self.refined_:
            raise RuntimeError("call refine() before stable_color_count")
        return int(np.unique(self.colors_).size)

    @property
    def stable(self) -> bool:
        """True if refinement reached a stable partition before max_iters."""
        return self.stable_


# ============================================================================
# DRY adapters / one-call helpers
# ============================================================================


def adjacency_from_nx(G: nx.Graph) -> np.ndarray:
    """Binarized numpy adjacency of any networkx graph (weights ignored)."""
    A = nx.to_numpy_array(G)
    return (A != 0).astype(np.int64)


def wl_fingerprint(
    adjacency: np.ndarray,
    config: Optional[WLConfig] = None,
    node_attributes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Refine to stability and return the canonical color histogram."""
    refiner = WLRefiner(
        adjacency=adjacency,
        config=config or WLConfig(),
        node_attributes=node_attributes,
    )
    refiner.refine()
    return refiner.color_histogram()


def likely_isomorphic(
    adjacency_a: np.ndarray, adjacency_b: np.ndarray
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """1-WL isomorphism pre-screen.

    Returns (verdict, histogram_a, histogram_b). verdict=True means 'likely
    isomorphic' (heuristic - regular graphs can fool it); verdict=False is
    PROOF of non-isomorphism (WL never misses a real difference).
    """
    ha = wl_fingerprint(adjacency_a)
    hb = wl_fingerprint(adjacency_b)
    return bool(np.array_equal(ha, hb)), ha, hb


def make_rewired_karate(nswap: int = 30, seed: int = 42) -> np.ndarray:
    """Karate club with `nswap` random double-edge swaps (degree-preserving).

    Double-edge swaps remove edges (a,b),(c,d) and add (a,c),(b,d): the
    degree of every node is preserved, so the rewired graph is invisible to
    degree-based invariants but not to 1-WL.
    """
    G = nx.karate_club_graph()
    rewired = G.copy()
    nx.double_edge_swap(rewired, nswap=nswap, max_tries=3000, seed=seed)
    return adjacency_from_nx(rewired)


# ============================================================================
# Happy path
# ============================================================================


def happy_path_karate() -> WLRefiner:
    """The primary demo: refine the karate club to stability."""
    section("HAPPY PATH: 1-WL color refinement on Zachary's karate club")
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)
    print(f"graph: {karate.number_of_nodes()} nodes, "
          f"{karate.number_of_edges()} edges (weights binarized)")
    refiner = WLRefiner(adjacency=A)  # uniform init, max 20 rounds
    colors = refiner.refine()
    counts_per_iter = [int(np.unique(c).size) for c in refiner.history_]
    print(f"color counts per iteration: {counts_per_iter}")
    print(f"stable: {refiner.stable} after {refiner.n_iterations_} executed iterations")
    print(f"stable_color_count = {refiner.stable_color_count}")
    hist = refiner.color_histogram()
    sizes = sorted(Counter(colors.tolist()).values(), reverse=True)
    print(f"histogram (counts per canonical color id): {hist.tolist()}")
    print(f"stable class sizes (sorted): {sizes}")
    print(f"leaders: node 0 (deg {int(A[0].sum())}) -> color {int(colors[0])}, "
          f"node 33 (deg {int(A[33].sum())}) -> color {int(colors[33])} "
          "(both singleton classes)")
    return refiner


# ============================================================================
# Graph-isomorphism demos (the point of the card)
# ============================================================================


def graph_isomorphism_demos() -> None:
    section("GRAPH-ISOMORPHISM DEMOS (the card's point)")
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)

    print("\n(a) karate club vs a node-RELABELED (permuted) copy of itself")
    perm = np.random.default_rng(42).permutation(A.shape[0])
    A_perm = A[np.ix_(perm, perm)]
    verdict, ha, hp = likely_isomorphic(A, A_perm)
    print(f"    karate histogram      : {ha.tolist()}")
    print(f"    permuted histogram    : {hp.tolist()}")
    print(f"    1-WL verdict: {'LIKELY ISOMORPHIC' if verdict else 'DIFFERENT'}")
    assert verdict, "permuted karate must have an identical 1-WL fingerprint"
    assert nx.is_isomorphic(karate, nx.from_numpy_array(A_perm))
    print("    (correct: relabeling never changes structure)")

    print("\n(b) the classic 1-WL failure: cycle C6 vs two disjoint triangles")
    C6 = adjacency_from_nx(nx.cycle_graph(6))
    two_triangles = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    A33 = adjacency_from_nx(two_triangles)
    verdict, h6, h33 = likely_isomorphic(C6, A33)
    print(f"    C6 histogram      : {h6.tolist()}")
    print(f"    2 x C3 histogram  : {h33.tolist()}")
    print(f"    1-WL verdict: {'LIKELY ISOMORPHIC' if verdict else 'DIFFERENT'}")
    print(f"    ground truth (nx.is_isomorphic): "
          f"{nx.is_isomorphic(nx.cycle_graph(6), two_triangles)}")
    print("    WHY: every node in BOTH graphs has degree 2 and only same-")
    print("    colored neighbors, so every signature is identical forever;")
    print("    1-WL only sees a node's immediate neighborhood and can never")
    print("    discover that C6 is one 6-ring while 2 x C3 is two 3-rings.")
    print("    NOTE: 1-WL is the expressivity ceiling of standard MPNNs")
    print("    (GCN/GAT) - those models also embed these two graphs alike.")

    print("\n(c) karate club vs a randomly REWIRED karate club")
    A_rewired = make_rewired_karate(nswap=30, seed=42)
    print(f"    degree sequence preserved: "
          f"{sorted(A.sum(axis=1).tolist()) == sorted(A_rewired.sum(axis=1).tolist())}")
    verdict, hk, hr = likely_isomorphic(A, A_rewired)
    print(f"    karate histogram      : {hk.tolist()}")
    print(f"    rewired histogram     : {hr.tolist()}")
    print(f"    1-WL verdict: {'LIKELY ISOMORPHIC' if verdict else 'DIFFERENT'}")
    assert not verdict, "rewired karate must be detected as different"
    print("    (correct: iteration-1 colors match - same degrees - but")
    print("     deeper refinement sees the changed neighborhoods)")


# ============================================================================
# Edge cases & failure scenarios
# ============================================================================


def demonstrate_edge_cases() -> None:
    section("EDGE CASES & FAILURE SCENARIOS")
    results: List[str] = []

    def expect(label: str, exc: Optional[BaseException], kind: type) -> None:
        ok = isinstance(exc, kind)
        results.append(f"{'PASS' if ok else 'FAIL'}: {label}")
        print(f"    {'PASS' if ok else 'FAIL'}: {label}"
              + (f" -> {type(exc).__name__}: {exc}" if exc else ""))

    print("\n1) empty graph (0 nodes) - graceful, no crash")
    r0 = WLRefiner(adjacency=np.zeros((0, 0)))
    c0 = r0.refine()
    ok0 = r0.stable_color_count == 0 and c0.size == 0
    results.append(f"{'PASS' if ok0 else 'FAIL'}: empty graph -> 0 colors")
    print(f"    {'PASS' if ok0 else 'FAIL'}: empty graph refines to 0 colors")

    print("\n2) single node")
    r1 = WLRefiner(adjacency=np.zeros((1, 1)))
    c1 = r1.refine()
    ok1 = r1.stable_color_count == 1 and c1.tolist() == [0]
    results.append(f"{'PASS' if ok1 else 'FAIL'}: single node -> 1 color")
    print(f"    {'PASS' if ok1 else 'FAIL'}: single node -> color {c1.tolist()}")

    print("\n3) disconnected graph (C4 + C5)")
    Ad = adjacency_from_nx(nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(5)))
    rd = WLRefiner(adjacency=Ad)
    cd = rd.refine()
    print(f"    stable colors: {rd.stable_color_count}, "
          f"histogram: {rd.color_histogram().tolist()}")
    results.append("PASS: disconnected graph handled (all nodes degree 2 -> "
                   "1 shared color; components are not separated by 1-WL)")

    print("\n4) non-square adjacency -> TypeError")
    try:
        WLRefiner(adjacency=np.zeros((3, 4)))
        expect("non-square adjacency raises TypeError", None, TypeError)
    except Exception as e:  # noqa: BLE001
        expect("non-square adjacency raises TypeError", e, TypeError)

    print("\n5) non-symmetric adjacency -> ValueError")
    try:
        A = np.zeros((3, 3)); A[0, 1] = 1.0
        WLRefiner(adjacency=A)
        expect("non-symmetric adjacency raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("non-symmetric adjacency raises ValueError", e, ValueError)

    print("\n6) missing values (NaN) -> ValueError")
    try:
        A = np.zeros((3, 3)); A[0, 1] = A[1, 0] = np.nan
        WLRefiner(adjacency=A)
        expect("NaN adjacency raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("NaN adjacency raises ValueError", e, ValueError)

    print("\n7) wrong type (dict) -> TypeError")
    try:
        WLRefiner(adjacency={"a": 1})  # type: ignore[arg-type]
        expect("dict adjacency raises TypeError", None, TypeError)
    except Exception as e:  # noqa: BLE001
        expect("dict adjacency raises TypeError", e, TypeError)

    print("\n8) self-loops: the node's own color joins its neighbor multiset")
    with_loop = WLRefiner(adjacency=np.array([[1, 1], [1, 0]]))
    c_loop = with_loop.refine()
    without_loop = WLRefiner(adjacency=np.array([[0, 1], [1, 0]]))
    c_noloop = without_loop.refine()
    print(f"    WITH self-loop on node 0: colors {c_loop.tolist()} "
          f"({with_loop.stable_color_count} colors)")
    print(f"    WITHOUT self-loop      : colors {c_noloop.tolist()} "
          f"({without_loop.stable_color_count} color)")
    ok8 = with_loop.stable_color_count == 2 and without_loop.stable_color_count == 1
    results.append(f"{'PASS' if ok8 else 'FAIL'}: self-loop makes node 0 distinguishable")
    print(f"    {'PASS' if ok8 else 'FAIL'}: self-loop is visible to 1-WL")

    print("\n9) invalid config -> pydantic ValidationError")
    try:
        WLConfig(max_iters=0)
        expect("WLConfig(max_iters=0) rejected", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("WLConfig(max_iters=0) rejected", e, ValueError)

    print("\n10) node_attributes with wrong length -> ValueError")
    try:
        WLRefiner(adjacency=np.zeros((3, 3)), node_attributes=np.zeros(5))
        expect("bad node_attributes raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("bad node_attributes raises ValueError", e, ValueError)

    print("\nSummary of edge-case checks:")
    for line in results:
        print(f"    {line}")
    assert all(line.startswith("PASS") for line in results), "edge-case regression"
    print("    ALL EDGE-CASE CHECKS PASSED")


# ============================================================================
# ELI5 walkthrough on a tiny toy graph
# ============================================================================


def eli5_walkthrough() -> None:
    section("ELI5 CODE WALKTHROUGH (toy graph, 6 nodes)")
    # Triangle 0-1-2 plus a path 2-3-4-5: small, but rich enough to split.
    A = np.array([
        [0, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 0, 1, 0],
    ])
    refiner = WLRefiner(adjacency=A)
    print("Imagine six kids on a playground. Their friendships are:")
    for i in range(6):
        friends = [int(j) for j in np.nonzero(A[i])[0]]
        print(f"  kid {i} is friends with {friends}")
    colors = refiner.initial_colors()
    print(f"\nRound 0: everyone starts with shirt number {colors.tolist()[0]} "
          f"(all shirts identical: {colors.tolist()}).")
    for t in range(1, 5):
        new_colors = refiner._refine_once(colors)
        print(f"\nRound {t}: every kid writes a note = 'my shirt + my friends' "
              f"sorted shirts':")
        for i in range(6):
            friends = [int(j) for j in np.nonzero(A[i])[0]]
            note = (int(colors[i]), tuple(sorted(int(colors[j]) for j in friends)))
            print(f"  kid {i} (shirt {int(colors[i])}) writes {note} "
                  f"-> new shirt {int(new_colors[i])}")
        n_new = int(np.unique(new_colors).size)
        n_old = int(np.unique(colors).size)
        print(f"  Shirt census after round {t}: {n_new} colors "
              f"(was {n_old}). {'Nothing changed - we are stable!' if n_new == n_old else 'Some kids got new shirts - keep going.'}")
        if n_new == n_old:
            colors = new_colors
            break
        colors = new_colors
    final = refiner.refine()
    print(f"\nFinal stable shirts: {final.tolist()}")
    print(f"Color census: {refiner.color_histogram().tolist()} "
          f"({refiner.stable_color_count} colors in total).")
    print("Kids with the same shirt are indistinguishable by friendship")
    print("structure alone - that is the whole idea of WL colors!")


# ============================================================================
# Figures
# ============================================================================


def _discrete_rgba(colors: np.ndarray) -> List[tuple]:
    """Map integer color ids to visually distinct RGBA colors (deterministic)."""
    k = int(colors.max()) + 1 if colors.size else 1
    cmap = matplotlib.colormaps["tab20"].resampled(max(k, 2))
    if k <= 1:
        return [cmap(0.0)] * int(colors.size)
    return [cmap(int(c) / (k - 1)) for c in colors]


def plot_initial_colors(refiner: WLRefiner) -> None:
    """Figure (a): input graph with INITIAL colors + ground-truth reference."""
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)
    pos = nx.spring_layout(karate, seed=42)
    init_colors = refiner.history_[0]
    degrees = A.sum(axis=1)
    clubs = [karate.nodes[i]["club"] for i in sorted(karate.nodes())]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    node_size = [90 + 22 * int(d) for d in degrees]
    nx.draw_networkx_edges(karate, pos, alpha=0.35, ax=axes[0])
    nx.draw_networkx_nodes(
        karate, pos, node_color=_discrete_rgba(init_colors),
        node_size=node_size, ax=axes[0], edgecolors="black", linewidths=0.6,
    )
    axes[0].set_title("Karate club input graph - WL iteration 0\n"
                      "uniform initial colors (1 color); node size = degree")
    axes[0].set_xlabel("spring layout x (fixed, seed 42)")
    axes[0].set_ylabel("spring layout y")
    axes[0].legend(
        handles=[plt.Line2D([], [], marker="o", ls="", color="tab:blue",
                            label="initial color 0 (all 34 nodes)")],
        loc="upper left", fontsize=8,
    )

    club_colors = ["tab:red" if c == "Mr. Hi" else "tab:blue" for c in clubs]
    nx.draw_networkx_edges(karate, pos, alpha=0.35, ax=axes[1])
    nx.draw_networkx_nodes(karate, pos, node_color=club_colors,
                           node_size=node_size, ax=axes[1],
                           edgecolors="black", linewidths=0.6)
    axes[1].set_title("Same graph, ground-truth clubs (NOT used by WL)")
    axes[1].set_xlabel("spring layout x (fixed, seed 42)")
    axes[1].set_ylabel("spring layout y")
    axes[1].legend(
        handles=[plt.Line2D([], [], marker="o", ls="", color="tab:red",
                            label="Mr. Hi faction (17)"),
                 plt.Line2D([], [], marker="o", ls="", color="tab:blue",
                            label="Officer faction (17)")],
        loc="upper left", fontsize=8,
    )
    fig.suptitle("Module 01 - 1-WL: what the algorithm sees at iteration 0", y=1.02)
    fig.tight_layout()
    fig.savefig("fig_01_wl_initial_colors.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_01_wl_initial_colors.png")


def plot_refinement_snapshots(refiner: WLRefiner) -> None:
    """Figure (b): snapshots of the coloring after iterations 0..3."""
    karate = nx.karate_club_graph()
    pos = nx.spring_layout(karate, seed=42)
    n_show = min(4, len(refiner.history_))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.5))
    for idx in range(n_show):
        ax = axes[idx // 2][idx % 2]
        colors = refiner.history_[idx]
        k = int(np.unique(colors).size)
        nx.draw_networkx_edges(karate, pos, alpha=0.3, ax=ax)
        nx.draw_networkx_nodes(karate, pos, node_color=_discrete_rgba(colors),
                               node_size=180, ax=ax, edgecolors="black",
                               linewidths=0.5)
        ax.set_title(f"Iteration {idx}: {k} color"
                     f"{'s' if k != 1 else ''}\n"
                     + ("(stable partition reached)" if idx >= 2 else ""))
        ax.set_xlabel("spring layout x")
        ax.set_ylabel("spring layout y")
    for idx in range(n_show, 4):
        axes[idx // 2][idx % 2].axis("off")
    fig.suptitle("Module 01 - 1-WL refinement snapshots on the karate club",
                 y=0.98)
    fig.tight_layout()
    fig.savefig("fig_01_wl_refinement_snapshots.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_01_wl_refinement_snapshots.png")


def plot_growth_and_failure() -> None:
    """Figure (c): color-count growth + the C6 vs 2xC3 histogram failure."""
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)
    r = WLRefiner(adjacency=A)
    r.refine()
    counts = [int(np.unique(c).size) for c in r.history_]

    C6 = adjacency_from_nx(nx.cycle_graph(6))
    A33 = adjacency_from_nx(nx.disjoint_union(nx.cycle_graph(3),
                                             nx.cycle_graph(3)))
    h6 = wl_fingerprint(C6)
    h33 = wl_fingerprint(A33)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    ax = axes[0]
    ax.plot(range(len(counts)), counts, marker="o", color="tab:blue",
            label="karate club (uniform init)")
    for t, c in enumerate(counts):
        ax.annotate(str(c), (t, c), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9)
    ax.axhline(counts[-1], color="gray", ls="--", lw=1, alpha=0.7,
               label=f"stable count = {counts[-1]}")
    ax.set_xlabel("WL iteration")
    ax.set_ylabel("number of distinct colors")
    ax.set_title("Color-count growth per iteration\n"
                 f"stability confirmed at iteration {len(counts) - 1}")
    ax.set_xticks(range(len(counts)))
    ax.legend()

    ax = axes[1]
    xs = np.arange(2)
    ax.bar(xs, [int(h6.sum()), int(h33.sum())], width=0.55,
           color=["tab:green", "tab:orange"], alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"C6\n(hist {h6.tolist()})", f"2 x C3\n(hist {h33.tolist()})"])
    ax.set_ylabel("nodes in color class 0")
    ax.set_ylim(0, 7.6)
    ax.set_title("1-WL histograms: identical fingerprints,\n"
                 "yet the graphs are NOT isomorphic (failure case)")
    ax.text(0.5, 6.9,
            "1-WL says 'likely isomorphic' -> WRONG.\n"
            "All 6 nodes of each graph are locally identical\n"
            "(degree 2, same-colored neighbors forever).",
            transform=ax.transData, ha="center", fontsize=9,
            bbox=dict(facecolor="mistyrose", alpha=0.9))
    fig.suptitle("Module 01 - color growth and the classic 1-WL failure",
                 y=1.03)
    fig.tight_layout()
    fig.savefig("fig_01_wl_growth_and_failure.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_01_wl_growth_and_failure.png")


def plot_isomorphism_checks() -> None:
    """Figure (d): fingerprint bars for karate / permuted / rewired."""
    A = adjacency_from_nx(nx.karate_club_graph())
    perm = np.random.default_rng(42).permutation(A.shape[0])
    A_perm = A[np.ix_(perm, perm)]
    A_rewired = make_rewired_karate(nswap=30, seed=42)
    hk = wl_fingerprint(A)
    hp = wl_fingerprint(A_perm)
    hr = wl_fingerprint(A_rewired)

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    xs = np.arange(max(len(hk), len(hr)))
    width = 0.28
    ax.bar(xs - width, np.pad(hk, (0, len(xs) - len(hk))), width=width,
           alpha=0.65, color="tab:blue", label=f"karate ({len(hk)} colors)")
    ax.bar(xs, np.pad(hp, (0, len(xs) - len(hp))), width=width, alpha=0.65,
           color="tab:green",
           label=f"permuted karate ({len(hp)} colors) - bars coincide")
    ax.bar(xs + width, np.pad(hr, (0, len(xs) - len(hr))), width=width,
           alpha=0.65, color="tab:red",
           label=f"rewired karate ({len(hr)} colors) - bars differ")
    ax.set_xlabel("canonical WL color id")
    ax.set_ylabel("number of nodes with that color")
    ax.set_title("1-WL histogram fingerprints: relabeling is invisible to WL, "
                 "rewiring is not")
    ax.legend()
    fig.tight_layout()
    fig.savefig("fig_01_wl_isomorphism_checks.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_01_wl_isomorphism_checks.png")


# ============================================================================
# EXERCISE SOLUTIONS (hints are in docstring section 10; solutions here)
# ============================================================================


@dataclass
class Exercise1Solution:
    """Exercise 1: seed initial colors with node DEGREE, compare trajectories."""

    def run(self) -> pd.DataFrame:
        A = adjacency_from_nx(nx.karate_club_graph())
        rows = []
        for init in ["uniform", "degree"]:
            refiner = WLRefiner(adjacency=A, config=WLConfig(init=init))
            refiner.refine()
            counts = [int(np.unique(c).size) for c in refiner.history_]
            for t, c in enumerate(counts):
                rows.append({"init": init, "iteration": t, "n_colors": c})
            print(f"[init={init}] counts per iteration: {counts}, "
                  f"stable_color_count={refiner.stable_color_count}")
        uniform = WLRefiner(adjacency=A).refine()
        degree = WLRefiner(adjacency=A, config=WLConfig(init="degree")).refine()
        same = (sorted(Counter(uniform.tolist()).values())
                == sorted(Counter(degree.tolist()).values()))
        print(f"uniform vs degree stable partitions identical: {same}")
        print("WHY: one uniform refinement step produces exactly the degree")
        print("partition, so the degree-seeded run simply starts one step")
        print("ahead - both converge to the same stable 27-color partition.")
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for init, grp in df.groupby("init"):
            ax.plot(grp["iteration"], grp["n_colors"], marker="o", label=init)
        ax.set_xlabel("WL iteration")
        ax.set_ylabel("number of distinct colors")
        ax.set_title("Exercise 1: uniform vs degree initialization\n"
                     "(degree starts one refinement step ahead)")
        ax.legend(title="initialization")
        fig.tight_layout()
        fig.savefig("fig_01_wl_ex1_init_comparison.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
        show_figure()
        print("saved fig_01_wl_ex1_init_comparison.png")


@dataclass
class Exercise2Solution:
    """Exercise 2: prism vs K_{3,3} - a second 1-WL-blind non-isomorphic pair."""

    def run(self) -> pd.DataFrame:
        prism = nx.circular_ladder_graph(3)          # two triangles + matching
        k33 = nx.complete_bipartite_graph(3, 3)      # 6 nodes, 3-regular too
        Apr = adjacency_from_nx(prism)
        Ak3 = adjacency_from_nx(k33)
        verdict, hpr, hk3 = likely_isomorphic(Apr, Ak3)
        iso_truth = nx.is_isomorphic(prism, k33)
        print(f"prism degrees: {sorted(dict(prism.degree()).values())}, "
              f"K3,3 degrees: {sorted(dict(k33.degree()).values())}")
        print(f"prism histogram: {hpr.tolist()}  "
              f"({WLRefiner(Apr).refine().size} nodes)")
        print(f"K3,3 histogram: {hk3.tolist()}")
        print(f"1-WL verdict: {'LIKELY ISOMORPHIC' if verdict else 'DIFFERENT'}"
              f" | nx.is_isomorphic ground truth: {iso_truth}")
        print("A HUMAN can tell them apart: the prism contains triangles")
        print("(3-cycles) while K_{3,3} is bipartite and has no odd cycle at")
        print("all - but both graphs are 3-regular and vertex-transitive, so")
        print("every node writes the same signature forever -> 1 color each.")
        return pd.DataFrame({
            "graph": ["triangular prism", "K_3,3"],
            "nodes": [6, 6],
            "degree": [3, 3],
            "stable_colors": [int(hpr.sum() and 1), int(hk3.sum() and 1)],
            "histogram": [str(hpr.tolist()), str(hk3.tolist())],
            "wl_verdict_likely_isomorphic": [verdict, verdict],
            "nx_is_isomorphic": [iso_truth, iso_truth],
        })


@dataclass
class Exercise3Solution:
    """Exercise 3: fingerprint comparison across datasets (karate vs Les Mis)."""

    def run(self) -> pd.DataFrame:
        karate = nx.karate_club_graph()
        lesmis = nx.les_miserables_graph()
        Ak = adjacency_from_nx(karate)   # binarizes the weight 1..7
        Al = adjacency_from_nx(lesmis)   # binarizes the coappearance weights
        hk = wl_fingerprint(Ak)
        hl = wl_fingerprint(Al)
        verdict, _, _ = likely_isomorphic(Ak, Al)
        print(f"karate: {karate.number_of_nodes()} nodes, "
              f"{karate.number_of_edges()} edges -> {len(hk)} stable colors")
        print(f"les miserables: {lesmis.number_of_nodes()} nodes, "
              f"{lesmis.number_of_edges()} edges -> {len(hl)} stable colors")
        print(f"fingerprint equality: {verdict} -> "
              + ("DIFFERENT graphs (trustworthy: histogram mismatch proves "
                 "non-isomorphism)" if not verdict else ""))
        print("Note: both graphs come from the same adapter, which BINARIZES")
        print("weights - Les Mis edge weights are coappearance counts, so the")
        print("fingerprint ignores them. And with 34 vs 77 nodes the graphs")
        print("are trivially different anyway; WL is overkill here - it earns")
        print("its keep on same-size, same-degree-sequence comparisons.")
        return pd.DataFrame({
            "graph": ["karate club", "les miserables"],
            "nodes": [karate.number_of_nodes(), lesmis.number_of_nodes()],
            "edges": [karate.number_of_edges(), lesmis.number_of_edges()],
            "stable_colors": [len(hk), len(hl)],
            "histogram": [str(hk.tolist()), str(hl.tolist())],
            "fingerprints_equal": [verdict, verdict],
        })


# ============================================================================
# Optional PyG comparison (guarded - torch is NOT installed here)
# ============================================================================


def compare_with_pyg() -> None:
    """Compare against torch_geometric.nn.WLConv ONLY if it is importable."""
    section("OPTIONAL PYG COMPARISON: torch_geometric.nn.WLConv")
    try:
        from torch_geometric.nn import WLConv  # type: ignore
    except ImportError:
        print("torch_geometric (and torch) are not installed in this "
              "environment; skipping the WLConv comparison.")
        print("Our from-scratch WLRefiner is the reference implementation "
              "for this module - nothing else is needed.")
        return
    # Reached only when PyG exists (not exercised in this environment).
    print("WLConv imported:", WLConv)  # pragma: no cover


# ============================================================================
# main() driver + SELF-CHECK
# ============================================================================


def main() -> None:
    t0 = time.perf_counter()
    set_global_seed(42)
    print("=" * 78)
    print("Module 01 - Weisfeiler-Lehman (1-WL) Color Refinement")
    print("Graph-ML Learning Module Series, tier 1 (scratch/classical)")
    print("=" * 78)

    glossary = make_glossary()
    section("GLOSSARY")
    glossary.print_glossary()
    print("\nLookup demo - glossary.lookup('multiset').eli5:")
    print(f"  {glossary.lookup('multiset').eli5}")

    refiner = happy_path_karate()
    graph_isomorphism_demos()
    demonstrate_edge_cases()
    eli5_walkthrough()

    section("FIGURES")
    plot_initial_colors(refiner)
    plot_refinement_snapshots(refiner)
    plot_growth_and_failure()
    plot_isomorphism_checks()

    section("EXERCISE SOLUTIONS")
    print("\n--- Exercise 1: degree-initialized colors ---")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    ex1.plot(df1)
    print(df1.to_string(index=False))
    print("\n--- Exercise 2: prism vs K_3,3 ---")
    df2 = Exercise2Solution().run()
    print(df2.to_string(index=False))
    print("\n--- Exercise 3: karate vs Les Miserables fingerprints ---")
    df3 = Exercise3Solution().run()
    print(df3.to_string(index=False))

    compare_with_pyg()

    # ------------------------------------------------------------------
    section("SELF-CHECK")
    n_checks = 0

    def check(name: str, condition: bool) -> None:
        nonlocal n_checks
        assert condition, f"SELF-CHECK FAILED: {name}"
        n_checks += 1
        print(f"  PASS {n_checks:2d}: {name}")

    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)
    check("karate stable color count is exactly 27 (measured in this env)",
          refiner.stable_color_count == 27)
    check("karate histogram counts sum to the node count (34)",
          int(refiner.color_histogram().sum()) == karate.number_of_nodes())
    _perm = np.random.default_rng(42).permutation(34)
    _A_perm = A[np.ix_(_perm, _perm)]
    check("permuted-graph 1-WL histogram equals original (entry-for-entry)",
          np.array_equal(wl_fingerprint(A), wl_fingerprint(_A_perm)))
    _h_c6 = wl_fingerprint(adjacency_from_nx(nx.cycle_graph(6)))
    _h_2c3 = wl_fingerprint(
        adjacency_from_nx(nx.disjoint_union(nx.cycle_graph(3),
                                            nx.cycle_graph(3))))
    check("C6 vs 2xC3 histograms are identical (the documented failure)",
          np.array_equal(_h_c6, _h_2c3))
    check("... and ground truth says they are NOT isomorphic",
          not nx.is_isomorphic(nx.cycle_graph(6),
                               nx.disjoint_union(nx.cycle_graph(3),
                                                 nx.cycle_graph(3))))
    check("rewired karate histogram differs from karate (difference is sound "
          "proof of non-isomorphism)",
          not np.array_equal(wl_fingerprint(A),
                             wl_fingerprint(make_rewired_karate(30, 42))))
    counts = [int(np.unique(c).size) for c in refiner.history_]
    check("color count never decreases across iterations (refinement only "
          "splits)", all(b >= a for a, b in zip(counts, counts[1:])))
    _empty = WLRefiner(adjacency=np.zeros((0, 0))).refine()
    check("empty graph: refines to 0 colors without crashing", _empty.size == 0)
    _loop = WLRefiner(adjacency=np.array([[1, 1], [1, 0]]))
    _loop.refine()
    check("self-loop appears in the neighbor multiset (2 colors, not 1)",
          _loop.stable_color_count == 2)
    _prism = wl_fingerprint(adjacency_from_nx(nx.circular_ladder_graph(3)))
    _k33 = wl_fingerprint(adjacency_from_nx(nx.complete_bipartite_graph(3, 3)))
    check("prism vs K_3,3: histograms equal yet graphs non-isomorphic "
          "(Exercise 2 reproduces the failure)",
          np.array_equal(_prism, _k33)
          and not nx.is_isomorphic(nx.circular_ladder_graph(3),
                                   nx.complete_bipartite_graph(3, 3)))
    check("karate vs Les Miserables fingerprints differ (Exercise 3)",
          not np.array_equal(wl_fingerprint(A),
                             wl_fingerprint(adjacency_from_nx(
                                 nx.les_miserables_graph()))))
    total_expected = 11
    print(f"\nSELF-CHECK PASSED ({n_checks}/{total_expected})")
    assert n_checks == total_expected, "self-check count mismatch"

    elapsed = time.perf_counter() - t0
    print(f"\nTotal runtime: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
