# ============================================================================
# File:    04_personalized_pagerank.py
# Module:  04 of the Graph ML Learning Module Series
#              "1 - Scratch / Classical Graph Foundations" tier
# Purpose: Teach Personalized PageRank (PPR) from scratch with numpy/scipy:
#          power iteration + exact linear solve + networkx cross-validation,
#          on Zachary's karate club and a synthetic directed citation graph.
# Series:  Graph ML curriculum for complete beginners (see specs/MODULE_SPEC.md)
# ============================================================================
"""
Module 04 — Personalized PageRank (PPR)
=======================================

**Technical card metadata**

* **Card id / tier:** 4 — "1 - Scratch / Classical Graph Foundations"
* **Name / year:** Personalized PageRank (PPR), 1998 (Page & Brin, the year
  PageRank was published; the *personalized* variant replaces the uniform
  teleport with a source-biased teleport vector)
* **Category:** Random Walk Diffusion
* **Core mechanism:** Computes the stationary distribution of a random walk
  with teleport probability `alpha` back to source node(s). NOTE an
  interpretation choice: in the card's one-liner "teleport probability alpha"
  names the *return* probability, but the card's own update rule (used by
  networkx and by this module) makes `alpha` the *continue-walking* (damping)
  probability; the teleport probability is therefore `1 - alpha`. We follow
  the update rule + networkx convention everywhere and say so in
  Assumptions (section 4).
* **PyG class from card:** "N/A (GDC / APPNP base)" — there is no single
  `torch_geometric.nn` class called PPR; the diffusion that GDC
  (Graph Diffusion Convolution) precomputes and that APPNP propagates labels
  through IS Personalized PageRank. A guarded, optional torch/PyG note is
  printed by `guarded_pyg_note()`; the numpy path is the one tested here.

**Installation**

    pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic

**Usage**

    python3 04_personalized_pagerank.py

**Design Principles**

* DRY: one `PersonalizedPageRank` class serves the happy path, the ELI5 toy
  demo, the edge cases and all three exercise solutions.
* dataclasses for the stateful algorithm, pydantic models for configuration
  and for the glossary — the same pattern in every module of this series.
* Fixed seeds everywhere (`set_global_seed`); every stochastic choice in this
  module is actually fully deterministic, so all numbers below are exact.
* Self-checks: `main()` ends with assert-based invariants (SELF-CHECK block)
  so a learner can verify the whole module by running it.
* Pure numpy/scipy/networkx implementations; torch/PyG are optional and
  guarded behind try/except ImportError.

---

1. Concept Summary (ELI5)
-------------------------

Imagine a robot walking around a town where houses are connected by one-way
streets. At every house the robot flips a coin: with chance `alpha` it keeps
walking down a random street, and with chance `1 - alpha` it teleports back
to its favorite house (the "source"). If you let the robot walk forever and
count how often it visits each house, those visit frequencies are the
Personalized PageRank scores. Houses that are easy to reach from the source,
through many well-connected routes, get high scores; far-away houses get low
scores. A dead-end street (a "dangling node") would trap the robot, so we add
a kind rule: anyone reaching a dead end teleports to a uniformly random house
instead. Because the robot keeps coming home, the scores concentrate around
the source's neighborhood: that is why PPR is the standard tool for "tell me
who/what is close to this node" questions on graphs.

2. Use Cases
------------

2.1 Web search and personalized ranking. The original PageRank ranked every
page by simulating a random surfer who teleports to a *uniformly random* page
most of the time; Personalized PageRank (PPR) changes only the teleport: the
surfer restarts at a page you care about — a user's bookmarks, a query
session, or a topical seed set. This turns a global importance measure into a
*relevance-to-you* measure, which is exactly what a search engine needs when
the same query means different things to different people. If you teleport to
cooking pages, then recipe sites and food blogs accumulate mass even if the
whole web considers them obscure; if you teleport to physics pages, arXiv
preprints and department homepages dominate. The math is identical, only the
teleport vector rho changes, which makes PPR a plug-in for personalization at
industrial scale. Modern systems often approximate it (Monte-Carlo walks,
push-based local updates) because recomputing exact scores for every user is
too expensive, but the *definition* that this module implements is the
reference point every approximation is judged against. Understanding PPR also
explains why search results feel "inside your bubble": the teleport vector
literally biases the stationary distribution toward your own corner of the
web graph, and no amount of ranking cleverness removes that.

2.2 "People You May Know" friend recommendation. Social networks generate
friend suggestions with PPR because the question is naturally phrased in
walk language: "which users would a random walker who keeps restarting at
*me* visit most often?" Every friend of a friend is two hops away, and the
walker reaches them through many parallel two-hop paths, so their mass is
high; celebrities are globally famous but only weakly connected to you, and
PPR correctly discounts them because the walk rarely crosses their celebrity
neighborhood before teleporting home. The damping factor alpha controls how
adventurous the suggestion engine is: alpha close to 1 lets the walker wander
far, surfacing distant-but-interesting accounts; small alpha keeps everything
within tight local circles. Production teams use PPR over the friendship
graph, sometimes blended with content signals, because it is parameter-light,
interpretable (score = expected visit frequency), and robust: adding a few
spam edges cannot swing the stationary distribution much when alpha is
moderate. The karate-club experiment in this module is a miniature of exactly
this: teleport to node 0 and observe that his own faction members dominate
the ranking while the opposing leader only appears because the two factions
were socially entangled — the same dynamic that separates genuine friends
from mere acquaintances at scale.

2.3 Local community detection (seeded community search). Instead of
partitioning the whole graph, many applications ask for the community *around
one node*: map a neighborhood around a protein, a subreddit around a topic,
a fraud ring around a known-bad account. PPR is the workhorse behind these
"sweep" methods: compute the PPR vector from the seed, sort nodes by score,
and sweep down the sorted list while tracking a conductance-like quality
score; the best prefix found during the sweep is declared the community.
The reason it works is the localization property this module measures
directly: with moderate alpha, the walk's stationary distribution is nearly
confined to the seed's dense region, so the top-ranked nodes form a natural
candidate set. Unlike global clustering (which must cut everywhere at once
and therefore dilutes small communities), the PPR sweep adapts to the seed
and finds communities of any shape or size. Classic published examples
include the Andersen–Chung–Lang local clustering algorithm and the many
"PageRank-Nibble" style methods in the literature. Our alpha-sweep figure
shows the effect that makes this possible on karate: teleport mass on the
source's true faction stays above 0.87 up to alpha = 0.7, then bleeds away as
the walker mixes globally — a concrete picture of the locality/community
trade-off that practitioners tune by choosing alpha.

2.4 Fraud and money-laundering ring detection. In a transaction graph,
accounts are nodes and transfers are directed edges. Investigators usually
hold a small set of confirmed-bad accounts (the seeds) and need to find the
rest of the ring: mule accounts, shell companies, and the launderers'
infrastructure. PPR fits perfectly because dirty money literally *flows*,
and a walk is a formal model of flow: teleporting to the known-bad seeds and
ranking all accounts by PPR surfaces the counterparties that are most
intensively connected to the fraud, not merely adjacent to it. A mule that
only receives one transfer from one bad account gets a small score; a hub
account that sits on many multi-hop money paths between bad nodes gets a
large score even if it never transacted with a seed directly. The damping
factor becomes a policy knob: high alpha follows long laundering chains
(placement, layering, integration span many hops), low alpha confines the
investigation to immediate accomplices. Analysts also exploit the dangling
correction we implement: accounts that only receive money and never pay out
are dangling nodes, and the uniform-teleport rule guarantees their mass is
re-shared rather than silently lost, keeping scores comparable. The same
reasoning applies to fake-review rings, bot-network detection, and insider-
threat analysis — any setting where "guilty by connectivity to known seeds"
is the operational question.

2.5 Disease-gene prioritization in molecular networks. When a genome-wide
study implicates hundreds of loosely-associated genes, biologists ask which
of them are most central to the disease mechanism. The standard formal
answer treats the protein–protein interaction network as a graph, teleports
to the seed set (known disease genes), and ranks all other genes by
Personalized PageRank. Genes earn high scores when they sit on many short
paths between seeds — i.e., when they are plausible members of the same
molecular machinery — even if no experiment has yet linked them to the
disease. The method has been used repeatedly (network-based "guilt by
association" analyses; random-walk-with-restart, which is exactly PPR with
restart probability 1 - alpha, is a standard variant) because the biology
itself is diffuse: diseases rarely reduce to one gene, and a walk that
spreads mass over the local interactome captures that diffuseness better
than a nearest-neighbor lookup. Choosing alpha mirrors biological intuition:
protein interactions are noisy, so allowing longer walks (higher alpha)
smooths over spurious edges, at the cost of blurring the boundary between
related pathways. Our module cannot run interactome data, but the karate
experiment reproduces the entire methodology — seed choice, ranking,
community-mass accounting, alpha sensitivity — at a scale a beginner can
read line by line, and the same code path would run unchanged on a
biological graph.

2.6 Semi-supervised node classification (the APPNP lineage). Suppose only a
few nodes carry labels (say 10% of a citation network's topics). Label
propagation asks: how do the labels diffuse along edges? A principled answer
uses PPR: teleport to the labeled nodes of class k (with teleport weight
proportional to confidence) and read each unlabeled node's class-k PPR score
as its belief. The modern neural descendant is APPNP (Approximate Personalized
Propagation of Neural Predictions, Klicpera et al., 2019), which trains a
network to produce per-class *teleport weights* and then spreads them with
exactly the power iteration this module implements — pi <- alpha * P^T pi +
(1 - alpha) * rho, iterated K times. APPNP's authors found that replacing a
stack of learned propagation layers with this fixed linear diffusion is both
faster and more accurate, because the PPR operator encodes the right
inductive bias (short-range propagation with a teleport prior) without
letting the model corrupt it during training. Exercise 2 of this module is a
miniature of that idea: we predict each karate node's faction by comparing
the faction masses of its own PPR vector at various alpha values, and we see
the same trade-off APPNP tunes — too little propagation ignores the graph,
too much smears labels across community boundaries.

2.7 Citation influence and literature navigation. Given a focal paper, which
earlier work actually underpins it, and which later work carries its ideas
forward? A directed citation graph (edges from a paper to the works it cites)
answers this with PPR in both directions. Teleporting to the focal paper and
running PPR over *out-edges* ranks its intellectual ancestry: foundational
references accumulate mass because many citation chains from the focal paper
funnel into them. Running PPR over reversed edges (cites -> cited flipped)
ranks its descendants: the papers whose citation neighborhoods most overlap
the focal paper's. Bibliometric indicators built this way are more robust
than raw citation counts because PPR weights a citation by the importance of
the *citing* paper, not just by counting — one citation from a field
cornerstone outweighs ten from peripheral papers, exactly as PageRank weighs
hyperlinks. The synthetic directed citation graph in this module is built for
this use case: its oldest paper cites nothing (a dangling node, in-degree 4),
and we measure that 43.7% of the walk's mass would leak out of the system
without the standard dangling correction — a concrete demonstration of why
every serious implementation must handle dead ends, and of how the correction
redistributes foundational mass back over the whole literature.

2.8 Entity linking and knowledge-graph query expansion. Question-answering
and search systems resolve mentions ("Apple", "Java", "Washington") to
knowledge-graph entities by scoring candidate entities against the mention's
context. PPR supplies the score: build a graph whose nodes are entities,
types and surface forms, teleport to the anchor nodes mentioned in the query
(a known entity, a type constraint), and rank candidates by their stationary
mass. The mechanism gracefully handles ambiguity: for "Java" in a programming
context, the teleport anchors (an IDE node, a language type) feed mass into
the island-of-Java entity only through long, weak paths, so it ranks low;
the programming language collects mass through dense co-mention edges.
Query expansion works the same way in the reverse direction: the top-ranked
nodes around a seed entity are the natural vocabulary for reformulating or
broadening the query. Because PPR is a single linear-algebra object
((I - alpha P^T) pi = (1 - alpha) rho, solved exactly in this module with
scipy.sparse.linalg.spsolve), it composes: mixtures of seed sets produce
mixtures of rankings, a linearity property we verify numerically in Exercise
1 (union of two sources equals the average of their PPR vectors to within
1e-12). That property is what lets engineers precompute, cache, and blend
rankings at web scale.

3. Questions This Module Answers
--------------------------------

**Conceptual**

3.1  What is the difference between PageRank and Personalized PageRank?
3.2  Why does the teleport vector rho make the walk well-defined even on
     graphs where a plain random walk has no stationary distribution?
3.3  What does the damping factor alpha control, and what qualitatively
     happens at alpha -> 0 and alpha -> 1?
3.4  Why is PPR called a "diffusion" of the source node's importance?
3.5  Why do PPR scores concentrate on the source's community, and when do
     they fail to?

**Mathematical**

3.6  Why is the update rule pi <- alpha P^T pi + (1 - alpha) rho a
     contraction with factor alpha, and why does that guarantee a unique
     fixed point (the Banach argument, without proof machinery)?
3.7  Why does solving the sparse linear system (I - alpha P^T) pi =
     (1 - alpha) rho give the exact same vector the power iteration
     converges to?
3.8  What is a dangling node, why does it break naive implementations, and
     why is "teleport uniformly from dangling nodes" the standard fix?
3.9  How does the L1 stopping rule relate to the true distance between the
     iterate and the exact fixed point?
3.10 Why must the teleport weights be non-negative, and why is it safe that
     we normalize them inside the class?

**Practical / Hands-On**

3.11 How do I row-normalize an adjacency matrix with scipy.sparse, keeping
     the code correct when some rows are all zero?
3.12 How do I validate my PageRank implementation against networkx to within
     1e-6, and what two keyword arguments make the comparison apples-to-apples?
3.13 How do I turn a ranking into a measurable classification-style metric
     (fraction of top-k ranked nodes in the source's true faction)?
3.14 How do I choose max_iter and tol so that the iterative answer is
     trustworthy but still instant on karate-scale graphs?

**Debugging & Failure Modes**

3.15 Why does my PPR sum to less than 1 on a directed graph (mass leak), and
     which nodes cause it?
3.16 What happens if I teleport to a node that does not exist, set alpha = 0
     or alpha = 1, feed negative teleport weights, or pass something that is
     not a networkx graph — and what exception should I expect?
3.17 Why does networkx's default `pagerank(..., personalization=...)` use a
     different dangling-node convention than the textbook, and how do the two
     conventions show up as a small numeric difference?

**Evaluation**

3.18 How localized is PPR really? What fraction of the mass stays on the
     source's true community as alpha sweeps from 0.1 to 0.99?
3.19 How many power iterations does convergence take at tol = 1e-13, and how
     does that number grow as alpha -> 1?
3.20 When I only need a rough local ranking, how much can I relax tol before
     the top-10 ordering starts to wobble?

4. Assumptions
--------------

* **Environment (verified in this sandbox):** Python 3.12.16; numpy 2.1.3;
  scipy 1.14.1; scikit-learn 1.5.2; matplotlib 3.9.2; networkx 3.6.1;
  pydantic 2.12.5; pandas 2.2.3. torch and torch_geometric are NOT installed
  and are never imported outside a try/except guard.
* **Data format:** networkx `Graph` (undirected) or `DiGraph`. Undirected
  graphs are converted with `G.to_directed()`, i.e. every edge becomes two
  directed edges — documented choice, applied to karate because PPR was
  designed for directed webs and because bidirected edges are the standard
  undirected-graph convention (networkx does the same internally).
* **Unweighted graphs:** our implementation ignores edge attributes.
  Zachary's karate graph DOES carry integer `weight` attributes (number of
  observed interactions), and `nx.pagerank` uses them by default — so the
  mandatory cross-validation passes `weight=None` to networkx for a fair
  unweighted comparison. Difference between weighted and unweighted PPR on
  karate is about 0.02 max-abs (measured), i.e. visible but small.
* **Interpretation choice — alpha:** we follow the card's update rule
  pi <- alpha P^T pi + (1 - alpha) rho and networkx's convention: alpha is
  the *continue-walking* probability (damping), 1 - alpha is the teleport
  probability. The card's prose sentence calls alpha the "teleport
  probability"; we resolve the contradiction in favor of the equation.
* **Interpretation choice — dangling nodes:** we implement the classic
  textbook correction (Langville & Meyer; original Brin–Page formulation):
  a dangling node's row of the transition matrix is the UNIFORM
  distribution. networkx's *default* instead reuses the personalization
  vector as dangling weights; we therefore pass `dangling={node: 1/N}`
  explicitly in every networkx comparison so both sides use the textbook
  rule (measured max difference otherwise; on graphs with reachable
  dangling nodes the two conventions give genuinely different rankings).
* **Teleport normalization:** any non-negative, non-all-zero teleport dict is
  normalized to sum 1 inside `fit()`; a single int `teleport` means
  "all mass on that node". Node ids are assumed integer-compatible in the
  pydantic config (both datasets used here comply).
* **Convergence:** power iteration stops when the L1 change of the whole
  vector is below `tol` (default 1e-13, tight enough that the answer matches
  the exact linear solve to ~1e-14). Exceeding `max_iter` raises
  `RuntimeError` (fail loudly) — a deliberate choice, documented here and
  demonstrated in the edge cases.
* **Scope limits:** no Monte-Carlo PPR, no push-approximation, no weighted
  graphs, no multi-graphs. Everything runs on graphs of karate scale
  (tens of nodes) in well under a second.

5. Source Datasets
------------------

* **Zachary's karate club** — `networkx.karate_club_graph()`. 34 nodes,
  78 undirected edges. Bundled with NetworkX (BSD-3 licensed package);
  the original data is from W. W. Zachary, "An Information Flow Model for
  Conflict and Fission in Small Groups", Journal of Anthropological Research
  33, 452–473, 1977. Schema: nodes are integers 0..33 (0 = "Mr. Hi", the
  instructor; 33 = the club officer/administrator); each node carries one
  attribute `club` in {"Mr. Hi", "Officer"} (the faction each member joined
  after the club split — the standard ground-truth 2-way labeling used in
  hundreds of papers); edges carry an integer `weight` attribute counting
  interactions (ignored here, see Assumptions). Faction sizes: 17 "Mr. Hi"
  and 17 "Officer" (verified in this run).
* **Synthetic directed citation graph** — generated in-file by
  `make_synthetic_citation_graph(seed=42)` so nothing is downloaded or
  fabricated. Schema: 12 nodes = papers, node id i with attribute
  `year = 1998 + i` (paper 0 is the oldest); directed edge (i, j) means
  "paper i cites paper j"; construction rule: every paper i >= 1 cites its
  immediate predecessor i-1, plus each older paper j < i-1 independently
  with probability 0.35 under the fixed seed. The generator produces 12
  nodes / 27 edges, a directed acyclic graph, and exactly one dangling node
  (paper 0, which cites nothing but is cited 4 times — deliberately
  reachable, so the dangling correction measurably matters). Fixed seed =>
  identical graph on every run.

6. Working Code Map
-------------------

* `set_global_seed(seed)` — seeds `random` and `numpy.random` (called first
  in `main()`; this module is deterministic regardless, but the pattern is
  uniform across the series).
* `section(title)` — pretty-prints `"=" * 78` section headers.
* `show_figure()` — calls `plt.show()` only when the matplotlib backend is
  interactive (headless-safe; figures are saved with dpi=150 regardless).
* `Term`, `Glossary` (pydantic) — glossary registry with `print_glossary()`
  and `lookup(name)`.
* `PPRConfig` (pydantic) — alpha, max_iter, tol, teleport (int source id or
  dict of weights) with validators (0 < alpha < 1 with explanatory
  messages; non-negative, not-all-zero teleport weights; positive ints).
* `PersonalizedPageRank` (dataclass) — the core class: `fit(graph)` runs
  power iteration with the uniform dangling correction, also solves the
  exact sparse system, and stores `scores()`, `top(k)`, `to_frame()`,
  `l1_history_`, `n_iter_`, `pi_exact_`, `dangling_nodes_`.
* `make_synthetic_citation_graph(seed)` — in-file dataset generator.
* `happy_path_karate()` — PPR from Mr. Hi (node 0) on karate: ranking,
  faction purity, exact-solve check, networkx cross-validation.
* `directed_citation_demo()` — PPR on the directed citation graph with a
  reachable dangling node; quantifies the mass leak of the uncorrected
  variant.
* `eli5_walkthrough()` — 6-node toy graph, one printed step per line.
* `demonstrate_edge_cases()` — 9 cases, each wrapped in try/except with
  PASS/FAIL output.
* `make_figures()` / `plot_*` helpers — save the four figures of section 8.
* `Exercise1Solution`, `Exercise2Solution`, `Exercise3Solution` (dataclasses)
  — solutions with `run()` returning pandas DataFrames and `plot()` saving
  figure files (hints only are shown in section 10).
* `guarded_pyg_note()` — optional torch/PyG information (absent here).
* `main()` — drives everything and ends with the SELF-CHECK block.

7. ELI5 Code Walkthrough
------------------------

`eli5_walkthrough()` narrates Personalized PageRank on a 6-node toy town
(5 streets plus one dead end) as if speaking to a five-year-old, printing
ONE step per line: it shows the starting pile of "coins" (the teleport
vector, all coins at house 0), then each power-iteration round in which a
coin-holder keeps walking with chance alpha = 0.6 or goes home with chance
0.4, printing the coin counts rounded to 3 decimals and how much the counts
moved (the L1 change). It explicitly prints what happens at the dead-end
house 5 (a dangling node): "the coins there are shared equally among ALL
houses so nothing gets lost". It finishes by comparing the walked counts
with the exact solve, showing they agree, and prints the final ranking.
Run the module and read the `ELI5 WALKTHROUGH` section top to bottom —
every number the narration mentions is computed in that function.

8. Visualization
----------------

All figures are saved to the CURRENT working directory at dpi=150.

* `fig_04_ppr_graph_and_scores.png` — panel 1 (input): karate club drawn
  with nodes colored by true faction (Mr. Hi vs Officer). Panel 2 (outcome):
  the same layout with nodes colored by PPR score from node 0; the source
  node 0 is enlarged, starred and annotated so you can see the diffusion
  radiating from it.
* `fig_04_ppr_convergence.png` — panel 1 (processing): L1 change of pi per
  power iteration on a semilogy axis with the tol line — a straight-ish
  geometric decay. Panel 2 (processing): the distance of each iterate to
  the exact spsolve answer, also semilogy, showing the iteration lands
  ~1e-14 from the truth.
* `fig_04_ppr_ranking_and_alpha.png` — panel 1 (outcome): top-15 ranked
  karate nodes as a bar chart, bars colored by true faction (a visual
  purity check). Panel 2 (outcome): the alpha sweep 0.1..0.99 — fraction of
  total PPR mass sitting on Mr. Hi's true faction, plus the mass on the
  source node alone and the degree-proportional limit line, showing
  localization giving way to global mixing.
* `fig_04_ppr_citation.png` — the directed synthetic citation graph with
  node size and color proportional to PPR mass from paper 11; the source is
  starred and the dangling foundational paper 0 is annotated.
* `fig_04_ppr_ex1_group_similarity.png` — Exercise 1: similarity
  (1 - total-variation distance) between the Mr. Hi-PPR, Officer-PPR and
  their union teleport mixtures.
* `fig_04_ppr_ex2_alpha_accuracy.png` — Exercise 2: faction-prediction
  accuracy of PPR mass argmax as a function of alpha.
* `fig_04_ppr_ex3_citation_influence.png` — Exercise 3: per-paper PPR from
  paper 11 with and without the dangling correction (the leak).

9. Expected Outcomes
--------------------

All numbers below are deterministic for this file (fixed seeds, no
stochasticity) and were measured in this environment with exactly this code.

* **Karate happy path (alpha = 0.85, teleport = {0: 1}, tol = 1e-13):**
  power iteration converges in **92 iterations**, final L1 change
  **8.3e-14**; `sum(pi) = 1.0` (error < 1e-12); `max |pi_iter - pi_exact| =
  2.6e-14` (the SELF-CHECK requires < 1e-6); `max |pi - networkx.pagerank(
  ..., personalization={0:1}, weight=None, dangling=uniform, tol=1e-13)| =
  9.1e-13` (SELF-CHECK requires < 1e-6). Score of the source node 0:
  **0.266374**; mass on Mr. Hi's 17-node faction: **0.776777**; top-10
  ranked nodes are [0, 1, 2, 33, 3, 5, 6, 13, 32, 7] and the fraction of
  them truly in Mr. Hi's faction is exactly **0.8** (nodes 33 and 32 are
  Officer-side: the two factions were socially entangled, and the opposing
  leader is genuinely close to Mr. Hi in walk distance).
* **Alpha sweep (mass on Mr. Hi's faction):** 0.9928 (alpha=0.1), 0.9834,
  0.9715, 0.9562, 0.9363, 0.9098, 0.8727, 0.8169, 0.7768 (alpha=0.85),
  0.7224 (0.9), 0.6440 (0.95), 0.5499 (0.99). The degree-proportional
  mixing limit (mass of Mr. Hi degrees / total degree = 81/156) is 0.5192,
  so at alpha = 0.99 the walk is nearly globally mixed. Top-10 purity is
  1.0 for alpha <= 0.7, then 0.9 / 0.8 / 0.8 / 0.7 / 0.6 for
  0.8 / 0.85 / 0.9 / 0.95 / 0.99. Interpretation (measured, and honest):
  on this small, well-mixed graph the community mass FALLS with alpha —
  at low alpha mass sits on the source node itself, at high alpha the walk
  mixes to the global degree distribution; "community localization" is a
  mid-alpha phenomenon and always relative to the degree baseline.
* **Directed citation demo (PPR from paper 11, alpha = 0.85):** 47
  iterations, `sum(pi) = 1.0`; top-5 scores (paper, score): (0, 0.1697),
  (11, 0.1620), (1, 0.1607), (2, 0.1328), (4, 0.0843) — the dangling
  foundational paper 0 ranks first. WITHOUT the dangling correction the
  same computation sums to 0.5629, i.e. **43.71% of the mass leaks** out
  of the graph. networkx agreement (uniform `dangling=`, `weight=None`):
  max difference **2.0e-13**.
* **Teleport mass all on the dangling node** (paper 0): sums to 1.0
  (top-3: paper 0 = 0.3301, paper 1 = 0.1556, paper 2 = 0.1201) — a valid
  distribution, because the dangling rule keeps recycling mass.
* **Edge cases:** all 9 demonstrations print PASS (wrong-value cases raise
  `ValueError` — pydantic ValidationError IS a ValueError — wrong-type cases
  raise `TypeError`, and the too-tight-budget case raises `RuntimeError`).
* **Exercises (measured by this module):** (1) the union teleport PPR
  equals the average of the two single-source PPRs to max-abs difference
  **2.6e-14** (linearity of the PPR operator); 1 - TV similarities:
  Mr.Hi-vs-Officer = **0.5003**, Mr.Hi-vs-Union = **0.7502**,
  Officer-vs-Union = **0.7502** (the union sits exactly midway, as
  linearity predicts: sim(A, union) = (1 + sim(A, B)) / 2);
  (2) faction-prediction accuracy from each node's own PPR argmax is
  **1.0 for every alpha <= 0.95** (karate is strongly faction-assortative;
  even tiny alpha works because a node's self-mass votes for its own
  faction), then collapses as the walk mixes globally: **0.941 at
  alpha = 0.99, 0.559 at 0.995, 0.500 at 0.999** (pure majority vote);
  (3) removing the dangling correction leaks **43.71%** of the mass and
  reorders the top-3 from [paper 0, 11, 1] (with fix) to [11, 1, 0]
  (without) — the foundational paper loses its lead because its mass
  vanishes instead of being recycled.
* **Runtime:** the full `main()` finishes in a few seconds (< 10 s on this
  machine), far under the 120 s budget.

10. Exercises
-------------

**Exercise 1 (group similarity via multi-seed teleport).** Compute the PPR
of Mr. Hi's leadership (teleport {0: 1}), the PPR of the Officer (teleport
{33: 1}), and the PPR of the union leadership (teleport {0: 0.5, 33: 0.5}).
Compare the three vectors with 1 - total-variation distance, i.e.
`1 - 0.5 * sum|pi_A - pi_B|`, and check the linearity prediction.
*Hint:* the PPR map is LINEAR in the teleport vector rho — a 50/50 mixture
of teleports must give the 50/50 mixture of the two PPR vectors; assert it
instead of eyeballing.

**Exercise 2 (community prediction with varying alpha).** For every karate
node v, compute PPR from v and predict v's faction by the faction with more
PPR mass. Sweep alpha from 0.1 all the way to 0.999 and plot accuracy.
Where does it degrade, and why does the rule survive both very small and
moderate alpha? *Hint:* for each alpha you need 34 PPR solves (all tiny).
At small alpha each node's PPR is nearly a point mass on itself — think
about which faction that point mass votes for. At very large alpha every
node's PPR approaches the SAME global distribution — think about what
argmax over faction mass returns then.

**Exercise 3 (directed influence and the dangling correction).** On the
synthetic citation graph, rank papers by PPR from paper 11. Then build the
leaky variant that does NOT fix dangling rows and compare: which papers
rise/fall, how much total mass disappears, and why did the foundational
paper's rank change? *Hint:* with the correction, mass reaching paper 0 is
re-shared uniformly over everyone (including non-ancestors); without it,
that mass just vanishes — recompute both rankings and diff them.

Solutions are in the EXERCISE SOLUTIONS section of the code (`Exercise1Solution`,
`Exercise2Solution`, `Exercise3Solution`); hints above are deliberately not
solutions.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from scipy.sparse.linalg import spsolve

import matplotlib

# Headless-safe backend: this sandbox has no DISPLAY, so force the
# non-interactive Agg renderer BEFORE pyplot is imported (unless the user
# explicitly set MPLBACKEND, e.g. to keep an interactive backend).
if not os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must come after use("Agg"))

from pydantic import BaseModel, Field, field_validator  # noqa: E402


# ---------------------------------------------------------------------------
# Small shared helpers (same pattern in every module of the series)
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

    terms: Dict[str, Term] = Field(default_factory=dict)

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
        name="PageRank",
        eli5="A score for every house in a town saying how often a wandering robot that keeps teleporting will visit it.",
        formal_definition="The stationary distribution of a random walk on a graph with a teleport (restart) probability, originally applied to the web graph by Page & Brin (1998).",
        everyday_example="Google's original recipe for deciding which web pages are important: pages linked from many important pages are important.",
    ))
    g.add(Term(
        name="Personalized PageRank (PPR)",
        eli5="Same wandering robot, but it always teleports back to YOUR favorite house, so scores measure closeness to you.",
        formal_definition="PageRank where the teleport distribution rho is concentrated on one seed node (or a seed set) instead of uniform; the unique fixed point of pi = alpha * P^T pi + (1 - alpha) * rho.",
        everyday_example="'People You May Know': restart a random walk at your profile and rank everyone by visit frequency.",
    ))
    g.add(Term(
        name="Damping factor (alpha)",
        eli5="The coin-flip chance that the robot keeps walking instead of going home; bigger alpha means longer trips.",
        formal_definition="Probability 0 < alpha < 1 that the walker follows an out-edge at each step; 1 - alpha is the teleport probability. It also equals the contraction factor of the power iteration.",
        everyday_example="In 'six degrees of separation', alpha decides how many degrees you're allowed to wander before starting over.",
    ))
    g.add(Term(
        name="Teleport vector (rho)",
        eli5="The list of houses the robot can go home to, with how much it likes each.",
        formal_definition="A non-negative vector rho summing to 1 giving the restart distribution of the random walk; personalization is the choice of rho.",
        everyday_example="Your bookmarks bar: the robot restarts on one of the bookmarked pages, not a random web page.",
    ))
    g.add(Term(
        name="Dangling node",
        eli5="A dead-end house: once you enter, no street leaves it.",
        formal_definition="A node with zero out-degree, so its row of the row-normalized adjacency is undefined; the standard correction replaces that row with the uniform distribution so the transition matrix stays stochastic.",
        everyday_example="A web page with no outgoing links; the browser 'back' button plays the role of the teleport.",
    ))
    g.add(Term(
        name="Power iteration",
        eli5="Repeat the same small update over and over until the numbers stop moving.",
        formal_definition="Fixed-point iteration pi <- alpha P^T pi + (1 - alpha) rho, stopped when the L1 change drops below a tolerance; converges geometrically at rate alpha.",
        everyday_example="Refreshing your estimate of tomorrow's weather from today's, day after day, until the forecast stabilizes.",
    ))
    g.add(Term(
        name="Stationary distribution",
        eli5="The 'after forever' visit frequencies of the wandering robot.",
        formal_definition="A probability vector pi with pi = pi Q for transition matrix Q; here Q is the teleport-corrected chain, whose stationary distribution exists and is unique for 0 < alpha < 1.",
        everyday_example="The long-run fraction of days a monopoly player spends on each square.",
    ))
    g.add(Term(
        name="Row-stochastic / column-stochastic matrix",
        eli5="A table of move probabilities whose rows (or columns) each add up to 1.",
        formal_definition="P is row-stochastic when every row sums to 1 (probabilities of moving from one node to all others); P^T is then column-stochastic. PageRank updates use alpha * P^T pi with P the row-normalized adjacency.",
        everyday_example="A bus timetable grid where each row (one stop) lists the shares of passengers going to every other stop, summing to 100%.",
    ))
    g.add(Term(
        name="L1 norm",
        eli5="Add up all the absolute differences between two lists of numbers.",
        formal_definition="||x||_1 = sum_i |x_i|; used both as the stopping rule (L1 change of pi between iterations) and as a distance between distributions (total variation is half of it).",
        everyday_example="Comparing two shopping lists by the total amount of stuff that differs.",
    ))
    g.add(Term(
        name="Markov chain",
        eli5="A random process where tomorrow only depends on today, not on the past.",
        formal_definition="A memoryless random process on states with transition probabilities Q[i, j]; PageRank's random walk with teleport is a Markov chain, and PPR is a function of its stationary distribution.",
        everyday_example="A board game where your next square depends only on the square you're on and the dice.",
    ))
    g.add(Term(
        name="Sparse matrix",
        eli5="A huge grid stored by remembering only the non-empty cells.",
        formal_definition="A matrix stored in compressed form (CSR/COO) exploiting that most entries are zero; scipy.sparse handles them, and spsolve factorizes sparse linear systems.",
        everyday_example="A city map that stores only the streets, not every empty block.",
    ))
    return g


# ---------------------------------------------------------------------------
# Configuration (pydantic) with real input validation
# ---------------------------------------------------------------------------
class PPRConfig(BaseModel):
    """Configuration for PersonalizedPageRank.

    `teleport` is EITHER a single source node id (int: all teleport mass on
    that node) OR a dict {node_id: weight} of per-node teleport weights
    (non-negative, not all zero; normalized to sum 1 inside `fit`).
    """

    alpha: float = 0.85
    max_iter: int = 1000
    tol: float = 1e-13
    teleport: Union[int, Dict[int, float]] = 0

    @field_validator("alpha")
    @classmethod
    def _check_alpha(cls, v: float) -> float:
        if v <= 0.0:
            raise ValueError(
                f"alpha must satisfy 0 < alpha < 1, got {v}. alpha is the "
                "probability of CONTINUING the walk; alpha = 0 means the walker "
                "teleports every step, so the iteration collapses to pi = rho "
                "instantly and no graph information is used."
            )
        if v >= 1.0:
            raise ValueError(
                f"alpha must satisfy 0 < alpha < 1, got {v}. alpha = 1 means the "
                "walker NEVER teleports: the iteration loses its contraction "
                "guarantee, mass can leak at dangling nodes, and on many graphs "
                "no unique stationary distribution exists (the walk gets stuck "
                "in whichever sink it first falls into)."
            )
        return float(v)

    @field_validator("max_iter")
    @classmethod
    def _check_max_iter(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"max_iter must be a positive integer, got {v}.")
        return int(v)

    @field_validator("tol")
    @classmethod
    def _check_tol(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {v}.")
        return float(v)

    @field_validator("teleport")
    @classmethod
    def _check_teleport(cls, v: Union[int, Dict[int, float]]) -> Union[int, Dict[int, float]]:
        if isinstance(v, bool):  # bool is an int subclass; reject explicitly
            raise TypeError("teleport must be a node id (int) or a dict of weights, not a bool.")
        if isinstance(v, (int, np.integer)):
            if int(v) < 0:
                raise ValueError(f"teleport node id must be non-negative, got {v}.")
            return int(v)
        if isinstance(v, dict):
            if len(v) == 0:
                raise ValueError("teleport dict must not be empty.")
            for node, w in v.items():
                if isinstance(w, bool) or not isinstance(w, (int, float, np.floating, np.integer)):
                    raise TypeError(f"teleport weight for node {node!r} must be a number, got {type(w).__name__}.")
                if w < 0:
                    raise ValueError(
                        f"teleport weights must be non-negative (they are a "
                        f"probability distribution), got {w} for node {node!r}."
                    )
            if sum(float(w) for w in v.values()) <= 0:
                raise ValueError("teleport weights must not all be zero (rho would not be a probability vector).")
            return {int(k): float(w) for k, w in v.items()}
        raise TypeError(
            f"teleport must be a node id (int) or a dict {{node: weight}}, got {type(v).__name__}."
        )


# ---------------------------------------------------------------------------
# Core algorithm class (dataclass, trivially constructible)
# ---------------------------------------------------------------------------
@dataclass
class PersonalizedPageRank:
    """Personalized PageRank by power iteration, validated against an exact
    sparse linear solve.

    Usage:
        model = PersonalizedPageRank(PPRConfig(alpha=0.85, teleport=0)).fit(G)
        scores = model.scores()            # np.ndarray aligned with model.nodes_
        top10  = model.top(10)             # [(node, score), ...] descending
    """

    config: PPRConfig = field(default_factory=PPRConfig)
    # --- fitted state (populated by fit) ---
    nodes_: Optional[List[Any]] = None
    index_: Optional[Dict[Any, int]] = None
    pi_: Optional[np.ndarray] = None          # power-iteration result
    pi_exact_: Optional[np.ndarray] = None    # spsolve result (validation)
    rho_: Optional[np.ndarray] = None         # normalized teleport vector
    n_iter_: int = 0
    l1_history_: List[float] = field(default_factory=list)
    err_history_: List[float] = field(default_factory=list)   # |pi_t - pi_exact|_inf
    converged_: bool = False
    dangling_nodes_: List[Any] = field(default_factory=list)

    # -- public API ---------------------------------------------------------
    def fit(self, graph: nx.Graph) -> "PersonalizedPageRank":
        """Run power iteration (+ exact solve) on `graph`. Returns self."""
        if not isinstance(graph, nx.Graph):
            raise TypeError(
                f"PersonalizedPageRank.fit expects a networkx Graph or "
                f"DiGraph, got {type(graph).__name__}. Convert your data "
                f"with networkx first (e.g. nx.from_edgelist(...))."
            )
        if graph.number_of_nodes() == 0:
            raise ValueError(
                "PPR is undefined on an empty graph: there are no nodes to "
                "walk between and the teleport vector would have zero length."
            )

        nodes = list(graph.nodes())
        index = {n: i for i, n in enumerate(nodes)}
        n = len(nodes)

        # Row-normalized transition matrix P with the textbook dangling fix:
        # rows with zero out-degree become the uniform distribution, so P is
        # genuinely stochastic and no probability mass can leak.
        p_matrix, dangling_idx = self._transition_matrix(graph, nodes, index)
        self.nodes_, self.index_ = nodes, index
        self.dangling_nodes_ = [nodes[i] for i in dangling_idx]

        # Teleport vector rho: single id -> point mass; dict -> normalized.
        rho = self._teleport_vector(graph, index, n)
        self.rho_ = rho  # keep it: the ELI5 walkthrough narrates from rho

        alpha = self.config.alpha
        pi = rho.copy()
        self.l1_history_, self.err_history_ = [], []
        for _ in range(self.config.max_iter):
            new_pi = alpha * (p_matrix.T @ pi) + (1.0 - alpha) * rho
            l1 = float(np.abs(new_pi - pi).sum())
            pi = new_pi
            self.l1_history_.append(l1)
            if l1 < self.config.tol:
                self.converged_ = True
                break
        self.pi_ = pi
        self.n_iter_ = len(self.l1_history_)
        if not self.converged_:
            raise RuntimeError(
                f"Power iteration did not converge within max_iter="
                f"{self.config.max_iter} steps (last L1 change "
                f"{self.l1_history_[-1]:.3e} >= tol {self.config.tol:.1e}). "
                f"Increase max_iter or loosen tol."
            )

        # Exact solution of (I - alpha P^T) pi = (1 - alpha) rho. Because the
        # spectral radius of alpha P^T is <= alpha < 1, this system is always
        # nonsingular; comparing against it is our validation invariant.
        identity = sparse.identity(n, format="csr")
        system = identity - alpha * p_matrix.T
        self.pi_exact_ = np.asarray(spsolve(system.tocsc(), (1.0 - alpha) * rho))
        return self

    def scores(self) -> np.ndarray:
        if self.pi_ is None:
            raise RuntimeError("Call fit() before asking for scores.")
        return self.pi_

    def score(self, node: Any) -> float:
        return float(self.pi_[self.index_[node]])

    def top(self, k: int) -> List[Tuple[Any, float]]:
        order = np.argsort(-self.pi_)
        return [(self.nodes_[i], float(self.pi_[i])) for i in order[:k]]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "node": self.nodes_,
            "score": self.pi_,
            "rank": np.argsort(np.argsort(-self.pi_)) + 1,
        }).sort_values("rank").reset_index(drop=True)

    # -- internals ----------------------------------------------------------
    def _transition_matrix(self, graph: nx.Graph, nodes: List[Any], index: Dict[Any, int]):
        """Row-normalized adjacency; dangling rows replaced by uniform."""
        directed = graph.to_directed() if not graph.is_directed() else graph
        rows, cols, data = [], [], []
        for u, v in directed.edges():
            rows.append(index[u])
            cols.append(index[v])
            data.append(1.0)
        n = len(nodes)
        coo = sparse.coo_matrix((data, (rows, cols)), shape=(n, n))
        csr = coo.tocsr()
        out_degree = np.asarray(csr.sum(axis=1)).ravel()

        safe_degree = np.where(out_degree == 0, 1.0, out_degree)  # avoid /0 on dangling rows
        p = sparse.csr_matrix(
            (np.asarray(data) / safe_degree[coo.row], (coo.row, coo.col)), shape=(n, n)
        )
        dangling = np.where(out_degree == 0)[0]
        if dangling.size > 0:
            # Standard correction: a dangling node's row = uniform distribution
            # (teleport uniformly from dangling nodes). This keeps P stochastic
            # so mass is conserved: sum(pi) stays 1 forever.
            block = sparse.csr_matrix(
                (np.full(dangling.size * n, 1.0 / n),
                 (np.repeat(dangling, n), np.tile(np.arange(n), dangling.size))),
                shape=(n, n),
            )
            p = p + block
        return p.tocsr(), dangling

    def _teleport_vector(self, graph: nx.Graph, index: Dict[Any, int], n: int) -> np.ndarray:
        rho = np.zeros(n)
        t = self.config.teleport
        if isinstance(t, dict):
            for node, weight in t.items():
                if node not in index:
                    raise ValueError(
                        f"Teleport node {node!r} is not in the graph "
                        f"({n} nodes). Teleport mass must land on existing nodes."
                    )
                rho[index[node]] = float(weight)
            total = rho.sum()
            rho = rho / total  # normalize INSIDE: any positive weights are acceptable
        else:
            if t not in index:
                raise ValueError(
                    f"Teleport source node {t!r} is not in the graph "
                    f"({n} nodes). Teleport mass must land on existing nodes."
                )
            rho[index[t]] = 1.0
        return rho


# ---------------------------------------------------------------------------
# Dataset generator (synthetic citation graph; schema documented in section 5)
# ---------------------------------------------------------------------------
def make_synthetic_citation_graph(seed: int = 42) -> nx.DiGraph:
    """12 papers (paper i published in year 1998 + i); edge (i, j) = 'i cites j'.

    Every paper cites its immediate predecessor; older papers are cited with
    probability 0.35 (seeded). Paper 0 cites nothing => the single dangling
    node, reachable from everywhere via the citation chains.
    """
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()
    for i in range(12):
        graph.add_node(i, year=1998 + i)
    for i in range(1, 12):
        graph.add_edge(i, i - 1)
        for j in range(i - 1):
            if rng.random() < 0.35:
                graph.add_edge(i, j)
    return graph


# ---------------------------------------------------------------------------
# Optional torch / PyG comparison (guarded; NOT installed in this environment)
# ---------------------------------------------------------------------------
def guarded_pyg_note() -> None:
    """Print where PPR lives inside torch_geometric, if it is importable.

    The absent path is the one exercised here (torch/PyG are not installed);
    it must remain informational and never crash the module.
    """
    try:  # pragma: no cover - exercised only on machines with torch+PyG
        import torch  # noqa: F401
        from torch_geometric.transforms import GDC  # noqa: F401
        print("[pyg] torch_geometric IS installed: GDC(ppr) precomputes the "
              "same PPR transition matrix this module builds by hand.")
    except ImportError:
        print("[pyg] torch / torch_geometric not installed (expected in this "
              "environment) — skipping the optional PyG comparison.\n"
              "       For reference: the card lists the PyG equivalent as "
              "'N/A (GDC / APPNP base)': torch_geometric's GDC transform can "
              "compute a PPR-diffused adjacency and APPNP propagates labels "
              "with the exact power iteration implemented in this file.")


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------
def happy_path_karate() -> dict:
    """PPR from Mr. Hi (node 0) on the karate club: rank, purity, validations."""
    graph = nx.karate_club_graph()
    config = PPRConfig(alpha=0.85, max_iter=1000, tol=1e-13, teleport=0)
    model = PersonalizedPageRank(config).fit(graph)

    pi = model.scores()
    mr_hi = {n for n in graph.nodes if graph.nodes[n]["club"] == "Mr. Hi"}

    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges "
          f"(undirected -> treated as directed both ways via G.to_directed()).")
    print(f"Power iteration: {model.n_iter_} iterations, final L1 change "
          f"{model.l1_history_[-1]:.2e}, converged={model.converged_}")
    print(f"Dangling nodes in bidirected karate: {model.dangling_nodes_} (none — "
          "every node has at least one neighbor).")
    print(f"sum(pi) = {pi.sum():.12f}")
    print(f"max |pi_iter - pi_exact (spsolve)| = {np.abs(pi - model.pi_exact_).max():.2e}")

    # MANDATORY cross-validation against networkx (apples-to-apples):
    #   weight=None       -> networkx would otherwise use karate's 'weight' attrs
    #   dangling=uniform  -> networkx default reuses personalization; we use the
    #                        textbook uniform correction
    #   tol=1e-13         -> tighter than its 1e-6 default so both sides converge
    nx_scores = nx.pagerank(
        graph, alpha=0.85, personalization={0: 1.0}, max_iter=100000, tol=1e-13,
        weight=None, dangling={n: 1.0 / graph.number_of_nodes() for n in graph},
    )
    nx_vec = np.array([nx_scores[n] for n in model.nodes_])
    nx_diff = float(np.abs(nx_vec - pi).max())
    print(f"max |pi - networkx.pagerank(personalization={{0:1}})| = {nx_diff:.2e}  "
          f"(< 1e-6 required)")

    frame = model.to_frame()
    frame["club"] = [graph.nodes[n]["club"] for n in frame["node"]]
    print("\nTop-10 ranked nodes (PPR from node 0 = Mr. Hi):")
    print(frame.head(10).to_string(index=False))
    top10 = [node for node, _ in model.top(10)]
    purity = sum(1 for n in top10 if n in mr_hi) / len(top10)
    mass_mr_hi = float(sum(pi[model.index_[n]] for n in mr_hi))
    print(f"\nFraction of top-10 ranked nodes in Mr. Hi's true faction: {purity:.1f}")
    print(f"Total PPR mass on Mr. Hi's faction (17 nodes): {mass_mr_hi:.6f}")
    print(f"Score of the source node 0 itself: {pi[model.index_[0]]:.6f}")
    degree_baseline = (sum(graph.degree(n) for n in mr_hi)
                       / sum(graph.degree(n) for n in graph.nodes))
    print(f"Degree-proportional baseline for Mr. Hi's faction (alpha->1 limit): "
          f"{degree_baseline:.4f}")

    return {"model": model, "purity": purity, "mass": mass_mr_hi,
            "nx_diff": nx_diff, "graph": graph, "mr_hi": mr_hi}


def directed_citation_demo() -> dict:
    """PPR on a directed graph with a REACHABLE dangling node + leak demo."""
    graph = make_synthetic_citation_graph(seed=42)
    config = PPRConfig(alpha=0.85, teleport=11)
    model = PersonalizedPageRank(config).fit(graph)
    pi = model.scores()

    print(f"Citation graph: {graph.number_of_nodes()} papers, "
          f"{graph.number_of_edges()} citation edges (seeded synthetic, DAG).")
    print(f"Dangling nodes (papers citing nothing): {model.dangling_nodes_}")
    print(f"PPR from paper 11 (newest): {model.n_iter_} iterations, sum(pi) = {pi.sum():.12f}")
    print("Top-5 'influential ancestors' of paper 11 (paper, year, score):")
    for node, score in model.top(5):
        print(f"   paper {node:>2}  (year {graph.nodes[node]['year']})  score {score:.4f}")

    # Leak demonstration: same walk WITHOUT the dangling correction.
    leaky = _ppr_without_dangling_fix(graph, teleport=11, alpha=0.85)
    print(f"\nWITHOUT the dangling correction the mass sums to {leaky.sum():.4f} "
          f"-> {1.0 - leaky.sum():.4%} of the walk LEAKS out of the graph "
          f"at the dead-end paper 0.")
    nx_scores = nx.pagerank(
        graph, alpha=0.85, personalization={11: 1.0}, max_iter=100000, tol=1e-13,
        weight=None, dangling={n: 1.0 / graph.number_of_nodes() for n in graph},
    )
    nx_diff = float(max(abs(nx_scores[n] - pi[model.index_[n]]) for n in graph.nodes))
    print(f"networkx agreement on the DIRECTED graph (uniform dangling): {nx_diff:.2e}")

    return {"model": model, "leaky": leaky, "nx_diff": nx_diff, "graph": graph}


def _ppr_without_dangling_fix(graph: nx.DiGraph, teleport: int, alpha: float) -> np.ndarray:
    """Deliberately leaky PPR (teaching contrast only; do not use for real)."""
    nodes = list(graph.nodes())
    index = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    rows = [index[u] for u, v in graph.edges()]
    cols = [index[v] for u, v in graph.edges()]
    data = [1.0] * graph.number_of_edges()
    coo = sparse.coo_matrix((data, (rows, cols)), shape=(n, n))
    out_degree = np.asarray(coo.tocsr().sum(axis=1)).ravel()
    keep = out_degree[coo.row] > 0  # dangling rows are simply dropped: mass leaks
    p = sparse.csr_matrix(
        (np.asarray(data)[keep] / out_degree[coo.row][keep],
         (coo.row[keep], coo.col[keep])), shape=(n, n))
    rho = np.zeros(n)
    rho[index[teleport]] = 1.0
    pi = rho.copy()
    for _ in range(2000):
        pi = alpha * (p.T @ pi) + (1.0 - alpha) * rho
    return pi


# ---------------------------------------------------------------------------
# ELI5 walkthrough on a tiny toy graph (<= 8 nodes)
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    """Narrate PPR on a 6-node toy town with one dead end, one print per step."""
    print("Our toy town has 6 houses. One-way streets:")
    print("   0 -> 1, 0 -> 2, 1 -> 2, 2 -> 3, 3 -> 0, 2 -> 4, 4 -> 5")
    print("House 5 is a DEAD END (no street leaves it). We start at house 0.")
    print("The robot keeps walking with chance alpha = 0.6, and with chance")
    print("0.4 it teleports back home to house 0.\n")

    toy = nx.DiGraph()
    toy.add_edges_from([(0, 1), (0, 2), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5)])
    config = PPRConfig(alpha=0.6, max_iter=200, tol=1e-12, teleport=0)
    model = PersonalizedPageRank(config).fit(toy)
    pi = model.scores()

    print("Step 0: we drop all the coins at house 0 (the teleport vector rho).")
    print(f"   pi = {np.round(model.rho_, 3)}\n")

    # Replay the first rounds by hand so we can print the coin counts.
    p_toy = model._transition_matrix(toy, model.nodes_, model.index_)[0]
    manual = model.rho_.copy()
    for t in range(1, 5):
        manual = 0.6 * (p_toy.T @ manual) + 0.4 * model.rho_
        print(f"Step {t}: every house that holds coins passes 60% of them along")
        print("         its streets (split equally if several streets), and")
        print("         40% of every house's coins go back home to house 0.")
        print(f"   pi = {np.round(manual, 3)}\n")
    print("We keep repeating this. How much the coins moved each round")
    for t, l1 in enumerate(model.l1_history_[:8], start=1):
        print(f"   round {t}: moved {l1:.6f}")
    print(f"   ... after {model.n_iter_} rounds the movement fell below our")
    print(f"   tolerance {config.tol:.0e} and we stopped.\n")
    print("What about the dead-end house 5? It has no outgoing street, so a")
    print("naive robot would BURY coins there forever. Our rule: coins that")
    print("reach house 5 are shared EQUALLY among all 6 houses, so nothing")
    print(f"is lost. Indeed sum(pi) = {pi.sum():.10f} — all coins accounted for.")
    print(f"And the exact linear solve agrees with the walked answer to "
          f"{np.abs(pi - model.pi_exact_).max():.1e}.\n")
    print("Final ranking of the toy town (how often the robot visits):")
    for node, score in model.top(6):
        print(f"   house {node}: {score:.4f}")
    print("House 0 is visited most (the robot restarts there), and the houses")
    print("on many routes from 0 (2 and 3) beat the dead-end house 5.")


# ---------------------------------------------------------------------------
# Edge cases & failure scenarios
# ---------------------------------------------------------------------------
def demonstrate_edge_cases() -> int:
    """Nine demonstrations; each prints PASS (correct exception) or FAIL."""
    results: List[Tuple[str, bool]] = []

    def check(name: str, fn, expected: tuple) -> None:
        try:
            fn()
            results.append((name, False))  # no exception = FAIL
            print(f"FAIL  {name}: expected {expected[0].__name__}, nothing raised")
        except expected as exc:
            results.append((name, True))
            print(f"PASS  {name}: raised {type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
        except Exception as exc:  # wrong exception type
            results.append((name, False))
            print(f"FAIL  {name}: expected {expected[0].__name__}, got {type(exc).__name__}: {exc}")

    karate = nx.karate_club_graph()
    citation = make_synthetic_citation_graph()

    print("Case 1: dangling node in a DIRECTED graph must not leak mass (correctness)")
    model = PersonalizedPageRank(PPRConfig(alpha=0.85, teleport=11)).fit(citation)
    ok = abs(model.scores().sum() - 1.0) < 1e-9 and model.dangling_nodes_ == [0]
    print(f"      {'PASS' if ok else 'FAIL'}  sum(pi)={model.scores().sum():.12f}, "
          f"dangling nodes detected: {model.dangling_nodes_}")
    results.append(("dangling node conserves mass", ok))

    print("Case 2: teleport to a nonexistent node -> ValueError")
    check("teleport to nonexistent node",
          lambda: PersonalizedPageRank(PPRConfig(teleport=999)).fit(karate),
          (ValueError,))

    print("Case 3: alpha = 0 -> ValueError (walk never moves)")
    check("alpha = 0", lambda: PPRConfig(alpha=0.0), (ValueError,))

    print("Case 4: alpha = 1 -> ValueError (no teleport, no contraction)")
    check("alpha = 1", lambda: PPRConfig(alpha=1.0), (ValueError,))

    print("Case 5: empty graph -> ValueError")
    check("empty graph",
          lambda: PersonalizedPageRank(PPRConfig(teleport=0)).fit(nx.Graph()),
          (ValueError,))

    print("Case 6: negative teleport weights -> ValueError")
    check("negative teleport weight",
          lambda: PersonalizedPageRank(PPRConfig(teleport={0: 1.0, 5: -0.5})).fit(karate),
          (ValueError,))

    print("Case 7: non-graph input types -> TypeError")
    check("list instead of graph",
          lambda: PersonalizedPageRank().fit([(0, 1), (1, 2)]),
          (TypeError,))
    check("numpy array instead of graph",
          lambda: PersonalizedPageRank().fit(np.eye(3)),
          (TypeError,))

    print("Case 8: teleport mass ALL on a dangling node (paper 0) is legal")
    model = PersonalizedPageRank(PPRConfig(alpha=0.85, teleport={0: 1.0})).fit(citation)
    ok = abs(model.scores().sum() - 1.0) < 1e-9
    print(f"      {'PASS' if ok else 'FAIL'}  sum(pi)={model.scores().sum():.12f} "
          f"(the dangling rule keeps recycling mass; top node: {model.top(1)[0]})")
    results.append(("all teleport mass on dangling node", ok))

    print("Case 9: budget too small (max_iter=3, tol=1e-15) -> RuntimeError")
    check("max_iter exceeded",
          lambda: PersonalizedPageRank(PPRConfig(alpha=0.99, max_iter=3, tol=1e-15, teleport=0)).fit(karate),
          (RuntimeError,))

    n_pass = sum(1 for _, ok in results if ok)
    print(f"\nEdge cases: {n_pass}/{len(results)} passed.")
    return n_pass * 100 + len(results)  # encode pass/total for the SELF-CHECK


# ---------------------------------------------------------------------------
# Figures (dpi=150, module-number prefixes, saved to the CURRENT directory)
# ---------------------------------------------------------------------------
def make_figures(happy: dict, citation_demo: dict, alpha_sweep: "pd.DataFrame") -> None:
    graph, model = happy["graph"], happy["model"]
    pos = nx.spring_layout(graph, seed=42)  # fixed seed -> reproducible layout
    clubs = [graph.nodes[n]["club"] for n in graph.nodes]
    club_colors = ["#1f77b4" if c == "Mr. Hi" else "#d62728" for c in clubs]

    # --- Figure 1: input graph + PPR outcome -------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    nx.draw_networkx_edges(graph, pos, alpha=0.3, ax=axes[0])
    nx.draw_networkx_nodes(graph, pos, node_color=club_colors, node_size=320, ax=axes[0])
    nx.draw_networkx_labels(graph, pos, font_size=8, ax=axes[0])
    axes[0].set_title("Input: karate club, true factions\n(blue = Mr. Hi, red = Officer)")
    axes[0].set_axis_off()

    im = axes[1].scatter(
        [pos[n][0] for n in graph.nodes], [pos[n][1] for n in graph.nodes],
        c=model.scores(), cmap="viridis", s=200 + 3000 * model.scores(),
        vmin=0, zorder=3)
    nx.draw_networkx_edges(graph, pos, alpha=0.3, ax=axes[1])
    # highlight the source node 0
    axes[1].scatter([pos[0][0]], [pos[0][1]], marker="*", s=650,
                    facecolor="gold", edgecolor="black", linewidths=1.2, zorder=4)
    axes[1].annotate("source\nnode 0", (pos[0][0], pos[0][1]),
                     textcoords="offset points", xytext=(14, 10), fontsize=9)
    nx.draw_networkx_labels(graph, pos, font_size=8, ax=axes[1])
    axes[1].set_title("Outcome: PPR scores from node 0\n(node size & color = score)")
    axes[1].set_axis_off()
    fig.colorbar(im, ax=axes[1], label="PPR score")
    fig.suptitle("Personalized PageRank diffuses importance from a source node", fontsize=13)
    fig.tight_layout()
    fig.savefig("fig_04_ppr_graph_and_scores.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: convergence curves --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].semilogy(range(1, model.n_iter_ + 1), model.l1_history_, "-o", ms=3)
    axes[0].axhline(model.config.tol, color="red", ls="--",
                    label=f"tol = {model.config.tol:.0e}")
    axes[0].set_xlabel("power iteration t")
    axes[0].set_ylabel("L1 change  ||pi_t - pi_(t-1)||_1")
    axes[0].set_title("Convergence of the power iteration\n(alpha=0.85, karate, from node 0)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    err = [np.abs(model.pi_ - model.pi_exact_).max()]  # final error
    # re-run to log distance-to-exact per iteration
    pi = model.rho_.copy()
    errs = []
    for _ in range(model.n_iter_):
        pi = 0.85 * (model._transition_matrix(graph, model.nodes_, model.index_)[0].T @ pi) \
            + 0.15 * model.rho_
        errs.append(np.abs(pi - model.pi_exact_).max())
    axes[1].semilogy(range(1, len(errs) + 1), errs, "-s", ms=3, color="#2ca02c")
    axes[1].set_xlabel("power iteration t")
    axes[1].set_ylabel(r"$\|\pi_t - \pi_{exact}\|_\infty$")
    axes[1].set_title(f"Distance to the exact spsolve answer\n(final error {err[0]:.1e})")
    axes[1].grid(alpha=0.3)
    fig.suptitle("PPR power iteration converges geometrically (rate ~ alpha)", fontsize=13)
    fig.tight_layout()
    fig.savefig("fig_04_ppr_convergence.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: ranking + alpha sweep -----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    top15 = model.top(15)
    names = [str(n) for n, _ in top15]
    vals = [s for _, s in top15]
    colors = ["#1f77b4" if graph.nodes[n]["club"] == "Mr. Hi" else "#d62728" for n, _ in top15]
    axes[0].bar(names, vals, color=colors)
    axes[0].set_xlabel("karate node id (top-15 by PPR from node 0)")
    axes[0].set_ylabel("PPR score")
    axes[0].set_title(f"Top-15 ranking colored by TRUE faction\n"
                      f"(fraction of top-10 in Mr. Hi faction = {happy['purity']:.1f})")
    axes[0].tick_params(axis="x", labelsize=8)

    axes[1].plot(alpha_sweep["alpha"], alpha_sweep["community_mass"], "-o",
                 label="mass on Mr. Hi's faction (17 nodes)")
    axes[1].plot(alpha_sweep["alpha"], alpha_sweep["source_mass"], "--s",
                 label="mass on source node 0 alone")
    axes[1].axhline(alpha_sweep["degree_baseline"].iloc[0], color="gray", ls=":",
                    label="degree-proportional limit (alpha -> 1)")
    axes[1].set_xlabel("damping factor alpha")
    axes[1].set_ylabel("fraction of PPR mass")
    axes[1].set_title("Localization vs diffusion as alpha sweeps 0.1..0.99")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig_04_ppr_ranking_and_alpha.png", dpi=150)
    plt.close(fig)

    # --- Figure 4: directed citation graph ---------------------------------
    c_graph, c_model = citation_demo["graph"], citation_demo["model"]
    c_pos = nx.spring_layout(c_graph, seed=7)
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    nx.draw_networkx_edges(c_graph, c_pos, arrows=True, arrowstyle="-|>",
                           arrowsize=12, alpha=0.4, ax=ax)
    pi_c = c_model.scores()
    node_sizes = 120 + 2600 * pi_c
    im = ax.scatter([c_pos[n][0] for n in c_graph.nodes],
                    [c_pos[n][1] for n in c_graph.nodes],
                    c=pi_c, cmap="plasma", s=node_sizes, vmin=0, zorder=3)
    ax.scatter([c_pos[11][0]], [c_pos[11][1]], marker="*", s=700,
               facecolor="lime", edgecolor="black", zorder=4)
    ax.annotate("source: paper 11 (newest)", (c_pos[11][0], c_pos[11][1]),
                textcoords="offset points", xytext=(10, -14), fontsize=9)
    ax.annotate("paper 0: DANGLING node\n(cited 4x, cites nothing)", (c_pos[0][0], c_pos[0][1]),
                textcoords="offset points", xytext=(-118, -6), fontsize=8,
                arrowprops=dict(arrowstyle="->", color="black"))
    nx.draw_networkx_labels(c_graph, c_pos, font_size=8, ax=ax)
    ax.set_title("Directed citation graph: PPR from paper 11\n(node size & color = score; "
                 "uniform-teleport dangling fix keeps the mass in play)")
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, label="PPR score")
    fig.tight_layout()
    fig.savefig("fig_04_ppr_citation.png", dpi=150)
    plt.close(fig)

    print("Saved figures: fig_04_ppr_graph_and_scores.png, fig_04_ppr_convergence.png,")
    print("               fig_04_ppr_ranking_and_alpha.png, fig_04_ppr_citation.png")
    show_figure()


def alpha_sweep_table(graph: nx.Graph, mr_hi: set) -> pd.DataFrame:
    """Measure 'fraction of PPR mass on the source's true community' vs alpha."""
    rows = []
    total_degree = sum(dict(graph.degree()).values())
    baseline = sum(graph.degree(n) for n in mr_hi) / total_degree
    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]:
        model = PersonalizedPageRank(PPRConfig(alpha=alpha, teleport=0)).fit(graph)
        pi = model.scores()
        rows.append({
            "alpha": alpha,
            "community_mass": float(sum(pi[model.index_[n]] for n in mr_hi)),
            "source_mass": float(pi[model.index_[0]]),
            "degree_baseline": baseline,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# EXERCISE SOLUTIONS (hints only appeared in docstring section 10)
# ===========================================================================
@dataclass
class Exercise1Solution:
    """Group similarity via multi-seed teleport vectors.

    Computes PPR of {0: 1} (Mr. Hi), {33: 1} (Officer) and the 50/50 union,
    verifies the LINEARITY invariant pi(union) == mean(pi_A, pi_B), and
    reports pairwise 1 - total-variation similarities.
    """

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        g = self.graph
        pi_mr_hi = PersonalizedPageRank(PPRConfig(alpha=0.85, teleport={0: 1.0})).fit(g).scores()
        pi_officer = PersonalizedPageRank(PPRConfig(alpha=0.85, teleport={33: 1.0})).fit(g).scores()
        pi_union = PersonalizedPageRank(PPRConfig(alpha=0.85, teleport={0: 0.5, 33: 0.5})).fit(g).scores()

        self.linearity_error = float(np.abs(pi_union - 0.5 * (pi_mr_hi + pi_officer)).max())
        print(f"Linearity check: max |pi(union) - (pi(MrHi)+pi(Officer))/2| = "
              f"{self.linearity_error:.2e}  (must be ~1e-12: PPR is linear in rho)")

        def similarity(a: np.ndarray, b: np.ndarray) -> float:
            return float(1.0 - 0.5 * np.abs(a - b).sum())  # 1 - total variation

        self.scores_ = {
            "Mr.Hi vs Officer": similarity(pi_mr_hi, pi_officer),
            "Mr.Hi vs Union": similarity(pi_mr_hi, pi_union),
            "Officer vs Union": similarity(pi_officer, pi_union),
        }
        frame = pd.DataFrame({"pair": list(self.scores_), "similarity": list(self.scores_.values())})
        print(frame.to_string(index=False))
        print("Reading: the two leaders' PPR vectors overlap by half (similarity")
        print("0.500), and — exactly as linearity predicts — the union sits")
        print("exactly midway: sim(A, union) = (1 + sim(A, B)) / 2 = 0.750.")
        return frame

    def plot(self) -> None:
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        pairs = list(self.scores_)
        ax.bar(pairs, [self.scores_[p] for p in pairs], color=["#1f77b4", "#2ca02c", "#d62728"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("1 - total variation distance")
        ax.set_title("Exercise 1: group similarity of PPR vectors\n(alpha=0.85, karate)")
        for i, p in enumerate(pairs):
            ax.text(i, self.scores_[p] + 0.02, f"{self.scores_[p]:.4f}", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig("fig_04_ppr_ex1_group_similarity.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_04_ppr_ex1_group_similarity.png")


@dataclass
class Exercise2Solution:
    """Predict each node's faction from its OWN PPR vector, sweeping alpha.

    For every karate node v: PPR from v, then predict v's club by comparing
    total mass on each faction (argmax over faction mass).
    """

    graph: nx.Graph = field(default_factory=nx.karate_club_graph)

    def run(self) -> pd.DataFrame:
        g = self.graph
        factions = {
            "Mr. Hi": {n for n in g.nodes if g.nodes[n]["club"] == "Mr. Hi"},
            "Officer": {n for n in g.nodes if g.nodes[n]["club"] == "Officer"},
        }
        rows = []
        # NOTE: the interesting regime needs the extremes. On karate the
        # faction-mass argmax is perfect for every alpha <= 0.95 and only
        # collapses when the walk mixes globally (alpha -> 1).
        for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9,
                      0.95, 0.985, 0.99, 0.995, 0.999]:
            correct = 0
            for v in g.nodes:
                model = PersonalizedPageRank(PPRConfig(alpha=alpha, teleport=v)).fit(g)
                pi = model.scores()
                mass = {f: float(sum(pi[model.index_[u]] for u in members))
                        for f, members in factions.items()}
                predicted = max(mass, key=mass.get)
                correct += predicted == g.nodes[v]["club"]
            rows.append({"alpha": alpha, "accuracy": correct / g.number_of_nodes()})
        self.table_ = pd.DataFrame(rows)
        print(self.table_.to_string(index=False))
        print("\nReading (measured): karate is so faction-assortative that the")
        print("argmax-over-faction-mass rule is PERFECT (1.0) for every alpha")
        print("<= 0.95 — even tiny alpha works, because a node's self-mass")
        print("trivially votes for its own faction. Degradation only appears")
        print("when the walk mixes globally: alpha = 0.99 -> 0.941,")
        print("alpha = 0.995 -> 0.559, alpha = 0.999 -> 0.500 (majority vote).")
        return self.table_

    def plot(self) -> None:
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(self.table_["alpha"], self.table_["accuracy"], "-o")
        ax.axhline(0.5, color="gray", ls=":", label="chance level")
        ax.set_xlabel("damping factor alpha")
        ax.set_ylabel("faction-prediction accuracy (34 nodes)")
        ax.set_title("Exercise 2: predicting each node's faction\nfrom its own PPR mass argmax")
        ax.set_ylim(0.3, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("fig_04_ppr_ex2_alpha_accuracy.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_04_ppr_ex2_alpha_accuracy.png")


@dataclass
class Exercise3Solution:
    """Directed influence from paper 11, with and without the dangling fix."""

    graph: nx.DiGraph = field(default_factory=lambda: make_synthetic_citation_graph(42))

    def run(self) -> pd.DataFrame:
        g = self.graph
        model = PersonalizedPageRank(PPRConfig(alpha=0.85, teleport=11)).fit(g)
        fixed = model.scores()
        leaky = _ppr_without_dangling_fix(g, teleport=11, alpha=0.85)
        frame = pd.DataFrame({
            "paper": model.nodes_,
            "year": [g.nodes[n]["year"] for n in model.nodes_],
            "ppr_with_dangling_fix": fixed,
            "ppr_leaky": leaky,
        }).sort_values("ppr_with_dangling_fix", ascending=False).reset_index(drop=True)
        print(frame.to_string(index=False))
        print(f"\nsum WITH fix    = {fixed.sum():.6f}   (mass conserved)")
        print(f"sum WITHOUT fix = {leaky.sum():.6f}   ({1 - leaky.sum():.4%} leaked at the dead end)")
        top_fixed = list(frame["paper"][:3])
        top_leaky = list(frame.sort_values("ppr_leaky", ascending=False)["paper"][:3])
        print(f"top-3 with fix: {top_fixed};  top-3 without: {top_leaky}")
        print("Without the fix, mass that reaches the foundational paper 0 vanishes,")
        print("so the ranking shifts toward papers on closed cycles of the walk.")
        self.frame_ = frame
        return frame

    def plot(self) -> None:
        frame = self.frame_
        width = 0.4
        xs = np.arange(len(frame))
        fig, ax = plt.subplots(figsize=(9.4, 4.4))
        ax.bar(xs - width / 2, frame["ppr_with_dangling_fix"], width,
               label="with uniform-dangling fix (sum=1)")
        ax.bar(xs + width / 2, frame["ppr_leaky"], width,
               label=f"without fix (sum={frame['ppr_leaky'].sum():.3f}: mass leaks)")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"P{int(p)}" for p in frame["paper"]], fontsize=8)
        ax.set_xlabel("paper (sorted by corrected PPR)")
        ax.set_ylabel("PPR score from paper 11")
        ax.set_title("Exercise 3: the dangling correction changes both the total mass and the ranking")
        ax.legend()
        fig.tight_layout()
        fig.savefig("fig_04_ppr_ex3_citation_influence.png", dpi=150)
        plt.close(fig)
        print("Saved figure: fig_04_ppr_ex3_citation_influence.png")


# ---------------------------------------------------------------------------
# main(): drives everything, ends with assert-based SELF-CHECK
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    set_global_seed(42)
    print("=" * 78)
    print("Module 04 — Personalized PageRank (PPR)   [Graph ML Learning Series]")
    print("=" * 78)

    section("GLOSSARY")
    glossary = build_glossary()
    glossary.print_glossary()

    section("GUARDED PYG NOTE")
    guarded_pyg_note()

    section("HAPPY PATH: PPR from Mr. Hi (node 0) on the karate club")
    happy = happy_path_karate()

    section("SECOND DATASET: directed citation graph with a dangling node")
    citation_demo = directed_citation_demo()

    section("ALPHA SWEEP: localization vs diffusion (mass on the true faction)")
    sweep = alpha_sweep_table(happy["graph"], happy["mr_hi"])
    print(sweep.to_string(index=False))
    print("Reading: at low alpha the mass sits on the source node itself;")
    print("at high alpha the walk mixes globally toward the degree baseline.")

    section("ELI5 WALKTHROUGH (toy 6-node town, one dead end)")
    eli5_walkthrough()

    section("EDGE CASES & FAILURE SCENARIOS")
    edge_code = demonstrate_edge_cases()  # encodes pass/total counts

    section("FIGURES")
    make_figures(happy, citation_demo, sweep)

    section("EXERCISE SOLUTIONS")
    print("--- Exercise 1: group similarity via multi-seed teleport ---")
    ex1 = Exercise1Solution()
    ex1.run()
    ex1.plot()
    print("\n--- Exercise 2: faction prediction from own PPR, alpha sweep ---")
    ex2 = Exercise2Solution()
    ex2.run()
    ex2.plot()
    print("\n--- Exercise 3: directed influence + the dangling correction ---")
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

    model, graph = happy["model"], happy["graph"]
    pi = model.scores()
    check("PPR mass sums to 1 (|sum-1| < 1e-9)", abs(pi.sum() - 1.0) < 1e-9)
    check("all PPR scores are non-negative", bool((pi >= 0).all()))
    check("iterative answer matches exact spsolve within 1e-6",
          float(np.abs(pi - model.pi_exact_).max()) < 1e-6)
    check("iterative answer matches networkx.pagerank within 1e-6 "
          "(personalization={0:1}, weight=None, uniform dangling)",
          happy["nx_diff"] < 1e-6)
    check("top-10 purity from node 0 is at least 0.8 (measured: 0.8)",
          happy["purity"] >= 0.8)
    check("dangling-node citation graph conserves mass (sum=1 within 1e-9)",
          abs(citation_demo["model"].scores().sum() - 1.0) < 1e-9)
    check("citation graph matches networkx within 1e-6",
          citation_demo["nx_diff"] < 1e-6)
    check("leaky (uncorrected) variant demonstrably loses mass",
          citation_demo["leaky"].sum() < 0.999)
    check("localization: community mass at alpha=0.1 exceeds alpha=0.99",
          sweep["community_mass"].iloc[0] > sweep["community_mass"].iloc[-1])
    check(f"exercise 1 linearity: union PPR = average of single-source PPRs "
          f"({ex1.linearity_error:.1e} < 1e-9)", ex1.linearity_error < 1e-9)
    n_edge_pass, n_edge_total = edge_code // 100, edge_code % 100
    check(f"all edge cases raised the expected exceptions ({n_edge_pass}/{n_edge_total})",
          n_edge_pass == n_edge_total)

    print(f"\nSELF-CHECK PASSED ({n_pass}/{n_total})")
    print(f"Total runtime: {time.perf_counter() - t0:.2f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
