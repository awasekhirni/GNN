# ============================================================================
# File:        03_label_propagation.py
# Module:      03 of the Graph-ML Learning Module Series
# Series:      "Classical Graph Foundations from Scratch" (tier 1)
# Purpose:     Teach label propagation (Zhu & Ghahramani 2002 / Raghavan
#              2007): clamping known labels and diffusing soft label
#              distributions across edges with the normalized adjacency -
#              semi-supervised node classification with almost no labels,
#              plus the unsupervised community-detection flavor.
# Card:        {"id": 3, "tier": "1 - Scratch / Classical Graph Foundations",
#               "name": "Label Propagation (LPA)", "year": 2002,
#               "category": "Semi-Supervised Diffusion",
#               "core_mechanism": "Clamps known node labels and iteratively
#               propagates label distributions across edges via normalized
#               adjacency matrix multiplication.",
#               "pyg_class": "LabelPropagation"}
# Tested with: Python 3.12.16 on Linux, numpy 2.1.3, pandas 2.2.3,
#              scipy 1.14.1, scikit-learn 1.5.2, matplotlib 3.9.2,
#              networkx 3.6.1, pydantic 2.12.5 (2026-12-31 run).
# ============================================================================
"""Module 03 - Label Propagation (semi-supervised diffusion of labels).

Technical-card metadata
-----------------------
- Tier:      1 - Scratch / Classical Graph Foundations
- Year:      2002 (Zhu & Ghahramani, "Learning from Labeled and Unlabeled
             Data with Label Propagation", CMU-CALD-02-107); the hard-label
             community-detection flavor is Raghavan, Albert & Kumara 2007.
- Category:  Semi-Supervised Diffusion
- Core mechanism: keep a soft label matrix Y (n x num_classes). Each
  iteration replaces every UNLABELED node's row with the (weighted) average
  of its neighbors' rows - one matrix multiply Y <- D^{-1} A Y (a "sym"
  variant D^{-1/2} A D^{-1/2} is supported too) - then CLAMPS the seeded
  rows back to their exact one-hot labels. Clamping is the card's key
  mechanism: without anchored labels the diffusion smears every row toward
  the same distribution and the labels die. With clamping, the iteration
  converges to the unique harmonic solution of an absorbing random walk:
  Y[i, c] = probability that a random walk from node i first hits a seed
  of class c. Predictions are row-wise argmaxes.
- PyG class: torch_geometric.nn.LabelPropagation (torch/torch_geometric
  are NOT needed to run this module; a guarded optional comparison runs
  only if importable).

Installation:  pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic
Usage:         python3 03_label_propagation.py

Design Principles
-----------------
- From scratch first: the LabelPropagator dataclass is plain numpy linear
  algebra (one sparse-free matrix multiply per iteration) - no learning
  library involved.
- DRY: one adjacency adapter, one stratified seed-sweep helper, and one
  weighted-graph generator serve every demo, edge case, figure, exercise.
- dataclasses for the stateful algorithm; pydantic models (with validators)
  for configuration and the glossary of jargon terms.
- Deterministic: the semi-supervised core is pure linear algebra; the
  stochastic parts (seed draws, the asynchronous community-LPA update
  order) use fixed seeds. Section 9 numbers were measured here.
- Self-checks: main() ends with assert-based invariants ("SELF-CHECK
  PASSED"): rows sum to 1, clamped rows never change, convergence within
  max_iter, abstain behavior, and more.
- Figures are saved with dpi=150 to the current directory, numbered
  fig_03_*.

============================================================================
1. CONCEPT SUMMARY (ELI5)
============================================================================
Imagine a classroom where only two kids publicly announce their favorite
team - one wears a red shirt, one wears a blue shirt. Everyone else is
undecided. Each recess, every undecided kid looks at their friends and
says: "I'll believe whatever mix my friends believe - if 3 friends lean
red and 1 leans blue, I lean 75% red." The two announced kids NEVER change
their minds (they are clamped - that is the trick that keeps the opinions
alive). After enough recesses, every kid's belief stops moving, and each
kid joins the team they lean toward. Because beliefs travel along
friendships, kids whose friends are mostly blue end up blue: the graph
does the labeling for you, and you only needed two labels to start.

============================================================================
2. USE CASES
============================================================================

2.1 Node classification when labels are expensive.
Most real graphs are enormous but barely labeled: a social platform has
billions of accounts and a handful of verified attributes; a
patent-citation network has millions of patents with sparse, inconsistently
assigned technology codes; an internal knowledge graph has entities whose
types were hand-entered by tired interns. Label propagation exploits the
structural prior that connected nodes tend to share attributes
(homophily): label a few trustworthy nodes per class, diffuse, and read
off predictions for everyone. This module's happy path is the canonical
miniature - the karate club with exactly TWO seeded nodes (the two faction
leaders) reaches 97% node-classification accuracy (33/34, measured) - and
the sweep table shows how accuracy scales as you spend more labels. In
production the same math classifies video categories on the
co-watch graph, job titles on the professional graph, and product
taxonomies on the co-purchase graph. Compared with a graph neural network
the method needs no features, no GPUs, no training loop, and no
hyperparameter search beyond the tolerance, which makes it the first tool
to reach for - and often the last one you need. When it is not enough, its
soft scores show exactly where the method is uncertain, pointing the more
expensive model at precisely the right nodes.

2.2 Fraud and abuse: propagating risk from confirmed bad actors.
Trust-and-safety teams confirm, through slow investigation, that a few
hundred accounts are fraudulent - phone farms, click bots, collusive
reviewers. Millions of lookalike accounts remain unjudged. Label
propagation is the natural triage engine: seed the confirmed-bad accounts
(and an equal number of known-good ones), diffuse soft risk scores along
transaction, device-sharing, and referral edges, and rank the unlabeled
accounts by absorbed badness. A weekly re-run over accumulated verdicts
is a complete, auditable risk pipeline whose every step a regulator can
understand without a machine-learning background. The soft scores carry calibrated-looking
confidence: an account deep inside a fraud cluster scores close to 1.0
bad, while a peripheral account hovers near 0.5 and gets routed to manual
review instead of auto-ban. The clamping mechanism is what keeps the
investigation's verdicts from being washed out by the sheer mass of
unlabeled nodes - without it, every account would drift toward the same
score (the module's Exercise 2 demonstrates exactly this failure).
Because each iteration is one sparse matrix multiply, the whole ranking
runs in seconds on graphs with millions of edges, so it can sit inside a
near-real-time abuse pipeline and re-run nightly as new verdicts arrive.

2.3 Extending knowledge graphs with inferred types.
Industrial knowledge graphs grow faster than curators can type their
entities: new products, songs, chemicals, and companies flow in from
feeds with names but no class labels. Label propagation propagates
EXISTING, curated types along typed relations: "produced_by" edges
connect products to manufacturers, "stars_in" edges connect movies to
actors. Seeding with the entities whose types are curated and diffusing
along the relation graph yields type suggestions for the new entities -
this album is probably a jazz record because its label, its featured
artists, and its studio are all already typed as jazz. The soft-score
matrix doubles as a conflict detector: when two different types both
absorb substantial mass at a node, the entity is genuinely ambiguous or
the graph has a mis-typed edge worth reviewing. Because the method is
pure structure, it transfers to every new ontology version without
retraining. Large-scale systems use this as the cheap first pass, and
hand the low-confidence tail to either human curators or an expensive
learned model - the seed-fraction sweep in this module is exactly the
tool for sizing how much curation budget is enough. And because
propagation is order-free and seeded, two teams running the same graph
and the same seeds get identical type suggestions.

2.4 Protein function prediction from interaction networks.
Biologists can sequence a genome in days but experimentally determining
what each protein does takes months per protein. Protein-protein
interaction networks - edges mean "these two proteins physically
interact" - carry strong signal: proteins interacting with
DNA-repair proteins are usually themselves involved in DNA repair. Label
propagation is a standard baseline (and frequent winner) for
function prediction: seed the experimentally annotated proteins with
their Gene Ontology functional classes, diffuse across the interaction
network, and propose functions for the unannotated ones. The
karate-club demo in this module is a faithful miniature of that pipeline,
including the signature failure mode: node 8, a bridge node with friends
on both sides, gets assigned to the wrong faction - exactly like a
moonlighting protein that interacts with two pathways and gets only one
function assigned. The soft scores matter here: a protein at 55% "transport"
/ 45% "signaling" is a hypothesized dual-function protein, a discovery
hint, not a classification error. The method needs no negative data and
no feature engineering, which matters because "features" for proteins are
themselves expensive experiments. The same protocol transfers unchanged
when the interaction network is replaced by co-expression or
co-essentiality data from newer screens.

2.5 Community detection without any labels (the Raghavan flavor).
Flip the problem: no labels exist, but you want the communities
themselves. The classic label-propagation community detection (Raghavan,
Albert & Kumara 2007) gives every node its OWN unique label, then
repeatedly lets each node adopt the most frequent label among its
neighbors. Labels sweep across the graph like fads until each community
converges to one shared label; the number of surviving labels is the
number of communities. Its beauty is cost: one pass is O(edges), the
whole run is near-linear, so it scales to the hundred-million-edge graphs
where modularity optimization is hopeless. This module implements the
asynchronous, seeded-rng variant (deterministic) and runs it on the karate
club, where it finds 3 communities of sizes 17/12/5 (measured with update
order seed 42) - a finer split than the two true factions, and a good
reminder that LPA communities are structural, not semantic. The demo also
shows the known caveat: results depend on update order (a different seed
finds 2 communities), which is why practitioners run several orders and
aggregate. The same algorithm powers near-real-time community tracking in
dynamic graphs because each new edge only perturbs labels locally. LPA
communities also make a cheap warm start for Louvain-style refinement
pipelines that need an initial partition.

2.6 Active learning: choosing which node to label next.
Labeling budgets are real: an expert hour costs more than a GPU-hour, so
"which node should the expert label next?" is often the highest-leverage
question in a graph ML project. The soft-score matrix from label
propagation is a ready-made uncertainty map: nodes whose top two class
scores are nearly tied (the bridge nodes, like karate node 8) are exactly
the nodes where one more label buys the most information. The workflow
loops: propagate, rank unseeded nodes by score entropy or top-2 margin,
ask the expert for the top one, clamp the new label, re-propagate. On the
karate club this converges to perfect classification with a handful of
well-chosen labels instead of a random handful - the seed-fraction sweep
in this module shows the random baseline you would be beating (2 random
seeds: 0.72 +/- 0.19 mean accuracy; 16 seeds: 0.98). Because propagation
is a couple of matrix multiplies, the whole active-learning loop runs
interactively in front of the annotator. The same margin logic drives
queue prioritization in moderation tools: label propagation scores every
item, and humans only ever see the genuinely ambiguous ones. The module's
own numbers give the calibration curve for that queue: at 16 stratified
seeds accuracy sits at 0.97 +/- 0.02, so extra labels there buy nothing -
spend them on the ambiguous middle instead.

2.7 Epidemiology and contact tracing on exposure graphs.
During an outbreak, health authorities reconstruct contact graphs:
nodes are people, edges are proximity events, and a few nodes have
confirmed test status. When tests are scarce, label propagation offers a
principled risk estimate for every untested person: seed the confirmed
positive (and confirmed negative) cases, diffuse status distributions
along exposure edges weighted by contact duration, and read each person's
infection probability off their row of the soft-score matrix. The
harmonic-solution interpretation makes the estimate defensible: the score
is the probability that a random walk through contacts first reaches a
confirmed case, which is exactly the quantity exposure-notification apps
approximate with crude hop counts. Weighted edges matter here - the
module's Exercise 3 shows how to weight edges so a 30-minute shared
commute counts more than a passing nod - and the disconnected-component
edge case is literally quarantined clusters: no label mass can reach a
component with no confirmed cases, and the module's abstain marker (-1)
flags precisely those nodes instead of inventing a prediction. The same
machinery prices default cascades in financial exposure networks. Because
scores update incrementally as new cases are confirmed, one loop serves
both live contact tracing and the retrospective outbreak audit.

2.8 Cold-start recommendation and tag suggestion.
New items arrive at a content platform with no interaction history: a
fresh video, a new marketplace listing, a just-uploaded track.
Collaborative filtering has nothing to say about them, but the GRAPH does:
the item connects to the uploader's other items, to referenced entities,
to the channel graph. Tag suggestion by label propagation seeds the
graph with the items whose tags are known (which is most of the old
catalog) and diffuses tag distributions onto the new items; the top of
each row's score vector becomes the suggested tags. This is the
"semi-supervised" pattern on a bipartite or heterogeneous graph: the
labels live on one side (items), the propagation travels through shared
neighbors (uploaders, categories), and predictions land where the
user-facing value is. The method's row-sum-to-1 property keeps
suggestions comparable across items - every new item gets a full
distribution over the tag vocabulary, so downstream ranking only needs a
threshold. Because each iteration is a sparse multiply, re-tagging the
nightly batch of new items costs seconds. The module's sweep table
translates directly to the product question: how many well-tagged
exemplar items per tag class keep suggestion quality above target? And
since suggestions inherit the seed vocabulary, the method never invents
a tag nobody curates.

============================================================================
3. QUESTIONS THIS MODULE ANSWERS
============================================================================
Conceptual
- Q1. Why must seeded rows be CLAMPED every iteration, and what dies
  without clamping?
- Q2. What exactly is a "soft label distribution", and why keep scores
  instead of hard labels while iterating?
- Q3. Why does the iteration always settle to the same answer regardless
  of how the unlabeled rows start?
- Q4. Why can label mass never reach a disconnected component, and what
  does the module do there instead of guessing?
Practical / Hands-On
- Q5. How do I classify the karate club with exactly two seed nodes in a
  handful of lines?
- Q6. How do I read the soft scores as confidences and find the most
  ambiguous nodes?
- Q7. How do I propagate along WEIGHTED edges, and when does that help?
- Q8. How do I run the fully unsupervised community-detection flavor, and
  why do results depend on the update order?
Mathematical
- Q9. Why do rows of Y sum to exactly 1 (row-stochastic multiplication)
  for the "rw" variant, and why does "sym" need a final renormalization?
- Q10. What is the absorbing-random-walk / harmonic-solution
  interpretation of the fixed point?
- Q11. Why does the unclamped iteration converge to (nearly) the same
  distribution in every row - the dominant-eigenvector collapse?
- Q12. Why is the per-iteration cost one sparse matrix multiply, and how
  does that scale?
Debugging & Failure Modes
- Q13. What happens with ZERO seed nodes, and which exception fires?
- Q14. What happens when all seeds are in ONE class (and why is that
  correct behavior, not a bug)?
- Q15. What happens on a graph with NO edges at all?
- Q16. Which inputs raise TypeError vs ValueError (non-square,
  non-symmetric, NaN, wrong label-matrix shape, negative initial rows)?
Evaluation
- Q17. How does accuracy scale with the number of seeds (the sweep
  table), and why is the 2-seed row so noisy?
- Q18. What tolerance and iteration count should a healthy run show, and
  how do I verify convergence?
- Q19. How do I prove to myself that clamping is what saved the run
  (Exercise 2's experiment)?

============================================================================
4. ASSUMPTIONS
============================================================================
Environment and versions (as measured on this machine, 2026-12-31):
Python 3.12.16; numpy 2.1.3; pandas 2.2.3; scipy 1.14.1; scikit-learn 1.5.2;
matplotlib 3.9.2; networkx 3.6.1; pydantic 2.12.5. torch/torch_geometric
are NOT installed and are never hard dependencies (guarded comparison
only).

Data format: a graph is a square, symmetric, finite, NON-NEGATIVE n x n
numpy adjacency (real weights allowed - they carry propagation mass).
seed_labels is an integer vector of length n with -1 = unlabeled and
0..num_classes-1 for the seeded classes.

Interpretation choices for ambiguous parts of the card (stated, not
silently guessed):
- Clamping: seeded rows are reset to their EXACT one-hot labels after
  every multiplication. This is the card's key mechanism; config.clamp
  can be disabled ONLY to demonstrate the failure (Exercise 2).
- Unlabeled rows start at ZERO (not uniform 1/num_classes). The fixed
  point is the unique harmonic solution either way (the unseeded-rows
  iteration is a contraction), so the choice only affects speed - zeros
  converge fastest. The edge-case demo shows an experiment confirming the
  prediction is identical under a different start.
- initial_scores (optional (n, num_classes) matrix) initializes only the
  UNSEEDED rows; seeded rows are always defined by seed_labels. Rows not
  summing to 1 are l1-NORMALIZED (a documented forgiving choice); rows
  with negative entries raise ValueError (they are not distributions).
- Predictions are np.argmax of the scores (ties -> lowest class id, numpy
  semantics). Nodes whose score rows sum to < abstain_tol (1e-12) - i.e.
  in components with no reachable seed - ABSTAIN with prediction -1
  rather than emitting a meaningless class.
- The "sym" variant iterates Y <- D^{-1/2} A D^{-1/2} Y; its raw rows do
  not sum to 1, so normalized_scores_ renormalizes rows for the
  sum-to-1 invariant (argmax predictions are unaffected).
- Community flavor: the unsupervised demo is the Raghavan et al. (2007)
  ASYNCHRONOUS hard-label algorithm with a SEEDED rng (update order =
  rng.permutation, random tie-breaks) - NOT the soft Zhu-Ghahramani
  iteration (which, with every node seeded one-hot and no clamping,
  would collapse to one community). Deterministic given the seed; we
  document order-dependence by also showing seed 7.
- Sweep: seeds are sampled STRATIFIED (half per class) so both classes
  are always present; rng = numpy.random.default_rng(97*rep + count)
  per draw. All measured sweep numbers are exact for this scheme.
- Karate adjacency is BINARIZED (networkx ships weights 1..7; the classic
  label-propagation result is on the unweighted graph).
- Everything is deterministic in this environment; sweep means/stds are
  exact draws, not Monte Carlo estimates - rerunning reproduces them
  bit-for-bit.

============================================================================
5. SOURCE DATASETS
============================================================================
1. Zachary's karate club - nx.karate_club_graph().
   Origin: W. W. Zachary, "An Information Flow Model for Conflict and
   Fission in Small Groups", Journal of Anthropological Research 33(4),
   1977, pp. 452-473. Bundled with NetworkX (BSD-3-licensed package).
   Size: 34 nodes, 78 edges (integer edge weights 1..7, BINARIZED here).
   Schema: nodes 0..33 with attribute 'club' in {"Mr. Hi", "Officer"}
   (17 + 17 nodes). The two seeded nodes are the historical faction
   leaders: node 0 (Mr. Hi, the instructor) and node 33 (Officer, the
   club administrator).
2. Synthetic weighted two-block graph (Exercise 3) - generated IN-FILE by
   make_weighted_blocks() with fixed seed and documented schema: 2 blocks
   of 15 nodes (30 nodes), within-block edge probability p_in = 0.6 with
   weight 5.0, cross-block probability p_out = 0.4 with weight 0.5,
   numpy.random.default_rng(7). Measured instance: 63 within edges, 91
   cross edges. No external download; no license needed.
3. Synthetic small graphs for edge cases (C4 add-on, 3 isolated nodes):
   trivial in-file constructions, schemas printed in the run log.
No dataset URLs or licenses are fabricated; provenance is limited to what
is stated above.

============================================================================
6. WORKING CODE MAP
============================================================================
- Term / Glossary (pydantic): jargon registry with print_glossary()/lookup().
- LPAConfig (pydantic): variant ("rw" | "sym"), max_iter, tol, clamp,
  abstain_tol - all validated.
- LabelPropagator (dataclass): the from-scratch semi-supervised engine.
  Constructor validates everything; methods: propagate() (clamped
  iteration Y <- S Y, full history recorded), predict() (argmax with -1
  abstain), properties: scores_, normalized_scores_, n_iterations_,
  converged_, seed_mask_.
- adjacency_from_nx(G): DRY binarizing networkx adapter.
- make_weighted_blocks(): seeded weighted 2-block generator (Exercise 3).
- seed_fraction_sweep(): stratified, seeded accuracy-vs-#seeds sweep used
  by BOTH the happy path (draws=5 table) and Exercise 1 (draws=20 curve).
- async_lpa_communities(): the Raghavan-2007 unsupervised flavor (seeded).
- happy_path_karate(): 2-seed classification + convergence readout +
  sweep table + community flavor + seed-figure data.
- community_detection_flavor(): unsupervised LPA on karate (2 update
  orders shown).
- demonstrate_edge_cases(): zero seeds, one-class-only seeds,
  disconnected component, no edges, wrong shapes, non-stochastic init,
  negative rows, NaN, wrong type.
- eli5_walkthrough(): 6-node two-villages toy, one print per round.
- plot_*(): the three core figures (names in section 8).
- Exercise1/2/3Solution (dataclasses): in-file solutions with run()/plot().
- compare_with_pyg(): guarded torch_geometric.nn.LabelPropagation check.
- main(): driver + SELF-CHECK assertions + runtime print.

============================================================================
7. ELI5 CODE WALKTHROUGH
============================================================================
eli5_walkthrough() narrates propagation on a 6-node toy graph (two friend
triangles joined by one bridge) as if speaking to a five-year-old: two
kids announce their teams (the seeds, one red / one blue), everyone else
starts undecided, and each round every kid averages their friends' belief
mix - printed as little score pairs. The two announcers never budge
(clamping!), so beliefs stabilize after a few rounds; the bridge kids end
up torn between teams (71/29), and the walkthrough points at their mixed
scores as the honest signal of "contested node". One print per round,
plus the final census and the row-sums-are-1 sanity check.

============================================================================
8. VISUALIZATION
============================================================================
All figures are saved with dpi=150 into the CURRENT working directory.
- fig_03_lpa_seeds.png
  Karate club with the two seed nodes highlighted: all 32 unlabeled nodes
  small and gray; node 0 as a large red star ("Mr. Hi" seed) and node 33
  as a large blue star ("Officer" seed).
- fig_03_lpa_convergence.png
  Panel 1 (processing): P(Mr. Hi) per iteration for sample nodes - node 0
  (clamped at 1.0), node 33 (clamped at 0.0), node 5 (a firm Mr. Hi
  member whose belief rises to 1), node 8 (the contested bridge node that
  settles at 0.40 and is therefore misclassified), with a 0.5 decision
  line. Panel 2 (processing): max row change per iteration on a log
  scale, with the tol = 1e-6 line and convergence at iteration 51.
- fig_03_lpa_predictions.png
  Outcome: left panel, final predicted labels on the graph (errors ringed
  in yellow - only node 8); right panel, ground-truth clubs for
  comparison. Title reports the measured accuracy 0.9706 (33/34).
- fig_03_lpa_ex1_seed_curve.png (Exercise 1)
  Accuracy vs number of seeds (stratified, 20 seeded draws per point):
  mean +/- std band, 0.5 and the 2-seed leader baseline drawn for
  reference.
- fig_03_lpa_ex3_weighted.png (Exercise 3)
  Bar chart: accuracy of weighted propagation (edge weights 5.0 within /
  0.5 across) vs binarized propagation on the same synthetic weighted
  graph (measured 1.0000 vs 0.6333).

============================================================================
9. EXPECTED OUTCOMES (measured in this environment, 2026-12-31)
============================================================================
Deterministic (fixed seeds everywhere). Reproduce with:
python3 03_label_propagation.py
- Happy path (karate, seeds {0: Mr. Hi, 33: Officer}, rw variant,
  tol 1e-6, max_iter 100): accuracy 0.9706 (33/34) - the ONLY
  misclassified node is 8, a genuine bridge node whose friends are
  2 x Mr. Hi (incl. the leader himself) and 3 x Officer (incl. that
  leader); its final P(Mr. Hi) is 0.4035. Convergence after 51
  iterations (final max row change 9.92e-07 < 1e-6); all score rows sum
  to 1 (min 0.999995); clamped rows are bit-identical to their one-hots.
  Sample belief trajectories (P(Mr. Hi)): node 5 -> 0.00, 0.25, 0.40,
  0.73, 0.93, 0.99, 1.00 at iterations 0, 1, 2, 5, 10, 20, 50; node 8 ->
  0.00, 0.20, 0.22, 0.32, 0.38, 0.40, 0.40.
- Sym variant: same accuracy 0.9706, convergence after 48 iterations;
  raw rows sum to <= 1 (0.25..1.0) and normalized_scores_ renormalizes.
- Seed-fraction sweep table (stratified seeds, 5 draws each, exact for
  this scheme): 2 seeds -> 0.7235 +/- 0.1947; 4 -> 0.8000 +/- 0.1527;
  8 -> 0.9235 +/- 0.0660; 12 -> 0.9353 +/- 0.0288; 16 -> 0.9765
  +/- 0.0288. (The 2-seed row is noisy because a random pair can be two
  peripheral friends; the seeded leaders {0, 33} beat every random pair.)
- Community flavor (async Raghavan LPA, update-order seed 42): 3
  communities of sizes 17/12/5 after 4 rounds; with order seed 7 the same
  algorithm finds 2 communities of sizes 19/15 - order-dependence is real
  and documented.
- Edge cases: zero seeds -> ValueError; all seeds in one class -> every
  node predicted 'Mr. Hi', accuracy 0.5 (= 17/34, correct behavior);
  unlabeled disconnected component (karate + C4) -> component rows sum to
  0, predictions are -1 (abstain), karate part still 0.9706; no-edges
  graph -> 1 iteration, seeded node keeps its label, others -1; wrong
  label-matrix shape -> ValueError; negative initial rows -> ValueError;
  non-stochastic rows (summing to 2.0) -> l1-normalized and the final
  prediction is unchanged (fixed point is start-independent); NaN ->
  ValueError; dict adjacency -> TypeError; non-square -> TypeError;
  non-symmetric -> ValueError.
- Exercise 1 (20 draws): 2 seeds -> 0.7309 +/- 0.1884 (min 0.529,
  max 0.971); 4 -> 0.8324 +/- 0.1319; 8 -> 0.9412 +/- 0.0446; 12 ->
  0.9456 +/- 0.0268; 16 -> 0.9676 +/- 0.0226.
- Exercise 2 (no clamping): the same two seeds WITHOUT clamping converge
  in 74 iterations to (nearly) the SAME soft distribution in every row
  (about [0.1026, 0.1090]; max spread between any two rows 9.5e-06) -
  all 34 nodes are predicted 'Officer', accuracy drops to 0.5. The seeds'
  information smears to the graph's dominant eigenvector; clamping is
  what prevents that.
- Exercise 3 (weighted propagation, 2 blocks x 15, weights 5.0 within /
  0.5 across, seeds {0, 4, 15, 19}): weighted accuracy 1.0000 vs
  binarized accuracy 0.6333 on the same graph (63 within edges, 91 cross
  edges) - the 10x weight ratio steers boundary nodes correctly even
  though cross edges outnumber within edges.
- Runtime: < 20 seconds in this environment (measured ~6-10 s; the
  20-draw sweep dominates). Exit code 0, "SELF-CHECK PASSED (12/12)".

============================================================================
10. EXERCISES (hints only - solutions are in-file, at the bottom)
============================================================================
Exercise 1 - Plot the seed-fraction vs accuracy curve.
  Run the stratified sweep with 20 draws per seed count and plot mean
  +/- std against the number of seeds.
  HINT: use seed_fraction_sweep(); why is the 2-seed band so wide, and
  which specific 2-seed choice does the happy path use instead?
Exercise 2 - Remove the clamping and watch the labels smear.
  Run the happy-path propagation with config.clamp=False and compare
  accuracy, iteration count, and the spread between score rows.
  HINT: with no anchored rows the iteration converges toward the
  dominant eigenvector of the propagation matrix - what does that vector
  look like in EVERY row, and what accuracy does pure majority-class
  collapse give on a 17/17 split?
Exercise 3 - Weighted propagation on a synthetic weighted graph.
  Build the weighted two-block graph, seed 2 nodes per class, and compare
  weighted vs binarized propagation.
  HINT: propagation mass follows edge weights; with within-block edges
  10x heavier than cross edges, how should a boundary node vote even
  when cross edges are more numerous?
"""
# ============================================================================
# Imports
# ============================================================================
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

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
    """Call plt.show() ONLY when the backend is interactive (Agg = file only)."""
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


def set_global_seed(seed: int = 42) -> None:
    """Seed Python's and numpy's global RNGs (deterministic runs)."""
    random.seed(seed)
    np.random.seed(seed)


def section(title: str) -> None:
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
                name="Semi-supervised learning",
                eli5="Learning from a few labeled examples and a lot of "
                "unlabeled ones.",
                formal_definition="Training with y known on a small subset "
                "(seeds) and unknown elsewhere; structure carries the label "
                "information to the unlabeled part.",
                everyday_example="Two kids announce their team; friends "
                "figure out the rest.",
            ),
            Term(
                name="Seed nodes",
                eli5="The few kids who openly declare their team.",
                formal_definition="Nodes with known labels; stored as "
                "seed_labels[i] in {0..C-1}, with -1 for unknown nodes.",
                everyday_example="The first two voters in a show of hands.",
            ),
            Term(
                name="Soft label distribution",
                eli5="A belief mix, like '70% red team, 30% blue team'.",
                formal_definition="Row Y[i] of the n x C score matrix: "
                "non-negative, row-sum 1 (after the rw update), interpreted "
                "as node i's class distribution.",
                everyday_example="A weather forecast: 70% rain, 30% sun.",
            ),
            Term(
                name="Clamping (labeled anchors)",
                eli5="The announcing kids never change their minds - their "
                "belief is nailed down.",
                formal_definition="Resetting seeded rows of Y to their exact "
                "one-hot labels after every propagation step; without it the "
                "iteration converges to the dominant eigenvector and all "
                "label information is lost.",
                everyday_example="Fixed goalposts on a moving field.",
            ),
            Term(
                name="Label propagation",
                eli5="Beliefs spread along friendships by averaging.",
                formal_definition="Iteration Y <- S Y with S = D^{-1} A (or "
                "D^{-1/2} A D^{-1/2}) plus clamping (Zhu & Ghahramani 2002); "
                "converges to the unique harmonic solution.",
                everyday_example="Gossip rounds mixing opinions.",
            ),
            Term(
                name="Row-stochastic matrix",
                eli5="A 'fair averaging' grid: every row shares out exactly "
                "one unit of belief among friends.",
                formal_definition="S with S >= 0 and row sums 1; S = D^{-1}A "
                "averages each node's friends with weights proportional to "
                "edge weights.",
                everyday_example="Splitting one pizza fairly among friends.",
            ),
            Term(
                name="Symmetric normalization",
                eli5="A different way to mix beliefs where popular kids' "
                "opinions count less per friend.",
                formal_definition="S = D^{-1/2} A D^{-1/2}; symmetric but "
                "NOT row-stochastic - rows sum to <= 1, so scores are "
                "renormalized before the sum-to-1 invariant is checked.",
                everyday_example="Volume normalization in a meeting.",
            ),
            Term(
                name="Convergence tolerance",
                eli5="The 'close enough' threshold: stop when nobody's "
                "belief moved more than a hair.",
                formal_definition="Stop when max_i ||Y_new[i] - Y_old[i]||_inf "
                "< tol (1e-6 here); iteration count below max_iter signals a "
                "healthy run.",
                everyday_example="Stopping musical chairs when nobody moves.",
            ),
            Term(
                name="Harmonic solution (absorbing walk)",
                eli5="Each score answers: 'if I wandered randomly, which "
                "announcer would I bump into first?'",
                formal_definition="The unique fixed point Y* with Y* = S Y* "
                "on unseeded rows and one-hots clamped; Y*[i, c] = "
                "P(random walk from i hits a class-c seed before any other "
                "seed).",
                everyday_example="Which exit you drift toward in a mall.",
            ),
            Term(
                name="Abstain (no-information prediction)",
                eli5="Saying 'I honestly cannot tell' instead of guessing.",
                formal_definition="Prediction -1 for nodes whose score row "
                "sums to < abstain_tol (unreachable from every seed); better "
                "than an arbitrary argmax over zeros.",
                everyday_example="A quiz contestant passing on a question.",
            ),
            Term(
                name="Community detection",
                eli5="Finding the friend groups when nobody wears team "
                "shirts.",
                formal_definition="Unsupervised graph partitioning; the LPA "
                "flavor (Raghavan et al. 2007) starts each node with its own "
                "label and adopts neighbor-majority labels asynchronously.",
                everyday_example="Spotting cliques at a party.",
            ),
            Term(
                name="Bridge node",
                eli5="A kid with friends in BOTH groups - the contested one.",
                formal_definition="A node whose neighborhood spans two "
                "communities; its propagated scores hover near uniform and "
                "it is the likeliest misclassification (karate node 8).",
                everyday_example="A bilingual kid between two friend groups.",
            ),
            Term(
                name="Label smearing",
                eli5="What happens without clamping: everyone ends up "
                "believing the same mush.",
                formal_definition="Unclamped diffusion converges to the "
                "dominant eigenvector of S (scaled), identical in every row, "
                "so argmax gives one class for all nodes.",
                everyday_example="A rumor repeated until everyone says the "
                "same thing.",
            ),
            Term(
                name="Edge weight",
                eli5="How strong a friendship is - strong friendships "
                "convince more.",
                formal_definition="Non-negative adjacency entry; propagation "
                "averages are weighted by it (S = D^{-1} A with weighted A).",
                everyday_example="Best friends persuade more than "
                "acquaintances.",
            ),
            Term(
                name="Stratified seeding",
                eli5="Picking announcers from BOTH teams so the game can "
                "happen at all.",
                formal_definition="Sampling seeds with equal counts per "
                "class; used in the accuracy sweeps so both classes are "
                "always represented.",
                everyday_example="Both teams get a captain before kickoff.",
            ),
        ]
    )


# ============================================================================
# Config (pydantic) with validators
# ============================================================================


class LPAConfig(BaseModel):
    """Configuration of one label-propagation run (validated)."""

    variant: str = "rw"          # "rw" = D^{-1} A   |  "sym" = D^{-1/2} A D^{-1/2}
    max_iter: int = 100
    tol: float = 1e-6
    clamp: bool = True
    abstain_tol: float = 1e-12

    @field_validator("variant")
    @classmethod
    def _check_variant(cls, v: str) -> str:
        allowed = {"rw", "sym"}
        if v not in allowed:
            raise ValueError(f"variant must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("max_iter")
    @classmethod
    def _check_max_iter(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"max_iter must be >= 1, got {v}")
        return v

    @field_validator("tol", "abstain_tol")
    @classmethod
    def _check_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"tolerances must be > 0, got {v}")
        return v


# ============================================================================
# Core algorithm (dataclass) - from-scratch semi-supervised label propagation
# ============================================================================


@dataclass
class LabelPropagator:
    """Clamped label propagation (Zhu & Ghahramani style), from scratch.

    One iteration is a single matrix multiply Y <- S Y where
    S = D^{-1} A (variant "rw") or D^{-1/2} A D^{-1/2} (variant "sym"),
    followed by CLAMPING: seeded rows are reset to their exact one-hot
    labels. Clamping anchors the labels; without it every row smears
    toward the dominant eigenvector of S (Exercise 2 demonstrates).

    Examples
    --------
    >>> lp = LabelPropagator(adjacency=A, seed_labels=s, num_classes=2)
    >>> lp.propagate()          # doctest: +SKIP
    >>> lp.predict()            # doctest: +SKIP
    """

    adjacency: np.ndarray
    seed_labels: np.ndarray
    num_classes: int
    config: LPAConfig = field(default_factory=LPAConfig)
    initial_scores: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        # ------------------------------------------------- adjacency checks
        try:
            A = np.asarray(self.adjacency, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"adjacency must be a numeric 2-D square array "
                f"(got {type(self.adjacency).__name__}): {exc}"
            ) from exc
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise TypeError(
                f"adjacency must be a square 2-D array, got shape {A.shape}"
            )
        if not np.all(np.isfinite(A)):
            raise ValueError("adjacency contains NaN or +/-inf (missing "
                             "values are not allowed in a graph structure)")
        if not np.allclose(A, A.T):
            raise ValueError("adjacency must be symmetric for an "
                             "undirected graph")
        if np.any(A < 0):
            raise ValueError(
                "adjacency has negative weights: propagation averages must "
                "be non-negative mixtures; use weights >= 0"
            )
        self._A = A
        self.n = int(A.shape[0])

        # ------------------------------------------------ seed-label checks
        seeds = np.asarray(self.seed_labels)
        if seeds.shape != (self.n,):
            raise ValueError(
                f"seed_labels must have shape ({self.n},); got {seeds.shape}"
            )
        if not np.issubdtype(seeds.dtype, np.number):
            raise TypeError("seed_labels must be numeric (-1 or class ids)")
        if not np.all(np.isfinite(seeds.astype(float))):
            raise ValueError("seed_labels contains NaN or +/-inf")
        if not np.all(seeds.astype(float) == np.round(seeds.astype(float))):
            raise ValueError("seed_labels must be integers (-1 or class ids)")
        seeds = seeds.astype(np.int64)
        if seeds.size and (seeds.min() < -1 or seeds.max() >= self.num_classes):
            raise ValueError(
                f"seed_labels must be -1 (unknown) or in 0..{self.num_classes - 1}"
            )
        self.seed_mask_ = seeds >= 0
        if not self.seed_mask_.any():
            raise ValueError(
                "nothing to propagate: no seed nodes are labeled "
                "(at least one entry of seed_labels must be >= 0)"
            )
        self._seeds = seeds
        if self.num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {self.num_classes}")

        # ------------------------------------------- initial-scores checks
        normalized_rows: List[int] = []
        if self.initial_scores is not None:
            Y0 = np.asarray(self.initial_scores, dtype=float)
            if Y0.shape != (self.n, self.num_classes):
                raise ValueError(
                    f"initial_scores must have shape "
                    f"({self.n}, {self.num_classes}); got {Y0.shape}"
                )
            if not np.all(np.isfinite(Y0)):
                raise ValueError("initial_scores contains NaN or +/-inf")
            if np.any(Y0 < 0):
                raise ValueError(
                    "initial_scores has negative entries: a soft label "
                    "distribution cannot be negative (l1-normalization "
                    "cannot fix signs)"
                )
            # Documented choice: rows not summing to 1 are l1-NORMALIZED.
            row_sums = Y0.sum(axis=1)
            bad = np.abs(row_sums - 1.0) > 1e-9
            if np.any(bad & ~self.seed_mask_):
                normalized_rows = [int(i) for i in np.where(bad)[0]]
            Y0 = Y0 / np.where(row_sums > 0, row_sums, 1.0)[:, None]
            self._init_unseeded = Y0
        else:
            self._init_unseeded = None
        self.normalized_init_rows_ = normalized_rows

        # -------------------------------------------------- propagation op
        deg = A.sum(axis=1)
        if self.config.variant == "rw":
            dinv = np.where(deg > 0, 1.0 / np.where(deg > 0, deg, 1.0), 0.0)
            self._S = dinv[:, None] * A
        else:
            isqrt = np.where(deg > 0,
                             1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
            self._S = isqrt[:, None] * A * isqrt[None, :]

        # initial one-hots for the clamped rows
        one_hots = np.zeros((self.n, self.num_classes))
        idx = np.where(self.seed_mask_)[0]
        one_hots[idx, seeds[idx]] = 1.0
        self._clamped_rows = one_hots[self.seed_mask_].copy()

        # run state
        self.scores_: np.ndarray = np.zeros((0, self.num_classes))
        self.history_: List[np.ndarray] = []
        self.deltas_: List[float] = []
        self.n_iterations_ = 0
        self.converged_ = False

    # ------------------------------------------------------------- initial
    def _initial_Y(self) -> np.ndarray:
        Y = np.zeros((self.n, self.num_classes))
        if self._init_unseeded is not None:
            Y[~self.seed_mask_] = self._init_unseeded[~self.seed_mask_]
        Y[self.seed_mask_] = self._clamped_rows
        return Y

    # ------------------------------------------------------------ propagate
    def propagate(self) -> np.ndarray:
        """Run the clamped diffusion to convergence; returns soft scores."""
        Y = self._initial_Y()
        self.history_ = [Y.copy()]
        self.deltas_ = []
        for _ in range(self.config.max_iter):
            Y_new = self._S @ Y
            if self.config.clamp:
                # THE key mechanism: anchor the known labels every round.
                Y_new[self.seed_mask_] = self._clamped_rows
            delta = float(np.abs(Y_new - Y).max())
            Y = Y_new
            self.history_.append(Y.copy())
            self.deltas_.append(delta)
            self.n_iterations_ += 1
            if delta < self.config.tol:
                self.converged_ = True
                break
        self.scores_ = Y
        return Y

    # --------------------------------------------------------------- predict
    def predict(self) -> np.ndarray:
        """argmax per row; -1 (abstain) where no label mass ever arrived."""
        if self.scores_.size == 0:
            raise RuntimeError("call propagate() before predict()")
        row_mass = self.scores_.sum(axis=1)
        preds = np.argmax(self.scores_, axis=1).astype(np.int64)
        preds[row_mass < self.config.abstain_tol] = -1
        return preds

    # -------------------------------------------------------------- scores
    @property
    def normalized_scores_(self) -> np.ndarray:
        """Row-l1-normalized scores (identical argmax; rows sum to 1)."""
        Y = self.scores_
        if Y.size == 0:
            raise RuntimeError("call propagate() first")
        sums = Y.sum(axis=1, keepdims=True)
        safe = np.where(sums > 0, sums, 1.0)
        return Y / safe


# ============================================================================
# DRY adapters / generators / sweep helper
# ============================================================================


def adjacency_from_nx(G: nx.Graph) -> np.ndarray:
    """Binarized numpy adjacency of a networkx graph (weights ignored)."""
    A = nx.to_numpy_array(G)
    return (A != 0).astype(float)


def make_weighted_blocks(
    seed: int = 7, n_per_block: int = 15, p_in: float = 0.6, p_out: float = 0.4,
    w_in: float = 5.0, w_out: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Seeded weighted 2-block graph (schema in docstring section 5).

    Within-block edges get weight w_in (5.0), cross-block edges w_out
    (0.5). Exactly one rng.random() draw per pair, so the edge pattern is
    reproducible; deterministic given `seed`.
    """
    rng = np.random.default_rng(seed)
    n = 2 * n_per_block
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            same = (i < n_per_block) == (j < n_per_block)
            if rng.random() < (p_in if same else p_out):
                A[i, j] = A[j, i] = w_in if same else w_out
    labels = np.array([0] * n_per_block + [1] * n_per_block)
    return A, labels


def seed_fraction_sweep(
    adjacency: np.ndarray,
    truth: np.ndarray,
    seed_counts: Tuple[int, ...] = (2, 4, 8, 12, 16),
    draws: int = 5,
) -> pd.DataFrame:
    """Accuracy vs number of seeds, STRATIFIED (half per class), seeded.

    rng per draw = default_rng(97 * rep + count): fully reproducible; the
    module's documented numbers are exact for this scheme.
    """
    n = adjacency.shape[0]
    rows = []
    for count in seed_counts:
        per_class = count // 2
        accs = []
        for rep in range(draws):
            rng = np.random.default_rng(97 * rep + count)
            idx0 = rng.choice(np.where(truth == 0)[0], size=per_class,
                              replace=False)
            idx1 = rng.choice(np.where(truth == 1)[0], size=per_class,
                              replace=False)
            seeds = np.full(n, -1, dtype=np.int64)
            seeds[idx0] = 0
            seeds[idx1] = 1
            lp = LabelPropagator(adjacency=adjacency, seed_labels=seeds,
                                 num_classes=2)
            lp.propagate()
            accs.append(float(np.mean(lp.predict() == truth)))
        accs = np.array(accs)
        rows.append({
            "n_seeds": 2 * per_class,
            "mean_acc": round(float(accs.mean()), 4),
            "std_acc": round(float(accs.std()), 4),
            "min_acc": round(float(accs.min()), 4),
            "max_acc": round(float(accs.max()), 4),
        })
    return pd.DataFrame(rows)


def async_lpa_communities(
    adjacency: np.ndarray, seed: int = 42, max_rounds: int = 50
) -> Tuple[np.ndarray, int]:
    """Unsupervised community LPA (Raghavan et al. 2007 flavor).

    Every node starts with its own unique label; in each round nodes are
    visited in a seeded random order and adopt the most frequent neighbor
    label (random tie-break from the same seeded rng). The node's own
    label is NOT part of its vote (documented choice). Deterministic
    given `seed`, but results depend on that order - a documented caveat.
    """
    rng = np.random.default_rng(seed)
    n = adjacency.shape[0]
    labels = np.arange(n, dtype=np.int64)
    rounds = 0
    for _ in range(max_rounds):
        changed = False
        for i in rng.permutation(n):
            neigh = np.nonzero(adjacency[i])[0]
            counts = Counter(labels[neigh].tolist())
            if not counts:
                continue  # isolated node keeps its label forever
            best = max(counts.values())
            tied = [lab for lab, c in counts.items() if c == best]
            if len(tied) == 1:
                new_label = tied[0]
            else:
                new_label = tied[int(rng.integers(len(tied)))]
            if new_label != labels[i]:
                labels[i] = new_label
                changed = True
        rounds += 1
        if not changed:
            break
    return labels, rounds


# ============================================================================
# Happy paths
# ============================================================================


def happy_path_karate() -> Tuple[LabelPropagator, np.ndarray]:
    section("HAPPY PATH: karate club semi-supervised classification, 2 seeds")
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)
    clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                      for i in sorted(karate.nodes())])
    n = A.shape[0]
    print(f"graph: {n} nodes, {karate.number_of_edges()} edges (binarized); "
          "clubs: 17 Mr. Hi / 17 Officer")

    # Seed exactly the two faction leaders.
    seeds = np.full(n, -1, dtype=np.int64)
    seeds[0] = 0    # Mr. Hi, the instructor
    seeds[33] = 1   # the Officer (club administrator)
    lp = LabelPropagator(adjacency=A, seed_labels=seeds, num_classes=2)
    lp.propagate()
    preds = lp.predict()
    acc = float(np.mean(preds == clubs))
    errors = [int(i) for i in np.where(preds != clubs)[0]]
    print(f"seeded nodes: 0 -> Mr. Hi, 33 -> Officer (the two leaders)")
    print(f"accuracy: {acc:.4f} ({int((preds == clubs).sum())}/{n})")
    print(f"misclassified nodes: {errors}")
    print(f"converged: {lp.converged_} after {lp.n_iterations_} iterations "
          f"(final max row change {lp.deltas_[-1]:.2e} < tol 1e-6)")
    print(f"row sums of soft scores: min {lp.scores_.sum(1).min():.6f}, "
          f"max {lp.scores_.sum(1).max():.6f} (should be ~1)")
    print(f"contested node 8: friends {sorted(karate.neighbors(8))} -> clubs "
          f"{[karate.nodes[j]['club'] for j in sorted(karate.neighbors(8))]}"
          f"; final P(Mr. Hi) = {lp.scores_[8, 0]:.4f} -> predicted Officer")
    print("  (a genuine bridge node: 2 Mr. Hi friends incl. the leader, but "
          "3 Officer friends incl. THAT leader - diffusion follows the "
          "majority of neighbors)")

    # Sym variant (secondary measurement).
    lp_sym = LabelPropagator(
        adjacency=A, seed_labels=seeds, num_classes=2,
        config=LPAConfig(variant="sym"),
    )
    lp_sym.propagate()
    print(f"\nsym variant: accuracy "
          f"{float(np.mean(lp_sym.predict() == clubs)):.4f}, "
          f"{lp_sym.n_iterations_} iterations, raw row sums "
          f"{lp_sym.scores_.sum(1).min():.2f}..{lp_sym.scores_.sum(1).max():.2f}"
          " (renormalized in normalized_scores_)")

    # Seed-fraction sweep table (the guidance-requested readout).
    print("\nseed-fraction sweep (stratified seeds, 5 draws each):")
    df = seed_fraction_sweep(A, clubs, draws=5)
    print(df.to_string(index=False))
    print("reading: more seeds -> higher mean and much lower variance; the")
    print("two-leader choice in the happy path beats every random pair.")

    return lp, clubs


def community_detection_flavor() -> None:
    section("COMMUNITY-DETECTION FLAVOR: unsupervised LPA (Raghavan 2007)")
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)
    for order_seed in [42, 7]:
        labels, rounds = async_lpa_communities(A, seed=order_seed)
        sizes = sorted(Counter(labels.tolist()).values(), reverse=True)
        print(f"update-order seed {order_seed}: {len(set(labels.tolist()))} "
              f"communities, sizes {sizes}, {rounds} round(s)")
    print("note: the unsupervised flavor is ORDER-DEPENDENT (a known LPA")
    print("property) - the same algorithm finds 3 communities with one")
    print("update order and 2 with another; practitioners run several")
    print("orders and aggregate. Communities are structural, not the two")
    print("semantic factions (17/17).")


# ============================================================================
# Edge cases & failure scenarios
# ============================================================================


def demonstrate_edge_cases() -> None:
    section("EDGE CASES & FAILURE SCENARIOS")
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate)
    clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                      for i in sorted(karate.nodes())])
    results: List[str] = []

    def expect(label: str, exc: Optional[BaseException], kind: type) -> None:
        ok = isinstance(exc, kind)
        results.append(f"{'PASS' if ok else 'FAIL'}: {label}")
        print(f"    {'PASS' if ok else 'FAIL'}: {label}"
              + (f" -> {type(exc).__name__}: {str(exc)[:80]}" if exc else ""))

    print("\n1) zero seed nodes -> ValueError (nothing to propagate)")
    try:
        LabelPropagator(adjacency=A, seed_labels=np.full(34, -1), num_classes=2)
        expect("zero seeds raise ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("zero seeds raise ValueError", e, ValueError)

    print("\n2) all seeds in ONE class -> that class everywhere (documented)")
    s = np.full(34, -1, dtype=np.int64); s[0] = 0
    lp = LabelPropagator(adjacency=A, seed_labels=s, num_classes=2)
    lp.propagate()
    preds = lp.predict()
    acc = float(np.mean(preds == clubs))
    ok = set(preds.tolist()) == {0} and abs(acc - 0.5) < 1e-9
    results.append(f"{'PASS' if ok else 'FAIL'}: one-class seeds -> all Mr. Hi, "
                   f"accuracy {acc:.4f} = 17/34")
    print(f"    {'PASS' if ok else 'FAIL'}: predictions are all class 0; "
          f"accuracy vs truth = {acc:.4f} (correct behavior: no Officer "
          "evidence exists, so none is invented)")

    print("\n3) unlabeled DISCONNECTED component (karate + C4): no label "
          "can reach it")
    big = np.zeros((38, 38))
    big[:34, :34] = A
    big[34:, 34:] = adjacency_from_nx(nx.cycle_graph(4))
    s = np.full(38, -1, dtype=np.int64); s[0] = 0; s[33] = 1
    lpd = LabelPropagator(adjacency=big, seed_labels=s, num_classes=2)
    lpd.propagate()
    pd_ = lpd.predict()
    print(f"    disconnected rows' score sums: {lpd.scores_[34:].sum(1).tolist()}")
    print(f"    predictions in that component: {pd_[34:].tolist()} (all -1 = "
          "abstain)")
    ok = np.all(pd_[34:] == -1) and np.all(lpd.scores_[34:].sum(1) == 0)
    karate_part_acc = float(np.mean(pd_[:34] == clubs))
    results.append(f"{'PASS' if ok else 'FAIL'}: unreachable component abstains "
                   f"(-1); karate part still {karate_part_acc:.4f}")
    print(f"    {'PASS' if ok else 'FAIL'}: limitation documented - mass cannot "
          f"cross components; karate part accuracy {karate_part_acc:.4f}")

    print("\n4) wrong label-matrix shape -> ValueError")
    try:
        bad = np.zeros((34, 3))
        LabelPropagator(adjacency=A, seed_labels=np.where(
            np.arange(34) < 2, 0, -1), num_classes=2, initial_scores=bad)
        expect("initial_scores wrong shape raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("initial_scores wrong shape raises ValueError", e, ValueError)

    print("\n5) non-stochastic initial rows (sum 2.0) -> l1-normalized "
          "(documented choice)")
    seeds = np.full(34, -1, dtype=np.int64); seeds[0] = 0; seeds[33] = 1
    Y0 = np.zeros((34, 2))
    Y0[0, 0] = 1.0
    Y0[33, 1] = 1.0
    Y0[~(seeds >= 0)] = 1.0  # every unseeded row is [1, 1] -> sums to 2.0
    lpn = LabelPropagator(adjacency=A, seed_labels=seeds, num_classes=2,
                          initial_scores=Y0)
    lpn.propagate()
    base = LabelPropagator(adjacency=A, seed_labels=seeds, num_classes=2)
    base.propagate()
    same = np.array_equal(lpn.predict(), base.predict())
    print(f"    normalized rows: {len(lpn.normalized_init_rows_)} (info "
          f"recorded at construction)")
    ok = same and len(lpn.normalized_init_rows_) > 0
    results.append(f"{'PASS' if ok else 'FAIL'}: non-stochastic rows "
                   "l1-normalized; prediction identical (fixed point is "
                   "start-independent)")
    print(f"    {'PASS' if ok else 'FAIL'}: predictions identical to the "
          "zero-start run: the harmonic fixed point is unique")

    print("\n6) NEGATIVE initial rows -> ValueError")
    try:
        Yneg = np.zeros((34, 2)); Yneg[5, 0] = -0.5; Yneg[5, 1] = 1.5
        LabelPropagator(adjacency=A, seed_labels=seeds, num_classes=2,
                        initial_scores=Yneg)
        expect("negative initial rows raise ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("negative initial rows raise ValueError", e, ValueError)

    print("\n7) graph with NO edges (3 isolated nodes, node 0 seeded)")
    A0 = np.zeros((3, 3))
    s0 = np.array([1, -1, -1], dtype=np.int64)
    lp0 = LabelPropagator(adjacency=A0, seed_labels=s0, num_classes=2)
    lp0.propagate()
    p0 = lp0.predict()
    ok = p0.tolist() == [1, -1, -1] and lp0.n_iterations_ == 1
    results.append(f"{'PASS' if ok else 'FAIL'}: no edges -> seeded node keeps "
                   f"label, others abstain, {lp0.n_iterations_} iteration")
    print(f"    {'PASS' if ok else 'FAIL'}: predictions {p0.tolist()} after "
          f"{lp0.n_iterations_} iteration (isolated rows of S are zero)")

    print("\n8) NaN adjacency (missing values) -> ValueError")
    try:
        Anan = A.copy().astype(float); Anan[0, 1] = Anan[1, 0] = np.nan
        LabelPropagator(adjacency=Anan, seed_labels=seeds, num_classes=2)
        expect("NaN adjacency raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("NaN adjacency raises ValueError", e, ValueError)

    print("\n9) wrong adjacency type (dict) / non-square -> TypeError")
    try:
        LabelPropagator(adjacency={"a": 1}, seed_labels=np.array([0]),
                        num_classes=1)  # type: ignore[arg-type]
        expect("dict adjacency raises TypeError", None, TypeError)
    except Exception as e:  # noqa: BLE001
        expect("dict adjacency raises TypeError", e, TypeError)
    try:
        LabelPropagator(adjacency=np.zeros((3, 4)),
                        seed_labels=np.array([0, -1, -1]), num_classes=1)
        expect("non-square adjacency raises TypeError", None, TypeError)
    except Exception as e:  # noqa: BLE001
        expect("non-square adjacency raises TypeError", e, TypeError)

    print("\n10) non-symmetric adjacency -> ValueError")
    try:
        Asy = np.zeros((3, 3)); Asy[0, 1] = 1.0
        LabelPropagator(adjacency=Asy, seed_labels=np.array([0, -1, -1]),
                        num_classes=1)
        expect("non-symmetric adjacency raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("non-symmetric adjacency raises ValueError", e, ValueError)

    print("\n11) invalid config -> pydantic ValidationError")
    try:
        LPAConfig(variant="banana")
        expect("LPAConfig(variant='banana') rejected", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("LPAConfig(variant='banana') rejected", e, ValueError)

    print("\nSummary of edge-case checks:")
    for line in results:
        print(f"    {line}")
    assert all(line.startswith("PASS") for line in results), "edge-case regression"
    print("    ALL EDGE-CASE CHECKS PASSED")


# ============================================================================
# ELI5 walkthrough on a tiny toy graph
# ============================================================================


def eli5_walkthrough() -> None:
    section("ELI5 CODE WALKTHROUGH (toy graph, 6 nodes: two villages)")
    # Two triangles (villages) joined by one bridge (2, 3).
    A = np.array([
        [0, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 1],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1, 0],
    ])
    seeds = np.array([0, -1, -1, -1, -1, 1], dtype=np.int64)
    lp = LabelPropagator(adjacency=A, seed_labels=seeds, num_classes=2)
    lp.propagate()  # the real run (tol 1e-6); we narrate its first rounds
    print("Two villages of three kids each; kid 0 announces RED (class 0),")
    print("kid 5 announces BLUE (class 1). Everyone else is undecided (0/0).")
    print("Each round every kid averages their friends' belief mixes;")
    print("the two announcers are CLAMPED - they never budge.\n")
    Y = lp._initial_Y()
    for t in range(3):
        print(f"Round {t}: beliefs (P(red), P(blue)) per kid:")
        for i in range(6):
            tag = " <- CLAMPED announcer" if seeds[i] >= 0 else ""
            print(f"  kid {i}: ({Y[i, 0]:.3f}, {Y[i, 1]:.3f}){tag}")
        Y_new = lp._S @ Y
        Y_new[lp.seed_mask_] = lp._clamped_rows
        delta = float(np.abs(Y_new - Y).max())
        Y = Y_new
        print(f"  biggest belief move this round: {delta:.4f}\n")
    print(f"...the real run keeps iterating until the biggest move is below")
    print(f"tol = 1e-6, which takes {lp.n_iterations_} rounds. Final census:")
    for i in range(6):
        print(f"  kid {i}: ({lp.scores_[i, 0]:.3f}, {lp.scores_[i, 1]:.3f}) "
              f"-> team {'red' if lp.scores_[i, 0] >= 0.5 else 'blue'}")
    print("Look at the bridge kids 2 and 3: their beliefs are torn - 71/29,")
    print("far from the pure 100/0 of the village kids. That mixedness is")
    print("the 'contested node' signal, exactly like karate node 8. And")
    print("every row sums to 1: beliefs are honest probabilities, never")
    print("more, never less.")


# ============================================================================
# Figures
# ============================================================================


def plot_seed_graph() -> None:
    """Figure (a): the karate club with the two seed nodes highlighted."""
    karate = nx.karate_club_graph()
    pos = nx.spring_layout(karate, seed=42)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    others = [i for i in karate.nodes() if i not in (0, 33)]
    nx.draw_networkx_edges(karate, pos, alpha=0.35, ax=ax)
    nx.draw_networkx_nodes(karate, pos, nodelist=others,
                           node_color="lightgray", node_size=110,
                           ax=ax, edgecolors="black", linewidths=0.6)
    # draw_networkx_nodes does not accept a marker= kwarg, so the two star
    # markers are drawn directly with the underlying scatter.
    ax.scatter([pos[0][0]], [pos[0][1]], s=780, marker="*", c="tab:red",
               edgecolors="black", linewidths=0.8, zorder=3)
    ax.scatter([pos[33][0]], [pos[33][1]], s=780, marker="*", c="tab:blue",
               edgecolors="black", linewidths=0.8, zorder=3)
    ax.set_title("Module 03 - input: karate club with exactly TWO seed nodes\n"
                 "node 0 = 'Mr. Hi' (red star), node 33 = 'Officer' (blue star);\n"
                 "all other nodes are unlabeled (gray)")
    ax.set_xlabel("spring layout x (seed 42)")
    ax.set_ylabel("spring layout y")
    ax.legend(handles=[
        plt.Line2D([], [], marker="*", ls="", color="tab:red", markersize=14,
                   label="seed: Mr. Hi (node 0)"),
        plt.Line2D([], [], marker="*", ls="", color="tab:blue", markersize=14,
                   label="seed: Officer (node 33)"),
        plt.Line2D([], [], marker="o", ls="", color="lightgray",
                   markersize=9, label="unlabeled (32 nodes)"),
    ], loc="upper left")
    fig.tight_layout()
    fig.savefig("fig_03_lpa_seeds.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_03_lpa_seeds.png")


def plot_convergence(lp: LabelPropagator) -> None:
    """Figure (b): belief trajectories + convergence curve."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    ax = axes[0]
    iters = np.arange(len(lp.history_))
    sample_nodes = [0, 5, 8, 33]
    colors = {0: "tab:red", 5: "tab:orange", 8: "tab:green", 33: "tab:blue"}

    def role(node: int) -> str:
        if node == 0:
            return "clamped Mr. Hi"
        if node == 33:
            return "clamped Officer"
        return "unlabeled"

    for node in sample_nodes:
        traj = [h[node, 0] for h in lp.history_]
        ax.plot(iters, traj, color=colors[node],
                label=f"node {node} ({role(node)})")
    ax.axhline(0.5, color="gray", ls="--", lw=1,
               label="0.5 decision boundary")
    ax.set_xlabel("propagation iteration")
    ax.set_ylabel("P(Mr. Hi)")
    ax.set_title("Evolution of soft label distributions\n"
                 "node 8 (bridge) settles at 0.40 -> misclassified")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.semilogy(np.arange(1, len(lp.deltas_) + 1), lp.deltas_,
                color="tab:blue", label="max row change per iteration")
    ax.axhline(lp.config.tol, color="gray", ls="--", lw=1,
               label=f"tol = {lp.config.tol:g}")
    ax.axvline(lp.n_iterations_, color="tab:green", ls=":", lw=1.2,
               label=f"converged at iteration {lp.n_iterations_}")
    ax.set_xlabel("propagation iteration")
    ax.set_ylabel("max row change (log scale)")
    ax.set_title("Convergence: max row change falls below tol\n"
                 f"{lp.n_iterations_} iterations < max_iter "
                 f"{lp.config.max_iter}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("fig_03_lpa_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_03_lpa_convergence.png")


def plot_predictions(lp: LabelPropagator, clubs: np.ndarray) -> None:
    """Figure (c): predicted vs ground-truth labels, errors highlighted."""
    karate = nx.karate_club_graph()
    pos = nx.spring_layout(karate, seed=42)
    preds = lp.predict()
    errors = [int(i) for i in np.where(preds != clubs)[0]]
    acc = float(np.mean(preds == clubs))
    pred_colors = ["tab:red" if p == 0 else "tab:blue" for p in preds]
    truth_colors = ["tab:red" if c == 0 else "tab:blue" for c in clubs]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))
    nx.draw_networkx_edges(karate, pos, alpha=0.35, ax=axes[0])
    nx.draw_networkx_nodes(karate, pos, node_color=pred_colors,
                           node_size=180, ax=axes[0], edgecolors="black",
                           linewidths=0.6)
    nx.draw_networkx_nodes(karate, pos, nodelist=errors, node_size=420,
                           node_color="none", edgecolors="yellow",
                           linewidths=2.6, ax=axes[0])
    axes[0].set_title(f"PREDICTED labels (label propagation)\n"
                      f"accuracy {acc:.4f} ({int((preds == clubs).sum())}/34); "
                      f"error node {errors} ringed in yellow")
    axes[0].set_xlabel("spring layout x")
    axes[0].set_ylabel("spring layout y")
    axes[0].legend(handles=[
        plt.Line2D([], [], marker="o", ls="", color="tab:red",
                   label="predicted Mr. Hi"),
        plt.Line2D([], [], marker="o", ls="", color="tab:blue",
                   label="predicted Officer"),
    ], loc="upper left", fontsize=8)

    nx.draw_networkx_edges(karate, pos, alpha=0.35, ax=axes[1])
    nx.draw_networkx_nodes(karate, pos, node_color=truth_colors,
                           node_size=180, ax=axes[1], edgecolors="black",
                           linewidths=0.6)
    axes[1].set_title("GROUND TRUTH clubs (not shown to the algorithm)\n"
                      "compare: only node 8 differs - a true bridge node")
    axes[1].set_xlabel("spring layout x")
    axes[1].set_ylabel("spring layout y")
    axes[1].legend(handles=[
        plt.Line2D([], [], marker="o", ls="", color="tab:red",
                   label="Mr. Hi faction"),
        plt.Line2D([], [], marker="o", ls="", color="tab:blue",
                   label="Officer faction"),
    ], loc="upper left", fontsize=8)
    fig.suptitle("Module 03 - outcome: two seeds were enough for 33/34",
                 y=1.0)
    fig.tight_layout()
    fig.savefig("fig_03_lpa_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_03_lpa_predictions.png")


# ============================================================================
# EXERCISE SOLUTIONS (hints are in docstring section 10; solutions here)
# ============================================================================


@dataclass
class Exercise1Solution:
    """Ex.1: seed-fraction vs accuracy curve (20 seeded draws per point)."""

    def run(self) -> pd.DataFrame:
        karate = nx.karate_club_graph()
        A = adjacency_from_nx(karate)
        clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                          for i in sorted(karate.nodes())])
        df = seed_fraction_sweep(A, clubs, draws=20)
        print(df.to_string(index=False))
        print("\nReading: accuracy climbs steeply from 0.73 (2 random seeds,")
        print("std 0.19 - a random pair can be two peripheral friends) to")
        print("0.97 (16 seeds, std 0.02). The happy path's two LEADERS beat")
        print("every random pair because leaders sit at the graph's two")
        print("diffusion centers; ordinary nodes label their street, leaders")
        print("label the whole club.")
        return df

    def plot(self, df: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(7.8, 5.0))
        ax.errorbar(df["n_seeds"], df["mean_acc"], yerr=df["std_acc"],
                    marker="o", capsize=4, color="tab:blue",
                    label="stratified random seeds (20 draws, mean +/- std)")
        ax.axhline(0.5, color="gray", ls=":", lw=1,
                   label="chance level (17/17 split)")
        ax.axhline(0.9706, color="tab:green", ls="--", lw=1.2,
                   label="happy path: the two leaders (0.9706)")
        ax.set_xlabel("number of seed nodes (half per class)")
        ax.set_ylabel("classification accuracy vs ground truth")
        ax.set_title("Exercise 1: accuracy vs label budget on the karate club")
        ax.set_ylim(0.3, 1.05)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig("fig_03_lpa_ex1_seed_curve.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
        show_figure()
        print("saved fig_03_lpa_ex1_seed_curve.png")


@dataclass
class Exercise2Solution:
    """Ex.2: disable clamping and watch the labels smear."""

    def run(self) -> pd.DataFrame:
        karate = nx.karate_club_graph()
        A = adjacency_from_nx(karate)
        clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                          for i in sorted(karate.nodes())])
        seeds = np.full(34, -1, dtype=np.int64); seeds[0] = 0; seeds[33] = 1

        with_clamp = LabelPropagator(adjacency=A, seed_labels=seeds,
                                     num_classes=2)
        with_clamp.propagate()
        no_clamp = LabelPropagator(
            adjacency=A, seed_labels=seeds, num_classes=2,
            config=LPAConfig(clamp=False, max_iter=200),
        )
        no_clamp.propagate()
        Y = no_clamp.scores_
        spread = float((Y.max(axis=0) - Y.min(axis=0)).max())
        df = pd.DataFrame({
            "setting": ["with clamping", "without clamping"],
            "accuracy": [round(float(np.mean(with_clamp.predict() == clubs)), 4),
                         round(float(np.mean(no_clamp.predict() == clubs)), 4)],
            "iterations": [with_clamp.n_iterations_, no_clamp.n_iterations_],
            "distinct_predictions": [
                len(set(with_clamp.predict().tolist())),
                len(set(no_clamp.predict().tolist()))],
            "max_row_spread": [round(float(
                (with_clamp.scores_.max(axis=0)
                 - with_clamp.scores_.min(axis=0)).max()), 4),
                round(spread, 8)],
        })
        print(df.to_string(index=False))
        print(f"\nWithout clamping every row converged to nearly the same "
              f"distribution (~[{Y[0, 0]:.4f}, {Y[0, 1]:.4f}]); the max")
        print(f"spread between ANY two rows is {spread:.2e} - the two seeds'")
        print("one-hot information washed out into the graph's DOMINANT")
        print("EIGENVECTOR of the propagation matrix (same direction in")
        print("every row, scaled by 1). All nodes then argmax to the same")
        print("class ('Officer'), and on a 17/17 split majority-collapse")
        print("scores 0.5. CLAMPING is what anchors the labels: the clamped")
        print("rows act like absorbing states of a random walk, and the")
        print("fixed point becomes the harmonic solution instead of the")
        print("dominant eigenvector.")
        return df


@dataclass
class Exercise3Solution:
    """Ex.3: weighted vs binarized propagation on a weighted block graph."""

    def run(self) -> pd.DataFrame:
        A, labels = make_weighted_blocks()
        n_within = int((A[:15, :15] > 0).sum() // 2)
        n_cross = int((A[:15, 15:] > 0).sum())
        seeds = np.full(30, -1, dtype=np.int64)
        seeds[0] = 0; seeds[4] = 0          # two class-0 seeds
        seeds[15] = 1; seeds[19] = 1        # two class-1 seeds
        print(f"weighted 2-block graph: {n_within} within edges (weight 5.0), "
              f"{n_cross} cross edges (weight 0.5)")
        print(f"seeds: nodes {{0, 4}} -> class 0, {{15, 19}} -> class 1")
        rows = []
        for name, Adj in [("weighted (5.0 within / 0.5 across)", A),
                          ("binarized (all weights 1.0)", (A > 0).astype(float))]:
            lp = LabelPropagator(adjacency=Adj, seed_labels=seeds,
                                 num_classes=2)
            lp.propagate()
            acc = float(np.mean(lp.predict() == labels))
            rows.append({"propagation": name,
                         "accuracy": round(acc, 4),
                         "iterations": lp.n_iterations_})
            print(f"  {name}: accuracy {acc:.4f} ({lp.n_iterations_} iterations)")
        print("\nReading: cross edges are MORE numerous (91 vs 63), so the")
        print("binarized graph drags boundary nodes toward the wrong block")
        print("(0.6333). Weighting each within edge 10x heavier tips every")
        print("boundary node's neighbor average toward its own block and")
        print("propagation becomes perfect (1.0000). Edge weights are how")
        print("you tell the algorithm WHICH relationships deserve trust.")
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        bars = ax.bar(df["propagation"], df["accuracy"],
                      color=["tab:blue", "tab:orange"], width=0.5, alpha=0.85)
        ax.axhline(0.5, color="gray", ls=":", lw=1, label="chance level (15/15)")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("accuracy vs true blocks (2 seeds per class)")
        ax.set_title("Exercise 3: weighted vs binarized propagation\n"
                     "same graph; only the edge weights differ")
        for bar, acc in zip(bars, df["accuracy"]):
            ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.03,
                    f"{acc:.4f}", ha="center", fontsize=10)
        ax.legend()
        fig.tight_layout()
        fig.savefig("fig_03_lpa_ex3_weighted.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
        show_figure()
        print("saved fig_03_lpa_ex3_weighted.png")


# ============================================================================
# Optional PyG comparison (guarded - torch is NOT installed here)
# ============================================================================


def compare_with_pyg() -> None:
    """Compare against torch_geometric.nn.LabelPropagation if importable."""
    section("OPTIONAL PYG COMPARISON: torch_geometric.nn.LabelPropagation")
    try:
        from torch_geometric.nn import LabelPropagation  # type: ignore
    except ImportError:
        print("torch_geometric (and torch) are not installed in this "
              "environment; skipping the LabelPropagation comparison.")
        print("Our from-scratch LabelPropagator is the reference "
              "implementation for this module - nothing else is needed.")
        return
    print("LabelPropagation imported:", LabelPropagation)  # pragma: no cover


# ============================================================================
# main() driver + SELF-CHECK
# ============================================================================


def main() -> None:
    t0 = time.perf_counter()
    set_global_seed(42)
    print("=" * 78)
    print("Module 03 - Label Propagation (semi-supervised diffusion)")
    print("Graph-ML Learning Module Series, tier 1 (scratch/classical)")
    print("=" * 78)

    glossary = make_glossary()
    section("GLOSSARY")
    glossary.print_glossary()
    print("\nLookup demo - glossary.lookup('clamping (labeled anchors)').eli5:")
    print(f"  {glossary.lookup('Clamping (labeled anchors)').eli5}")

    lp, clubs = happy_path_karate()
    community_detection_flavor()
    demonstrate_edge_cases()
    eli5_walkthrough()

    section("FIGURES")
    plot_seed_graph()
    plot_convergence(lp)
    plot_predictions(lp, clubs)

    section("EXERCISE SOLUTIONS")
    print("\n--- Exercise 1: seed fraction vs accuracy curve (20 draws) ---")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    ex1.plot(df1)
    print("\n--- Exercise 2: remove the clamping (label smearing) ---")
    df2 = Exercise2Solution().run()
    print(df2.to_string(index=False))
    print("\n--- Exercise 3: weighted propagation ---")
    ex3 = Exercise3Solution()
    df3 = ex3.run()
    ex3.plot(df3)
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
    clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                      for i in sorted(karate.nodes())])
    seeds = np.full(34, -1, dtype=np.int64); seeds[0] = 0; seeds[33] = 1

    Y = lp.scores_
    check(f"soft-score rows sum to 1 (max deviation "
          f"{abs(Y.sum(1) - 1).max():.1e} < 1e-3)",
          float(np.abs(Y.sum(axis=1) - 1).max()) < 1e-3)
    check("clamped rows are bit-identical to their initial one-hots",
          np.array_equal(Y[lp.seed_mask_], np.eye(2)[seeds[lp.seed_mask_]]))
    check(f"converged before max_iter ({lp.n_iterations_} < "
          f"{lp.config.max_iter})", lp.converged_)
    acc = float(np.mean(lp.predict() == clubs))
    check(f"happy-path accuracy is 0.9706 (33/34, measured)", abs(acc - 0.9706) < 1e-3)
    try:
        LabelPropagator(adjacency=A, seed_labels=np.full(34, -1),
                        num_classes=2)
        raised = False
    except ValueError:
        raised = True
    check("zero seed nodes raise ValueError", raised)
    s_one = np.full(34, -1, dtype=np.int64); s_one[0] = 0
    lp_one = LabelPropagator(adjacency=A, seed_labels=s_one, num_classes=2)
    lp_one.propagate()
    check("all seeds in one class -> that class everywhere "
          "(accuracy = 17/34)",
          set(lp_one.predict().tolist()) == {0}
          and abs(float(np.mean(lp_one.predict() == clubs)) - 0.5) < 1e-9)
    big = np.zeros((38, 38))
    big[:34, :34] = A
    big[34:, 34:] = adjacency_from_nx(nx.cycle_graph(4))
    s_big = np.full(38, -1, dtype=np.int64); s_big[0] = 0; s_big[33] = 1
    lp_big = LabelPropagator(adjacency=big, seed_labels=s_big, num_classes=2)
    lp_big.propagate()
    check("labels cannot reach a disconnected component -> rows sum to 0 "
          "and predictions abstain (-1)",
          bool(np.all(lp_big.scores_[34:].sum(axis=1) == 0))
          and bool(np.all(lp_big.predict()[34:] == -1)))
    A0 = np.zeros((3, 3))
    lp0 = LabelPropagator(adjacency=A0, seed_labels=np.array([1, -1, -1]),
                          num_classes=2)
    lp0.propagate()
    check("no-edges graph: seeded node keeps its label, others abstain",
          lp0.predict().tolist() == [1, -1, -1])
    lp_nc = LabelPropagator(
        adjacency=A, seed_labels=seeds, num_classes=2,
        config=LPAConfig(clamp=False, max_iter=200))
    lp_nc.propagate()
    check("no clamping -> all rows smear to (nearly) the same distribution "
          "and one class is predicted everywhere (accuracy 0.5)",
          len(set(lp_nc.predict().tolist())) == 1
          and float((lp_nc.scores_.max(0) - lp_nc.scores_.min(0)).max()) < 1e-3
          and abs(float(np.mean(lp_nc.predict() == clubs)) - 0.5) < 1e-9)
    comm_labels, comm_rounds = async_lpa_communities(A, seed=42)
    sizes = sorted(Counter(comm_labels.tolist()).values(), reverse=True)
    check(f"unsupervised community LPA (order seed 42) finds exactly 3 "
          f"communities, sizes {sizes}",
          len(set(comm_labels.tolist())) == 3 and sizes == [17, 12, 5])
    try:
        LabelPropagator(adjacency=A, seed_labels=seeds, num_classes=2,
                        initial_scores=np.zeros((34, 3)))
        raised = False
    except ValueError:
        raised = True
    check("wrong label-matrix shape raises ValueError", raised)
    try:
        Asy = np.zeros((3, 3)); Asy[0, 1] = 1.0
        LabelPropagator(adjacency=Asy, seed_labels=np.array([0, -1, -1]),
                        num_classes=1)
        raised = False
    except ValueError:
        raised = True
    check("non-symmetric adjacency raises ValueError", raised)
    total_expected = 12
    print(f"\nSELF-CHECK PASSED ({n_checks}/{total_expected})")
    assert n_checks == total_expected, "self-check count mismatch"

    elapsed = time.perf_counter() - t0
    print(f"\nTotal runtime: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
