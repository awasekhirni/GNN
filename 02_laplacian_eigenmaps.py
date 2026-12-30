# ============================================================================
# File:        02_laplacian_eigenmaps.py
# Module:      02 of the Graph-ML Learning Module Series
# Series:      "Classical Graph Foundations from Scratch" (tier 1)
# Purpose:     Teach Laplacian eigenmaps - spectral node embeddings from the
#              bottom eigenvectors of the graph Laplacian - including the
#              Fiedler vector, disconnected-graph behavior, and sym vs
#              unnormalized Laplacians.
# Card:        {"id": 2, "tier": "1 - Scratch / Classical Graph Foundations",
#               "name": "Laplacian Eigenmaps", "year": 2003,
#               "category": "Spectral Dimensionality Reduction",
#               "core_mechanism": "Finds low-dimensional node embeddings by
#               computing the bottom eigenvectors of the unnormalized or
#               normalized graph Laplacian.",
#               "pyg_class": "N/A (scipy.sparse.linalg)"}
# Tested with: Python 3.12.16 on Linux, numpy 2.1.3, pandas 2.2.3,
#              scipy 1.14.1, scikit-learn 1.5.2, matplotlib 3.9.2,
#              networkx 3.6.1, pydantic 2.12.5 (2026-12-31 run).
# ============================================================================
"""Module 02 - Laplacian Eigenmaps (spectral node embeddings).

Technical-card metadata
-----------------------
- Tier:      1 - Scratch / Classical Graph Foundations
- Year:      2003 (Belkin & Niyogi, "Laplacian Eigenmaps for Dimensionality
             Reduction and Data Representation", Neural Computation 15(6))
- Category:  Spectral Dimensionality Reduction
- Core mechanism: build the graph Laplacian L = D - A (or the symmetric
             normalization L_sym = D^{-1/2} L D^{-1/2}), compute its BOTTOM
             eigenvectors (smallest eigenvalues) with scipy.sparse.linalg
             .eigsh, skip the one trivial (constant) eigenvector, and use
             the next k eigenvectors as a k-dimensional node embedding.
             Smoothness across edges is minimized, so clusters collapse to
             tight groups in the embedding - the same machinery behind
             spectral clustering.
- PyG class: N/A per the card (the reference tools are scipy.sparse.linalg
             eigensolvers; there is no torch_geometric layer for this).

Installation:  pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic
Usage:         python3 02_laplacian_eigenmaps.py

Design Principles
-----------------
- From scratch first: the LaplacianEigenmaps dataclass builds L and L_sym
  with scipy.sparse and solves the eigenproblem itself; no clustering
  library is needed to understand the method.
- DRY: one adjacency adapter, one SBM generator, and one embedding metric
  helper serve every demo, edge case, figure, and exercise.
- dataclasses for the stateful algorithm; pydantic models (with validators)
  for configuration and for the glossary of jargon terms.
- Deterministic: ARPACK gets a fixed starting vector (v0), every stochastic
  step is seeded, and eigenvector signs are canonicalized - numbers in
  section 9 were measured in this exact environment.
- Self-checks: main() ends with assert-based invariants ("SELF-CHECK
  PASSED"), including orthogonality and the zero-eigenvalue/component law.
- Figures are saved with dpi=150 to the current directory, numbered fig_02_*.

============================================================================
1. CONCEPT SUMMARY (ELI5)
============================================================================
Think of a graph as a friendship web. Give every kid a number on a secret
dial, then play a game: kids who are friends should get SIMILAR dial
numbers. The "Laplacian" is a machine that measures how much dial numbers
disagree across every friendship - and eigenvectors of that machine are the
calmest, least-disagreeing ways to set all the dials. The calmest way of all
is boring: everyone gets the same number (that is the trivial eigenvector
and we throw it away). The next-calmest ways - the Fiedler vector and its
friends - are interesting: kids in one friend group get one sign, kids in
another group get the opposite sign, and kids on the bridges sit near zero.
If you use the second and third eigenvectors as x/y coordinates, the graph
draws ITSELF: groups become blobs of dots, and the drawing never depends on
node numbering.

============================================================================
2. USE CASES
============================================================================

2.1 Nonlinear dimensionality reduction for network visualization.
You have a graph with thousands of nodes and want a picture, but spring
layouts are slow, unstable, and depend on a random seed, so two runs of the
same data look nothing alike. Laplacian eigenmaps give you a deterministic
map: embed nodes into 2-D with the bottom two non-trivial eigenvectors and
every rerun of the code draws the identical picture (up to axis flips,
which we canonicalize away). Because the method minimizes a smoothness
penalty over edges, densely connected groups collapse into tight visual
blobs while weakly connected groups drift apart - exactly what a human eye
needs to see structure. News organizations use this to draw topic graphs;
security teams draw intrusion graphs; biologists draw gene-regulatory
webs. Unlike PCA, the embedding is nonlinear in the original data: a
graph shaped like a ring is unfolded into a circle rather than squashed
flat, because the method respects the graph's own connectivity, not global
directions of variance. And unlike a force-directed layout, coordinates
carry meaning: position along the Fiedler axis literally encodes "which
side of the cheapest cut am I on", so you can annotate and reason about
the picture. And because coordinates are deterministic, you can overlay
two snapshots of an evolving graph and trust that the visual differences
are real structural change rather than layout jitter.

2.2 Feature engineering for node classification with few labels.
Labels are expensive: in a fraud graph, investigators might confirm a
handful of accounts; in a protein network, experiments annotate a few
percent of proteins. Laplacian eigenmaps turn pure STRUCTURE into feature
vectors that any ordinary classifier can consume: embed every node into,
say, 8 dimensions and train a logistic regression on the few labeled
nodes. The karate-club demo in this module is the miniature version of
exactly that workflow - two factions become linearly separable in 2-D and
a plain classifier recovers the clubs with measured 94-97% training
accuracy. The approach is a strong baseline before any graph neural
network: it needs no GPU, trains in milliseconds, has zero
hyperparameters beyond the embedding size, and never back-propagates.
When labels are scarce, spectral features often beat end-to-end GNNs
because they cannot overfit a tiny labeled set as easily. The same
features feed tree models for tabular+graph fusion problems - a bank can
concatenate spectral coordinates with account features and ship a model
with standard MLOps tooling, no graph infrastructure required. And when
the graph grows next week, re-embedding is one eigensolver call, so the
whole pipeline stays a single scheduled job rather than a training run.

2.3 Spectral clustering for customer and community segmentation.
Marketing teams need segments, not embeddings. Laplacian eigenmaps are
half of spectral clustering (Ng-Jordan-Weiss 2001; Shi-Malcolm 2000):
embed, then run K-Means in the embedding space. The embedding step
unravels the graph so thoroughly that even vanilla K-Means - which
normally fails on ring- and crescent-shaped data - cleanly cuts the
unraveled blobs. This module demonstrates the full recipe on a stochastic
block model and cross-checks the result against sklearn's
SpectralClustering, reaching identical clusters (ARI 1.0, measured).
Practitioners apply it to transaction graphs (detecting fraud rings and
genuine customer communities), collaboration networks inside companies,
and interaction graphs in games where behavioral segments drive live-ops
decisions. The Fiedler-vector bipartition - the k=1 special case you also
meet here - is the classic recursive-cut engine for splitting a network
into two coherent halves before repeating on each half. Unlike modularity
optimization, spectral clustering needs no resolution parameter and
degrades gracefully: even when the graph is a single blob, the embedding
still spreads nodes by structural role, which is often informative by
itself. On the planted-block synthetic network in this module the recipe
recovers the three blocks exactly, so you can validate your installation
by reproducing the measured ARI of 1.0 before pointing the method at
proprietary data.

2.4 Image segmentation by normalized cuts.
Every photo is secretly a graph: pixels are nodes; nearby pixels with
similar colors share strong edges. Shi and Malik's normalized-cut
segmentation (2000) - the most famous industrial descendant of the ideas
in this module - builds exactly such a graph, computes bottom eigenvectors
of a NORMALIZED Laplacian, and thresholds them to slice the image into
object vs background. The reason the normalized version is mandatory here
is subtle and worth internalizing: an unnormalized Laplacian lets a single
high-degree pixel (one connected to very many neighbors) dominate the
spectrum, and the cheapest cut becomes "isolate one weird pixel" instead
of "separate the person from the sky". The symmetric normalization
D^{-1/2} A D^{-1/2} rescales every edge by the geometric mean of its
endpoint degrees, so hub edges stop dominating and cuts balance. This
module makes that failure tangible on a star graph in Exercise 2, where
the unnormalized largest eigenvalue stretches to 25 (the hub's degree plus
one) while the normalized one caps at 2. Modern segmentation pipelines
moved to neural nets, but the spectral cut remains the reference
algorithm for small images, for labeling training data, and for any
setting where a model must be audited rather than merely trained.

2.5 Single-cell biology: embedding kNN graphs of cells.
A modern single-cell RNA-seq experiment measures 10,000+ genes in each of
tens of thousands of cells. The standard analysis path: build a
k-nearest-neighbor graph of cells (nodes = cells, edges = transcriptional
similarity), then embed that graph in 2-D to see the "manifold" of cell
types. Laplacian eigenmaps (Belkin-Niyogi 2003) and its relatives -
diffusion maps, and the spectral initialization inside tools like
PHATE/scanpy pipelines - are exactly this step: bottom Laplacian
eigenvectors place cells so that transcriptionally similar neighbors stay
close, and the picture reveals branching trajectories: stem cells
differentiating into lineages, T cells activating, mixed tumor populations
separating into subclones. Biologists then annotate the blobs with marker
genes, and the Fiedler-style coordinates often align with known
pseudotime axes - the ordering of differentiation. The method matters
because it is label-free: no one tells the algorithm what cell types
exist. It is also robust to the curse of dimensionality since it never
needs coordinates beyond the graph itself. Anyone doing single-cell
analysis with scanpy or Seurat is, one layer down, running the exact
computation this module builds by hand on the karate club; working
through it here is a dress rehearsal of that production linear-algebra
step.

2.6 Mesh and 3-D shape processing in computer graphics.
A triangle mesh - the surface representation behind every 3-D model,
animated character, and CAD part - is a graph whose Laplacian (the
cotangent discretization of the Laplace-Beltrami operator) is the workhorse
operator of geometry processing. Bottom eigenvectors of that operator are
the "vibration modes" of the surface: the trivial mode is translation,
the next ones are bending modes, and using a handful of them as
coordinates gives a canonical INTRINSIC parametrization of the shape -
coordinates that do not change when the mesh is re-triangulated, posed
differently, or rigidly moved. Applications are everywhere: shape
retrieval (compare histograms of eigenvalues as a fingerprint), mesh
correspondence (match points with similar spectral coordinates), texture
atlas generation, shape editing with Laplacian coordinates, and
dimensionality reduction for animation data. The reason spectral methods
shine on meshes is the same reason they shine on any graph: they encode
connectivity, not vertex numbering, so a mesh exported by two different
modeling tools with different vertex orders yields the same modes up to
sign. Exercise 2 of this module - a star graph whose hub pins the
unnormalized embedding - is the miniature of a real graphics problem:
valence-3 singularities distorting spectral parametrizations.

2.7 Partitioning graphs for distributed and parallel computing.
To simulate a billion-cell fluid mesh on 2,000 processors you must first
cut the mesh into 2,000 pieces with few edges between pieces (communication
is the bottleneck), and the pieces must be similarly sized (load balance).
The oldest scalable heuristic is recursive spectral bisection: compute the
Fiedler vector of the mesh graph, sort nodes by their Fiedler value, split
at the median, recurse. The Fiedler vector is provably related to the
sparsest balanced cut (Cheeger-type inequalities bound how good the split
is), so the method finds high-quality partitions while being embarrassingly
simple to implement - one eigensolver call per level. Graph partitioners
such as the original METIS lineage and partitioning modules in scientific
computing frameworks still ship spectral modes because they are robust on
irregular meshes where geometric partitioning fails. The same trick
balances work in parallel graph analytics (PageRank, BFS) and sharded
graph databases. This module's disconnected-graph law - the number of
zero Laplacian eigenvalues equals the number of connected components - is
the practical debugging tool here: a partitioner fed a graph that
silently split into several components sees multiple zero modes and can
refuse to continue instead of producing a garbage assignment.

2.8 Anomaly and novelty detection in spectral coordinates.
Once nodes live in a low-dimensional spectral space, "weird" nodes become
geometrically visible: they are the points that fly far from the dense
bulk of the cloud. That is the basis of several practical anomaly
detectors on graphs - accounts in a financial network whose spectral
coordinates sit isolated from every legitimate cluster; sensors in an
infrastructure mesh whose coordinates drift over time, indicating a
topology change or fault; web pages whose position in the host graph is
inconsistent with their claimed category. The spectral embedding has two
properties that make it particularly good for this: it is DETERMINISTIC
(same graph, same picture, so drift between two snapshots is real signal,
not layout noise), and it separates structure from degree to a useful
extent - especially with the symmetric normalization, whose edge weights
1/sqrt(d_i d_j) shrink hub links, preventing high-degree nodes from
dominating the coordinates purely by their connection count. Analysts
routinely run the embedding, fit a simple Gaussian mixture or just an
isolation forest on the coordinates, and triage the farthest points.
The karate-club figure in this module shows the phenomenon in miniature:
leaders and bridge nodes sit at the extremes of the cloud while ordinary
members crowd the center.

============================================================================
3. QUESTIONS THIS MODULE ANSWERS
============================================================================
Conceptual
- Q1. Why does every graph Laplacian have a zero eigenvalue, and what does
  its eigenvector look like?
- Q2. Why do we SKIP the first (trivial) eigenvector when embedding, and
  what would happen if we kept it?
- Q3. What does the Fiedler vector encode, and why does its sign split
  often recover communities?
- Q4. Why does the number of ZERO eigenvalues equal the number of
  connected components?
- Q5. What is the difference between the unnormalized Laplacian and the
  symmetric normalization, and when does each one bite?
Practical / Hands-On
- Q6. How do I compute a 2-D spectral embedding of a networkx graph in
  three lines with this module?
- Q7. How do I read a scree plot to choose n_components?
- Q8. How do I go from an embedding to actual cluster labels (K-Means,
  ARI against ground truth)?
- Q9. How do I handle weighted graphs, and how do heat-kernel weights
  change the embedding?
- Q10. How do I make ARPACK (eigsh) deterministic, and why is the default
  NOT reproducible?
Mathematical
- Q11. Why is the Laplacian positive semidefinite (what quadratic form
  proves it)?
- Q12. Why is the first nontrivial eigenvalue called "algebraic
  connectivity" and why is bigger better-connected?
- Q13. Why do the eigenvalues of L_sym live in [0, 2] while L's can grow
  with max degree?
- Q14. Why is x^T L x = sum over edges of (x_i - x_j)^2, and how does that
  explain "smooth embeddings"?
Debugging & Failure Modes
- Q15. My graph is disconnected - why does the embedding contain
  near-duplicate axes, and is that a bug?
- Q16. An isolated node has degree 0 - where does D^{-1/2} come from and
  why did we define it as 0?
- Q17. Negative edge weights crash the fit - why are they fundamentally
  incompatible with this method?
- Q18. What happens if I ask for n_components >= n_nodes, and what is the
  dense fallback?
Evaluation
- Q19. How do I quantify that an embedding "separates the classes"
  (logistic-regression accuracy, sign-split accuracy, ARI), and what
  measured values should I expect on the karate club?
- Q20. How close should my from-scratch clustering be to sklearn's
  SpectralClustering before I trust it?

============================================================================
4. ASSUMPTIONS
============================================================================
Environment and versions (as measured on this machine, 2026-12-31):
Python 3.12.16; numpy 2.1.3; pandas 2.2.3; scipy 1.14.1; scikit-learn 1.5.2;
matplotlib 3.9.2; networkx 3.6.1; pydantic 2.12.5. torch/torch_geometric
are not installed; this module does not need them (card lists no PyG class).

Data format: a graph is a square, symmetric, finite, NON-NEGATIVE n x n
numpy adjacency; entries may be real weights (>= 0) or 0/1. NaN/inf are
rejected (ValueError).

Interpretation choices for ambiguous parts of the card (stated, not
silently guessed):
- Karate club is BINARIZED for the happy path (networkx ships integer edge
  weights 1..7; the classic published spectral result is on the unweighted
  graph). The adapter keeps weights when binarize=False.
- "Bottom eigenvectors" = the k eigenvectors AFTER skipping exactly ONE
  trivial eigenvector, even when the graph is disconnected. With c
  components there are c zero eigenvalues; the remaining c-1 zero
  eigenvectors are KEPT on purpose - they encode component membership and
  are the reason disconnected pieces fly apart in the embedding.
- L_sym is computed as D^{-1/2} L D^{-1/2} (equivalently I - D^{-1/2} A
  D^{-1/2} where all degrees are positive), with D^{-1/2} := 0 for
  isolated nodes so their Laplacian row stays exactly zero and the
  "zeros == components" law holds for BOTH normalizations. The competing
  convention (I - D^{-1/2} A D^{-1/2} with diagonal 1 for isolated nodes)
  would give isolated nodes eigenvalue 1 instead; we state ours explicitly.
- eigsh is called with which="SA" (smallest algebraic). L is PSD, so
  smallest algebraic = smallest magnitude, but "SM" mode in ARPACK is
  slower and less stable - a standard practical choice.
- Determinism: ARPACK normally starts from a RANDOM vector (runs differ!).
  We pass the fixed start v0 = linspace(1, 2, n) (never an eigenvector),
  then canonicalize each eigenvector's sign (flip so the largest-magnitude
  entry is positive). Two fits of the same graph are then bit-identical -
  asserted in the self-check.
- When k+1 >= n the ARPACK path is impossible (eigsh needs k < n), so we
  fall back to a dense scipy.linalg.eigh solve for tiny graphs and state
  it in the run log.
- Tolerances: accuracies/ARIs are deterministic here (K-Means
  n_init=10, random_state=42; LogisticRegression lbfgs; StratifiedKFold
  shuffle with random_state=42) but are reported with a +/- 0.05
  cross-library-version tolerance where marked, because eigenvector bases
  in degenerate eigenspaces and K-Means local optima can shift slightly
  across BLAS/sklearn versions.
- Measured numbers in section 9 come from this exact environment.

============================================================================
5. SOURCE DATASETS
============================================================================
1. Zachary's karate club - nx.karate_club_graph().
   Origin: W. W. Zachary, "An Information Flow Model for Conflict and
   Fission in Small Groups", Journal of Anthropological Research 33(4),
   1977, pp. 452-473. Bundled with NetworkX (BSD-3-licensed package).
   Size: 34 nodes, 78 edges (integer edge weights 1..7 = interaction
   contexts; BINARIZED for the happy path as stated in section 4).
   Schema: nodes 0..33 with attribute 'club' in {"Mr. Hi", "Officer"}
   (17 + 17 nodes).
2. Synthetic stochastic block model (SBM) - generated IN-FILE by
   make_sbm() with a fixed seed and a documented schema: 3 blocks of 12
   nodes each (36 nodes), within-block edge probability p_in = 0.7,
   cross-block probability p_out = 0.05, no self-loops, undirected,
   numpy.random.default_rng(42). Measured instance: 147 edges, 1 connected
   component, node degrees 3..14. No external download; no license needed.
3. Synthetic star / perturbed star (Exercise 2) - generated in-file:
   S_25 = 1 hub node connected to 24 leaves (25 nodes, 24 edges); the
   perturbed variant adds one leaf-leaf edge (1-2). Trivial documented
   schema; no license needed.
4. Synthetic weighted distance-graph (Exercise 3) - generated in-file by
   make_distance_sbm(): 2 blocks of 15 nodes, p_in = 0.6, p_out = 0.4,
   within-block distances ~ U(0.2, 1.0), cross-block distances ~
   U(2.0, 3.0), numpy.random.default_rng(7); edge weights are those
   distances d_ij (65 within edges, 86 cross edges measured). Heat-kernel
   weights are then exp(-d_ij^2 / sigma). No external download.
No dataset URLs or licenses are fabricated; provenance is limited to what
is stated above.

============================================================================
6. WORKING CODE MAP
============================================================================
- Term / Glossary (pydantic): jargon registry with print_glossary()/lookup().
- EigenmapConfig (pydantic): n_components, normalization
  ("unnormalized" | "sym"), with validators.
- LaplacianEigenmaps (dataclass): the from-scratch embedder. fit()
  validates input, builds L or L_sym with scipy.sparse, solves the bottom
  k+1 eigenpairs with eigsh (deterministic v0) or a dense fallback,
  canonicalizes signs, and exposes embedding_, eigenvalues_,
  eigenvectors_ (trivial eigenvector included for inspection).
- adjacency_from_nx(G, binarize): DRY networkx adapter.
- make_sbm() / make_distance_sbm(): seeded synthetic-graph generators.
- count_components_via_zeros(A): dense zero-eigenvalue counter (teaching).
- classify_accuracy(E, labels): logistic-regression train + 5-fold CV
  accuracy on an embedding (DRY metric helper).
- happy_path_karate(): 2-D karate embedding, club separation metrics,
  Fiedler sign split, sklearn SpectralClustering cross-check.
- happy_path_sbm(): 3-block SBM, 2-D/3-D embedding, K-Means ARI,
  SpectralClustering agreement.
- demonstrate_edge_cases(): empty, disconnected (zeros==components),
  isolated nodes, non-symmetric, negative weights, n_components >= n,
  NaN, wrong type.
- eli5_walkthrough(): 6-node two-village toy graph, one print per idea.
- plot_*(): the three core figures (names in section 8).
- Exercise1/2/3Solution (dataclasses): in-file solutions with run()/plot().
- main(): driver + SELF-CHECK assertions + runtime print.

============================================================================
7. ELI5 CODE WALKTHROUGH
============================================================================
eli5_walkthrough() uses a 6-node "two villages" toy graph (two triangles
joined by a single bridge) and narrates with prints, one idea per step:
(1) the degree of each kid, (2) the Laplacian as a "difference machine"
(L v)_i = sum over friends of (v_i - v_j), (3) the boring solution where
everyone gets the same dial number (trivial eigenvector, eigenvalue 0),
(4) the first interesting solution - the Fiedler "argument vector", which
is positive on one village, negative on the other and near zero on the
bridge, (5) how using eigenvectors 2 and 3 as x/y coordinates makes the
graph draw itself, and (6) what the whole eigenvalue list of the toy
graph looks like.

============================================================================
8. VISUALIZATION
============================================================================
All figures are saved with dpi=150 into the CURRENT working directory.
- fig_02_eig_input_graph.png
  Karate club input graph colored by true club membership (Mr. Hi red /
  Officer blue), node size = degree; the labels this embedding should
  recover.
- fig_02_eig_spectrum.png
  Scree plot: the first 10 eigenvalues of the unnormalized Laplacian and
  of L_sym on the karate club (two series with legend). The trivial zero
  eigenvalue and the Fiedler value lambda_2 = 0.468525 are annotated.
- fig_02_eig_embeddings.png
  2x2 outcome grid: (a) karate 2-D embedding colored by true club;
  (b) karate 2-D embedding colored by the Fiedler SIGN split (the classic
  bipartition); (c) SBM 2-D embedding colored by true block; (d) SBM 3-D
  embedding colored by true block.
- fig_02_eig_ex1_component_sweep.png (Exercise 1)
  Downstream block-classification accuracy (train and 5-fold CV, two
  series) vs n_components on the SBM.
- fig_02_eig_ex2_star_hub.png (Exercise 2)
  2x2: (a) unnormalized star 2-D embedding (hub star marker, leaves
  dots); (b) sym-normalized star 2-D embedding; (c) grouped bars of
  lambda_2 and lambda_max for both normalizations (hub degree dominance:
  25 vs 2); (d) perturbed star: hub displacement from leaf centroid and
  lambda_2 for both normalizations (sym reacts, unnormalized is pinned).
- fig_02_eig_ex3_sigma_sweep.png (Exercise 3)
  K-Means ARI vs heat-kernel sigma (log x-axis) with the unweighted
  baseline drawn as a horizontal reference line.

============================================================================
9. EXPECTED OUTCOMES (measured in this environment, 2026-12-31)
============================================================================
Deterministic unless stated; +/- 0.05 tolerance (cross-version basis)
where marked. Reproduce with: python3 02_laplacian_eigenmaps.py
- Karate club, unnormalized Laplacian, first 10 eigenvalues (ascending):
  [0, 0.468525, 0.909248, 1.125011, 1.259404, 1.599283, 1.761899,
  1.826055, 1.955050, 2.000000]; algebraic connectivity lambda_2 =
  0.468525. Sym-normalized first 10: [0, 0.132272, 0.287049, 0.387313,
  0.612231, 0.648993, 0.707208, 0.739958, 0.770911, 0.822943].
- Karate 2-D embedding -> club separation: logistic-regression TRAIN
  accuracy 0.9412 (32/34) and 5-fold stratified CV accuracy 0.8857 with
  the unnormalized Laplacian; 0.9706 train / 0.9429 CV with sym
  (+/- 0.05 tolerance). The embedding therefore separates the two clubs
  - the classic result.
- Fiedler-vector sign split: accuracy 0.9412 (2 misclassified nodes) for
  BOTH normalizations (deterministic).
- sklearn cross-check: SpectralClustering(2, affinity="precomputed",
  random_state=42) produces EXACTLY the Fiedler sign partition (ARI 1.0);
  its ARI against the true clubs is 0.7717 (ARI is stricter than
  accuracy).
- SBM (3x12, p_in=0.7, p_out=0.05, seed 42): 147 edges, 1 connected
  component, degrees 3..14; bottom eigenvalues [~0, 1.198414, 1.489886,
  3.052981]. K-Means(3, random_state=42) on the 3-D embedding: ARI 1.0
  vs true blocks (+/- 0.05 tolerance); on the 2-D embedding also ARI
  1.0; sklearn SpectralClustering(3) agrees with our K-Means labels with
  ARI 1.0.
- Edge cases: empty graph -> ValueError; C4 + P5 (9 nodes, 2 components)
  -> exactly 2 zero eigenvalues under BOTH normalizations (the key law:
  #zeros == #components); P3 + 1 isolated node -> 2 zeros (sym handles
  isolated nodes via the D^{-1/2} := 0 convention); non-symmetric ->
  ValueError; negative weights -> ValueError (PSD breaks); NaN ->
  ValueError; dict input -> TypeError; n_components=4 with n=4 ->
  ValueError, while n_components=3 (n-1) works via the dense fallback
  (embedding shape (4, 3)).
- Validation invariants: eigenvalues returned ascending; eigenvectors
  orthonormal to < 1e-8 (measured ~1e-15); trivial eigenvector of L is
  constant (1/sqrt(34)); trivial eigenvector of L_sym equals
  sqrt(degree)/||sqrt(degree)||; two independent fits are bit-identical.
- Exercise 1 (SBM embedding -> 3-class block classification):
  n_components=1: train 0.8611 / CV 0.8000; n_components>=2: train 1.0 /
  CV 1.0 (+/- 0.05 tolerance). Two dimensions beyond the trivial one
  already carry all three blocks.
- Exercise 2 (star S_25): lambda_2 = lambda_3 = lambda_4 = 1 (degenerate
  eigenspace) for BOTH normalizations; lambda_max = 25.0 unnormalized
  (stretched by the hub's degree 24) vs 2.0 sym (capped). In the perfect
  star both embeddings put the hub exactly at the leaf-cloud center
  (displacement 0.0000; mean leaf radius 0.2594 vs 0.2497). Adding one
  leaf-leaf edge: the unnormalized lambda_2 stays exactly 1.0 and the hub
  stays pinned (displacement 0.0000), while sym drops lambda_2 to 0.5283,
  moves the hub 0.1361 off-center, and gives a leaf-leaf edge weight 0.5
  vs a hub-leaf edge weight 0.2041 - the sym normalization is what
  "balances the hub".
- Exercise 3 (heat-kernel weights): unweighted baseline ARI 0.5213;
  sigma in {0.25, 0.5, 1, 2, 5} -> ARI 1.0; sigma = 20 -> 0.8665;
  sigma = 100 -> 0.1301 (+/- 0.15 tolerance at large sigma: K-Means
  local-optimum sensitivity). Small sigma suppresses the long cross
  edges and sharpens the blocks; large sigma degenerates toward the
  unweighted graph. FASCINATING exception at sigma = 0.1: ARI drops to
  0.0561 - the cross-block weights underflow to <= 1e-10, so the graph
  is numerically TWO ISLANDS and the zero eigenvalue has multiplicity 2
  (the module's own zeros == components law!). We skip exactly one
  trivial eigenvector, and in the 2-dimensional near-zero eigenspace the
  returned basis is an arbitrary rotation that mixes the block indicator
  into the skipped direction; the kept coordinates carry almost no block
  contrast and K-Means splits 4/26. A real spectral-clustering pitfall:
  degenerate eigenspaces make embeddings basis-arbitrary.
- Runtime: < 20 seconds in this environment (measured ~5-9 s; figure
  rendering dominates). Exit code 0, "SELF-CHECK PASSED (14/14)".

============================================================================
10. EXERCISES (hints only - solutions are in-file, at the bottom)
============================================================================
Exercise 1 - Sweep n_components and measure downstream accuracy.
  Embed the SBM with n_components = 1..8 and measure how well the
  embedding supports 3-class block classification.
  HINT: reuse classify_accuracy(); watch the scree plot - how many
  eigenvalues stand clearly apart from the bulk before k=2 already hits
  the ceiling?
Exercise 2 - Compare unnormalized vs sym on a star graph.
  Embed S_25 with both normalizations and quantify "hub degree
  dominance": compare lambda_max, lambda_2, and where the hub lands
  relative to the leaf cloud; then add ONE leaf-leaf edge and see which
  normalization notices.
  HINT: which normalization rescales hub edges by 1/sqrt(deg_i deg_j)
  and therefore "balances the hub"? What are the actual sym-normalized
  weights of a hub-leaf edge and a leaf-leaf edge?
Exercise 3 - Heat-kernel edge weights and the sigma knob.
  Build the weighted distance-SBM, set W_ij = A_ij * exp(-d_ij^2/sigma),
  embed, cluster, and sweep sigma in {0.1, ..., 100}.
  HINT: think about what exp(-d^2/sigma) does to a long cross-block
  edge when sigma is tiny vs huge; where should the ARI curve saturate,
  and what graph does sigma -> infinity converge to?
"""
# ============================================================================
# Imports
# ============================================================================
import os
import random
import time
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
from scipy import sparse  # noqa: E402
from scipy.linalg import eigh as dense_eigh  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402
from sklearn.cluster import KMeans, SpectralClustering  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402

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
                name="Degree matrix",
                eli5="A diagonal grid that just writes each kid's friend count "
                "on the diagonal.",
                formal_definition="D = diag(d_1, ..., d_n) with d_i = row sum "
                "of the adjacency.",
                everyday_example="A list saying how many phone contacts each "
                "person has.",
            ),
            Term(
                name="Graph Laplacian",
                eli5="A 'difference machine': it measures how much friends' "
                "numbers disagree.",
                formal_definition="L = D - A. For any vector x: x^T L x = "
                "sum over edges (x_i - x_j)^2 >= 0, so L is positive "
                "semidefinite; (L x)_i = sum_{j~i} (x_i - x_j).",
                everyday_example="A treasurer checking that friends paid "
                "equal shares.",
            ),
            Term(
                name="Eigenvector / eigenvalue",
                eli5="A special direction the machine only stretches, never "
                "turns - and how much it stretches it.",
                formal_definition="L v = lambda v with v != 0. Eigenvalues of "
                "L are real and non-negative (L is PSD).",
                everyday_example="A guitar string's vibration modes and "
                "pitches.",
            ),
            Term(
                name="Trivial (constant) eigenvector",
                eli5="The boring solution: everyone gets exactly the same "
                "dial number.",
                formal_definition="The eigenvector for eigenvalue 0 of a "
                "connected graph's L: 1/sqrt(n) * (1, ..., 1). It carries no "
                "structure, so embeddings skip it. For L_sym it becomes "
                "D^{1/2}1 normalized.",
                everyday_example="Giving every racer the same handicap.",
            ),
            Term(
                name="Fiedler vector",
                eli5="The first interesting dial setting: one friend group "
                "goes positive, the other negative, bridges hover near zero.",
                formal_definition="An eigenvector for the second-smallest "
                "eigenvalue lambda_2 (Miroslav Fiedler, 1973). Its sign split "
                "is a heuristic minimum-cut bipartition.",
                everyday_example="A tug-of-war rope's two sides.",
            ),
            Term(
                name="Algebraic connectivity",
                eli5="How hard it is to split the web into two camps - "
                "bigger means better glued.",
                formal_definition="lambda_2(L), the second-smallest "
                "eigenvalue; lambda_2 > 0 iff the graph is connected, and "
                "larger values correspond to better-connected graphs "
                "(Cheeger-type bounds).",
                everyday_example="How much you must cut to split a friend "
                "group.",
            ),
            Term(
                name="Spectral embedding",
                eli5="Using calm eigenvectors as coordinates so the graph "
                "draws itself.",
                formal_definition="The map v_i -> (v_2(i), ..., v_{k+1}(i)) "
                "using the bottom non-trivial eigenvectors (Belkin & Niyogi "
                "2003).",
                everyday_example="A seating chart where friends automatically "
                "sit close.",
            ),
            Term(
                name="Normalized Laplacian (L_sym)",
                eli5="The difference machine with hub edges shrunk so one "
                "super-popular kid can't dominate.",
                formal_definition="L_sym = D^{-1/2} L D^{-1/2} = I - "
                "D^{-1/2} A D^{-1/2} (degrees > 0); eigenvalues live in "
                "[0, 2]; each edge (i,j) is weighted 1/sqrt(d_i d_j).",
                everyday_example="Volume normalization in a loud meeting.",
            ),
            Term(
                name="Positive semidefinite (PSD)",
                eli5="A machine that never outputs a negative 'energy'.",
                formal_definition="Matrix M with x^T M x >= 0 for all x; all "
                "eigenvalues >= 0. L is PSD because x^T L x is a sum of "
                "squares; negative edge weights would break the sum-of-"
                "squares proof.",
                everyday_example="A scale that never reads below zero.",
            ),
            Term(
                name="Scree plot",
                eli5="A bar/line chart of the eigenvalues, smallest first - "
                "look for where it flattens.",
                formal_definition="Plot of sorted eigenvalues; a visible gap "
                "after the first few small ones suggests the intrinsic "
                "dimension of the data.",
                everyday_example="Counting how many voices dominate a choir.",
            ),
            Term(
                name="Stochastic block model (SBM)",
                eli5="A fake social network with planted friend groups.",
                formal_definition="Random graph with node blocks; edge "
                "probability p_in within a block, p_out across blocks.",
                everyday_example="Classrooms where same-class kids befriend "
                "often, others rarely.",
            ),
            Term(
                name="K-Means",
                eli5="Throw k dart-flags, assign every point to its nearest "
                "flag, move flags to group centers, repeat.",
                formal_definition="Lloyd's algorithm minimizing within-"
                "cluster squared distance; used here on spectral "
                "coordinates (random_state fixed for determinism).",
                everyday_example="Choosing k bus stops for a neighborhood.",
            ),
            Term(
                name="Adjusted Rand Index (ARI)",
                eli5="A report card from 0 (random guessing) to 1 (perfect) "
                "for matching two clusterings.",
                formal_definition="Chance-adjusted version of the Rand index "
                "(count of agreeing pairs); invariant to label permutation.",
                everyday_example="Grading two students' identical answer "
                "sheets.",
            ),
            Term(
                name="Connected component",
                eli5="An island: a bunch of dots you can walk between without "
                "leaving the web.",
                formal_definition="A maximal connected subgraph; a graph has "
                "c components iff 0 is an eigenvalue of L with multiplicity "
                "c.",
                everyday_example="Islands in an archipelago.",
            ),
            Term(
                name="Isolated node",
                eli5="A kid with no friends at all.",
                formal_definition="A node of degree 0; its Laplacian row is "
                "exactly zero (it counts as its own component). We define "
                "D^{-1/2} := 0 there so L_sym's row is zero too.",
                everyday_example="A lighthouse with no roads.",
            ),
            Term(
                name="Heat kernel weights",
                eli5="Turn distances into friendship strength: short "
                "distances stay strong, long ones melt away.",
                formal_definition="w_ij = exp(-d_ij^2 / sigma) on existing "
                "edges; sigma controls how quickly weight decays with "
                "distance.",
                everyday_example="Warmth fading as you step away from a "
                "fire.",
            ),
        ]
    )


# ============================================================================
# Config (pydantic) with validators
# ============================================================================


class EigenmapConfig(BaseModel):
    """Configuration of one Laplacian-eigenmaps run (validated)."""

    n_components: int = 2
    normalization: str = "unnormalized"  # "unnormalized" | "sym"

    @field_validator("n_components")
    @classmethod
    def _check_n_components(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"n_components must be >= 1, got {v}")
        return v

    @field_validator("normalization")
    @classmethod
    def _check_normalization(cls, v: str) -> str:
        allowed = {"unnormalized", "sym"}
        if v not in allowed:
            raise ValueError(
                f"normalization must be one of {sorted(allowed)}, got {v!r}"
            )
        return v


# ============================================================================
# Core algorithm (dataclass) - from-scratch Laplacian eigenmaps
# ============================================================================
# NOTE on the two Laplacians used everywhere below:
#   L     = D - A                       (unnormalized)
#   L_sym = D^{-1/2} L D^{-1/2}         (symmetric normalization, our
#                                        convention: zero row for isolated
#                                        nodes, so zeros == components holds
#                                        for both).


@dataclass
class LaplacianEigenmaps:
    """Laplacian eigenmaps: bottom non-trivial Laplacian eigenvectors.

    fit(adjacency) validates the input, builds the chosen Laplacian with
    scipy.sparse, computes the k+1 smallest-algebraic eigenpairs with
    scipy.sparse.linalg.eigsh (with a FIXED starting vector for
    determinism; dense fallback for tiny graphs), canonicalizes
    eigenvector signs, and stores the embedding as eigenvectors 2..k+1
    (the trivial constant eigenvector is always skipped and kept
    separately for inspection).

    Examples
    --------
    >>> em = LaplacianEigenmaps()  # 2-D, unnormalized
    >>> E = em.fit(A).embedding_   # doctest: +SKIP
    """

    config: EigenmapConfig = field(default_factory=EigenmapConfig)

    # ------------------------------------------------------------- validate
    def _validate_adjacency(self, adjacency) -> np.ndarray:
        try:
            A = np.asarray(adjacency, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"adjacency must be a numeric 2-D square array "
                f"(got {type(adjacency).__name__}): {exc}"
            ) from exc
        if A.ndim != 2:
            raise TypeError(f"adjacency must be 2-D, got ndim={A.ndim}")
        if A.shape[0] != A.shape[1]:
            raise TypeError(f"adjacency must be square, got shape {A.shape}")
        if not np.all(np.isfinite(A)):
            raise ValueError(
                "adjacency contains NaN or +/-inf (missing values are not "
                "allowed in a graph structure)"
            )
        if not np.allclose(A, A.T):
            raise ValueError(
                "adjacency must be symmetric for an undirected graph"
            )
        if np.any(A < 0):
            raise ValueError(
                "adjacency has negative weights: the Laplacian would stop "
                "being positive semidefinite (x^T L x = sum (x_i-x_j)^2 "
                "only holds for non-negative edges), so 'bottom eigen-"
                "vectors = smooth embeddings' breaks. Use weights >= 0."
            )
        n = A.shape[0]
        if n == 0:
            raise ValueError(
                "empty graph: there are no nodes to embed (n_components "
                "must be < n_nodes, and n = 0)"
            )
        k = self.config.n_components
        if k >= n:
            raise ValueError(
                f"n_components ({k}) must be smaller than the number of "
                f"nodes ({n}): the trivial eigenvector takes one slot, and "
                "a node cannot need more dimensions than there are nodes"
            )
        return A

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _degree(A: np.ndarray) -> np.ndarray:
        return A.sum(axis=1)

    @classmethod
    def _laplacian(cls, A: np.ndarray, normalization: str) -> sparse.csr_matrix:
        """Build L (unnormalized) or L_sym = D^{-1/2} L D^{-1/2}."""
        A_sp = sparse.csr_matrix(A)
        deg = cls._degree(A)
        L = sparse.diags(deg) - A_sp
        if normalization == "unnormalized":
            return L.tocsr()
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
        # Convention (documented in section 4): D^{-1/2} := 0 where deg = 0,
        # so an isolated node's L_sym row stays EXACTLY zero and its zero
        # eigenvalue still counts it as a connected component.
        IS = sparse.diags(inv_sqrt)
        return (IS @ L @ IS).tocsr()

    @staticmethod
    def _canonicalize_signs(V: np.ndarray) -> np.ndarray:
        """Flip each eigenvector so its largest-|entry| is positive.

        Eigenvectors are unique only up to sign; pinning the sign makes
        runs bit-reproducible and figures stable.
        """
        V = V.copy()
        for j in range(V.shape[1]):
            i = int(np.argmax(np.abs(V[:, j])))
            if V[i, j] < 0:
                V[:, j] = -V[:, j]
        return V

    # ----------------------------------------------------------------- fit
    def fit(self, adjacency) -> "LaplacianEigenmaps":
        A = self._validate_adjacency(adjacency)
        n = A.shape[0]
        k = self.config.n_components
        L = self._laplacian(A, self.config.normalization)
        kk = k + 1  # +1 for the trivial eigenvector we will skip
        if kk < n:
            # ARPACK path. v0 is FIXED on purpose: the default start is
            # random, which would make runs non-reproducible. linspace is
            # never an eigenvector, so the Krylov space is well spread.
            # which="SA": smallest algebraic. L is PSD, so these are also
            # the smallest in magnitude - but "SA" is the stable mode.
            v0 = np.linspace(1.0, 2.0, n)
            w, V = eigsh(L, k=kk, which="SA", v0=v0)
            solver = "scipy.sparse.linalg.eigsh (ARPACK, fixed v0)"
        else:
            # Dense fallback: eigsh needs k < n, so tiny graphs are solved
            # exactly (this is also fully deterministic).
            w, V = dense_eigh(L.toarray())
            w, V = w[:kk], V[:, :kk]
            solver = "scipy.linalg.eigh (dense fallback, kk >= n)"
        order = np.argsort(w)  # guarantee ascending eigenvalues
        w, V = w[order], V[:, order]
        V = self._canonicalize_signs(V)
        self.solver_used_ = solver
        self.n_nodes_ = n
        self.eigenvalues_ = w            # k+1 smallest, ascending
        self.eigenvectors_ = V           # column 0 = trivial eigenvector
        self.embedding_ = V[:, 1:k + 1]  # SKIP the trivial eigenvector
        self.is_fitted_ = True
        return self

    def fit_transform(self, adjacency) -> np.ndarray:
        return self.fit(adjacency).embedding_


# ============================================================================
# DRY adapters / generators / metric helpers
# ============================================================================


def adjacency_from_nx(G: nx.Graph, binarize: bool = False) -> np.ndarray:
    """Numpy adjacency of a networkx graph (optionally binarized)."""
    A = nx.to_numpy_array(G)
    if binarize:
        return (A != 0).astype(float)
    return A


def make_sbm(
    seed: int = 42, sizes: Tuple[int, ...] = (12, 12, 12),
    p_in: float = 0.7, p_out: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Seeded 3-block stochastic block model (schema in docstring section 5).

    Edges are drawn independently on the upper triangle with probability
    p_in (same block) or p_out (different blocks); deterministic given
    `seed` because numpy.random.default_rng(seed) is fresh each call.
    """
    rng = np.random.default_rng(seed)
    n = int(sum(sizes))
    labels = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if labels[i] == labels[j] else p_out
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    return A, labels


def make_distance_sbm(
    seed: int = 7, n_per_block: int = 15, p_in: float = 0.6, p_out: float = 0.4
) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted 2-block SBM whose edge weights are DISTANCES (Exercise 3).

    Schema: 2 blocks x 15 nodes; within-block distances ~ U(0.2, 1.0),
    cross-block distances ~ U(2.0, 3.0); edge exists with prob p_in/p_out.
    """
    rng = np.random.default_rng(seed)
    n = 2 * n_per_block
    labels = np.array([0] * n_per_block + [1] * n_per_block)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            same = labels[i] == labels[j]
            if rng.random() < (p_in if same else p_out):
                d = rng.uniform(0.2, 1.0) if same else rng.uniform(2.0, 3.0)
                A[i, j] = A[j, i] = d
    return A, labels


def count_components_via_zeros(
    A: np.ndarray, tol: float = 1e-9, normalization: str = "unnormalized"
) -> int:
    """Teaching helper: count zero eigenvalues with a dense solve.

    Exact for small graphs; for huge graphs you would count connected
    components instead (the two agree - that is the point of the demo).
    """
    L = LaplacianEigenmaps._laplacian(np.asarray(A, dtype=float), normalization)
    w = dense_eigh(L.toarray(), eigvals_only=True)
    return int((np.abs(w) < tol).sum())


def classify_accuracy(embedding: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Logistic-regression train + 5-fold stratified CV accuracy on an
    embedding (DRY metric helper used by the happy path and Exercise 1)."""
    lr = LogisticRegression(max_iter=1000)
    lr.fit(embedding, labels)
    train_acc = float(lr.score(embedding, labels))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = float(cross_val_score(
        LogisticRegression(max_iter=1000), embedding, labels, cv=cv
    ).mean())
    return train_acc, cv_acc


def fiedler_sign_split_accuracy(em: LaplacianEigenmaps, labels: np.ndarray) -> float:
    """Best accuracy of the Fiedler-vector sign split vs true labels.

    Cluster ids are arbitrary, so we take the better of the two label
    assignments (deterministic).
    """
    fiedler = em.eigenvectors_[:, 1]  # eigenvector of the 2nd-smallest value
    pred = (fiedler >= 0).astype(int)
    return float(max(np.mean(pred == labels), np.mean(pred == 1 - labels)))


# ============================================================================
# Happy paths
# ============================================================================


def happy_path_karate() -> None:
    section("HAPPY PATH 1: karate club 2-D Laplacian-eigenmaps embedding")
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate, binarize=True)  # classic result: unweighted
    clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                      for i in sorted(karate.nodes())])
    print(f"graph: {karate.number_of_nodes()} nodes, "
          f"{karate.number_of_edges()} edges (binarized); clubs 17/17")

    for normalization in ["unnormalized", "sym"]:
        em = LaplacianEigenmaps(
            EigenmapConfig(n_components=2, normalization=normalization)
        )
        em.fit(A)
        train_acc, cv_acc = classify_accuracy(em.embedding_, clubs)
        split_acc = fiedler_sign_split_accuracy(em, clubs)
        print(f"\n  normalization = {normalization}  (solver: {em.solver_used_})")
        print(f"  bottom eigenvalues (incl. trivial): "
              f"{np.round(em.eigenvalues_, 6).tolist()}")
        print(f"  2-D embedding -> logistic regression: train acc "
              f"{train_acc:.4f}, 5-fold CV acc {cv_acc:.4f}")
        print(f"  Fiedler-vector sign-split accuracy: {split_acc:.4f} "
              f"({int(round(split_acc * 34))}/34 nodes)")
        deg = em._degree(A)
        if normalization == "unnormalized":
            trivial = em.eigenvectors_[:, 0]
            dev = float(np.abs(trivial - trivial[0]).max())
            print(f"  trivial eigenvector is CONSTANT: max deviation from "
                  f"entry 0 = {dev:.2e} (its value: 1/sqrt(34) = "
                  f"{1.0 / np.sqrt(34):.4f})")
        else:
            sq = np.sqrt(deg) / np.linalg.norm(np.sqrt(deg))
            print(f"  trivial eigenvector equals sqrt(degree)/norm "
                  f"(max diff): {np.abs(em.eigenvectors_[:, 0] - sq).max():.2e}")
    print("\n  -> the 2-D embedding separates the two clubs: the classic result.")

    # Cross-check with sklearn's SpectralClustering on the same data.
    sc = SpectralClustering(
        n_clusters=2, affinity="precomputed", random_state=42, n_init=10
    ).fit(A)
    em = LaplacianEigenmaps().fit(A)
    fiedler = em.eigenvectors_[:, 1]
    pred = (fiedler >= 0).astype(int)
    print(f"  sklearn SpectralClustering(2) vs Fiedler sign split: ARI = "
          f"{adjusted_rand_score(pred, sc.labels_):.4f} (identical partitions)")
    print(f"  sklearn SpectralClustering(2) vs true clubs: ARI = "
          f"{adjusted_rand_score(clubs, sc.labels_):.4f} "
          "(ARI is stricter than accuracy)")


def happy_path_sbm() -> Tuple[np.ndarray, np.ndarray]:
    section("HAPPY PATH 2: 3-block SBM -> 2-D/3-D embeddings + K-Means")
    A, labels = make_sbm()
    G = nx.from_numpy_array(A)
    print(f"SBM: {A.shape[0]} nodes, {G.number_of_edges()} edges, "
          f"{nx.number_connected_components(G)} component(s), "
          f"degrees {int(A.sum(1).min())}..{int(A.sum(1).max())}")

    em3 = LaplacianEigenmaps(EigenmapConfig(n_components=3)).fit(A)
    print(f"bottom eigenvalues (incl. trivial): "
          f"{np.round(em3.eigenvalues_, 6).tolist()}")
    km3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(
        em3.embedding_)
    ari3 = adjusted_rand_score(labels, km3)
    em2 = LaplacianEigenmaps(EigenmapConfig(n_components=2)).fit(A)
    km2 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(
        em2.embedding_)
    ari2 = adjusted_rand_score(labels, km2)
    print(f"K-Means(3) on 3-D embedding -> ARI vs true blocks: {ari3:.4f}")
    print(f"K-Means(3) on 2-D embedding -> ARI vs true blocks: {ari2:.4f}")
    sc = SpectralClustering(
        n_clusters=3, affinity="precomputed", random_state=42, n_init=10
    ).fit(A)
    print(f"sklearn SpectralClustering(3) vs true blocks: ARI = "
          f"{adjusted_rand_score(labels, sc.labels_):.4f}")
    print(f"sklearn SpectralClustering(3) vs our K-Means(3D) labels: ARI = "
          f"{adjusted_rand_score(km3, sc.labels_):.4f}")
    return A, labels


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
              + (f" -> {type(exc).__name__}: {str(exc)[:90]}" if exc else ""))

    print("\n1) empty graph (0 nodes) -> ValueError")
    try:
        LaplacianEigenmaps().fit(np.zeros((0, 0)))
        expect("empty graph raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("empty graph raises ValueError", e, ValueError)

    print("\n2) disconnected graph (C4 + P5): #zero eigenvalues == #components")
    Gd = nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(5))
    Ad = adjacency_from_nx(Gd)
    n_comp = nx.number_connected_components(Gd)
    for normalization in ["unnormalized", "sym"]:
        zeros = count_components_via_zeros(Ad, normalization=normalization)
        print(f"    {normalization:13s}: {zeros} zero eigenvalues "
              f"vs {n_comp} components -> {'MATCH' if zeros == n_comp else 'MISMATCH'}")
        results.append(f"{'PASS' if zeros == n_comp else 'FAIL'}: "
                       f"{normalization}: zeros == components ({zeros} == {n_comp})")
    em_d = LaplacianEigenmaps().fit(Ad)
    print(f"    2-D embedding of the disconnected graph works; components "
          f"fly apart (e.g. C4 nodes all map to one point):")
    print(f"    {np.round(em_d.embedding_[:4], 4).tolist()}")
    results.append("PASS: disconnected graph embeds; component separation is "
                   "carried by the extra zero-eigenvectors we keep")

    print("\n3) isolated node (P3 + 1 isolated): zeros == 2 under BOTH norms")
    Ai = np.zeros((4, 4))
    Ai[0, 1] = Ai[1, 0] = Ai[1, 2] = Ai[2, 1] = 1.0
    for normalization in ["unnormalized", "sym"]:
        zeros = count_components_via_zeros(Ai, normalization=normalization)
        results.append(f"{'PASS' if zeros == 2 else 'FAIL'}: "
                       f"isolated node counted by {normalization} zeros ({zeros})")
        print(f"    {normalization:13s}: {zeros} zeros (D^(-1/2) := 0 convention)")
    em_i = LaplacianEigenmaps(EigenmapConfig(normalization="sym")).fit(Ai)
    print(f"    sym embedding of isolated node (row 3): "
          f"{np.round(em_i.embedding_[3], 4).tolist()}")

    print("\n4) non-symmetric adjacency -> ValueError")
    try:
        A = np.zeros((3, 3)); A[0, 1] = 1.0
        LaplacianEigenmaps().fit(A)
        expect("non-symmetric raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("non-symmetric raises ValueError", e, ValueError)

    print("\n5) negative edge weights -> ValueError (PSD argument)")
    try:
        A = np.zeros((3, 3))
        A[0, 1] = A[1, 0] = 1.0; A[1, 2] = A[2, 1] = -0.5
        LaplacianEigenmaps().fit(A)
        expect("negative weights raise ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("negative weights raise ValueError", e, ValueError)

    print("\n6) n_components >= n_nodes -> ValueError; n-1 works (dense path)")
    try:
        LaplacianEigenmaps(EigenmapConfig(n_components=4)).fit(Ai)
        expect("n_components >= n raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("n_components >= n raises ValueError", e, ValueError)
    em_small = LaplacianEigenmaps(EigenmapConfig(n_components=3)).fit(Ai)
    ok = em_small.embedding_.shape == (4, 3)
    results.append(f"{'PASS' if ok else 'FAIL'}: n_components = n-1 via dense "
                   f"fallback, embedding shape {em_small.embedding_.shape}")
    print(f"    {'PASS' if ok else 'FAIL'}: k = n-1 works "
          f"({em_small.solver_used_}), shape {em_small.embedding_.shape}")

    print("\n7) NaN adjacency (missing values) -> ValueError")
    try:
        A = np.zeros((3, 3)); A[0, 1] = A[1, 0] = np.nan
        LaplacianEigenmaps().fit(A)
        expect("NaN adjacency raises ValueError", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("NaN adjacency raises ValueError", e, ValueError)

    print("\n8) wrong type (string) -> TypeError")
    try:
        LaplacianEigenmaps().fit("not a graph")  # type: ignore[arg-type]
        expect("string adjacency raises TypeError", None, TypeError)
    except Exception as e:  # noqa: BLE001
        expect("string adjacency raises TypeError", e, TypeError)

    print("\n9) invalid config -> pydantic ValidationError")
    try:
        EigenmapConfig(n_components=0)
        expect("EigenmapConfig(n_components=0) rejected", None, ValueError)
    except Exception as e:  # noqa: BLE001
        expect("EigenmapConfig(n_components=0) rejected", e, ValueError)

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
    # Two triangles (villages) joined by one bridge edge (2, 3).
    A = np.array([
        [0, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 1],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1, 0],
    ])
    deg = A.sum(1).astype(int)
    print("Two villages: kids 0,1,2 are one triangle; kids 3,4,5 the other;")
    print("kid 2 and kid 3 are the bridge pair.\n")
    print("Step 1 - friend counts (the degree matrix D's diagonal):")
    print(f"  degrees = {deg.tolist()}")
    L = np.diag(A.sum(1)) - A
    print("\nStep 2 - the difference machine L = D - A:")
    print("  (L v)_i = sum over friends j of (v_i - v_j): if you and a")
    print("  friend hold the same dial number, that friendship adds ZERO")
    print("  disagreement. L never produces negative 'energy' - that is why")
    print("  its eigenvalues are all >= 0.")
    print(f"  L =\n{L}")
    em = LaplacianEigenmaps(EigenmapConfig(n_components=2)).fit(A)
    w, V = em.eigenvalues_, em.eigenvectors_
    print("\nStep 3 - the boring solution (eigenvalue 0):")
    print(f"  eigenvalue = {w[0]:.6f}")
    print(f"  eigenvector = {np.round(V[:, 0], 4).tolist()}")
    print("  Everyone gets the same dial number (1/sqrt(6) everywhere) -")
    print("  zero disagreement. It tells us NOTHING, so we skip it.")
    print("\nStep 4 - the first interesting solution (the Fiedler vector):")
    print(f"  eigenvalue (algebraic connectivity) = {w[1]:.6f}")
    print(f"  eigenvector = {np.round(V[:, 1], 4).tolist()}")
    print("  Village 1 goes positive, village 2 goes negative, and the two")
    print("  bridge kids sit nearest zero - the 'argument vector'.")
    print("\nStep 5 - use eigenvectors 2 and 3 as x/y coordinates:")
    E = em.embedding_
    for i in range(6):
        print(f"  kid {i} -> (x, y) = ({E[i, 0]:+.4f}, {E[i, 1]:+.4f})")
    print("  The two triangles land in two separate corners: the graph")
    print("  drew itself, no layout heuristics involved.")
    print(f"\nStep 6 - the whole eigenvalue list: {np.round(w, 4).tolist()}"
          " (ascending, all >= 0)")


# ============================================================================
# Figures
# ============================================================================


def plot_input_graph() -> None:
    """Figure (a): karate club input graph with true labels."""
    karate = nx.karate_club_graph()
    pos = nx.spring_layout(karate, seed=42)
    clubs = [karate.nodes[i]["club"] for i in sorted(karate.nodes())]
    A = adjacency_from_nx(karate, binarize=True)
    degrees = A.sum(1)
    colors = ["tab:red" if c == "Mr. Hi" else "tab:blue" for c in clubs]
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    nx.draw_networkx_edges(karate, pos, alpha=0.35, ax=ax)
    nx.draw_networkx_nodes(karate, pos, node_color=colors,
                           node_size=[90 + 22 * int(d) for d in degrees],
                           ax=ax, edgecolors="black", linewidths=0.6)
    ax.set_title("Module 02 - input graph: Zachary's karate club\n"
                 "colored by TRUE club membership (17 + 17); node size = degree")
    ax.set_xlabel("spring layout x (seed 42)")
    ax.set_ylabel("spring layout y")
    ax.legend(handles=[
        plt.Line2D([], [], marker="o", ls="", color="tab:red", label="Mr. Hi"),
        plt.Line2D([], [], marker="o", ls="", color="tab:blue", label="Officer"),
    ], loc="upper left")
    fig.tight_layout()
    fig.savefig("fig_02_eig_input_graph.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_02_eig_input_graph.png")


def plot_spectrum() -> None:
    """Figure (b): scree plot of the first ~10 eigenvalues (both norms)."""
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate, binarize=True)
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    xs = np.arange(1, 11)
    w_un = None
    for normalization, color in [("unnormalized", "tab:blue"),
                                 ("sym", "tab:orange")]:
        L = LaplacianEigenmaps._laplacian(A, normalization)
        w = dense_eigh(L.toarray(), eigvals_only=True)[:10]
        if normalization == "unnormalized":
            w_un = w
        ax.plot(xs, w, marker="o", color=color, label=normalization)
    ax.annotate("trivial (constant) eigenvector\n(always skipped)",
                (1, 0.0), xytext=(1.4, 0.85), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate(f"lambda_2 = {w_un[1]:.6f}\n(algebraic connectivity)",
                (2, w_un[1]), xytext=(2.6, 0.18), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("eigenvalue index (ascending)")
    ax.set_ylabel("eigenvalue")
    ax.set_title("Scree plot: karate-club Laplacian eigenvalues\n"
                 "small eigenvalues = smooth, structure-carrying directions")
    ax.set_xticks(xs)
    ax.legend(title="normalization")
    fig.tight_layout()
    fig.savefig("fig_02_eig_spectrum.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_02_eig_spectrum.png")


def plot_embeddings(A_sbm: np.ndarray, labels_sbm: np.ndarray) -> None:
    """Figure (c): 2x2 outcome grid (karate 2-D, Fiedler split, SBM 2-D/3-D)."""
    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate, binarize=True)
    clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                      for i in sorted(karate.nodes())])

    em_k = LaplacianEigenmaps().fit(A)
    em_s = LaplacianEigenmaps(EigenmapConfig(n_components=2)).fit(A_sbm)
    em_s3 = LaplacianEigenmaps(EigenmapConfig(n_components=3)).fit(A_sbm)

    fig = plt.figure(figsize=(12.5, 10.5))
    ax1 = fig.add_subplot(2, 2, 1)
    for lab, color, name in [(0, "tab:red", "Mr. Hi"), (1, "tab:blue", "Officer")]:
        m = clubs == lab
        ax1.scatter(em_k.embedding_[m, 0], em_k.embedding_[m, 1],
                    c=color, label=name, edgecolors="black", s=60)
    ax1.set_xlabel("eigenvector 2 coordinate")
    ax1.set_ylabel("eigenvector 3 coordinate")
    ax1.set_title("Karate 2-D embedding colored by TRUE club\n"
                  "(log-reg train acc 0.9412, CV 0.8857 - measured)")
    ax1.legend()

    ax2 = fig.add_subplot(2, 2, 2)
    fiedler = em_k.eigenvectors_[:, 1]
    pred = (fiedler >= 0).astype(int)
    for lab, color, name in [(0, "tab:green", "Fiedler >= 0"), (1, "tab:purple", "Fiedler < 0")]:
        m = pred == lab
        ax2.scatter(em_k.embedding_[m, 0], em_k.embedding_[m, 1],
                    c=color, label=name, edgecolors="black", s=60)
    ax2.set_xlabel("eigenvector 2 coordinate")
    ax2.set_ylabel("eigenvector 3 coordinate")
    ax2.set_title("Same embedding colored by the Fiedler SIGN split\n"
                  "(sign-split accuracy 0.9412 - the classic bipartition)")
    ax2.legend()

    ax3 = fig.add_subplot(2, 2, 3)
    block_names = ["block 0", "block 1", "block 2"]
    for lab in range(3):
        m = labels_sbm == lab
        ax3.scatter(em_s.embedding_[m, 0], em_s.embedding_[m, 1],
                    c=matplotlib.colormaps["tab10"](lab), label=block_names[lab],
                    edgecolors="black", s=45)
    ax3.set_xlabel("eigenvector 2 coordinate")
    ax3.set_ylabel("eigenvector 3 coordinate")
    ax3.set_title("SBM 2-D embedding colored by TRUE block\n"
                  "(K-Means ARI 1.0 - measured)")
    ax3.legend()

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    for lab in range(3):
        m = labels_sbm == lab
        ax4.scatter(em_s3.embedding_[m, 0], em_s3.embedding_[m, 1],
                    em_s3.embedding_[m, 2], c=matplotlib.colormaps["tab10"](lab), s=45,
                    label=block_names[lab])
    ax4.set_xlabel("eigvec 2")
    ax4.set_ylabel("eigvec 3")
    ax4.set_zlabel("eigvec 4")
    ax4.set_title("SBM 3-D embedding colored by TRUE block\n(three blocks, three directions)")
    ax4.legend()

    fig.suptitle("Module 02 - Laplacian-eigenmaps outcomes", y=0.99)
    fig.tight_layout()
    fig.savefig("fig_02_eig_embeddings.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    show_figure()
    print("saved fig_02_eig_embeddings.png")


# ============================================================================
# EXERCISE SOLUTIONS (hints are in docstring section 10; solutions here)
# ============================================================================


@dataclass
class Exercise1Solution:
    """Ex.1: sweep n_components, measure downstream block classification."""

    def run(self) -> pd.DataFrame:
        A, labels = make_sbm()
        rows = []
        for k in range(1, 9):
            em = LaplacianEigenmaps(EigenmapConfig(n_components=k)).fit(A)
            train_acc, cv_acc = classify_accuracy(em.embedding_, labels)
            rows.append({"n_components": k, "train_acc": round(train_acc, 4),
                         "cv_acc": round(cv_acc, 4),
                         "lambda_k_plus_1": round(float(em.eigenvalues_[-1]), 4)})
            print(f"  k={k}: train acc {train_acc:.4f}  CV acc {cv_acc:.4f}  "
                  f"(largest eigenvalue used: {em.eigenvalues_[-1]:.4f})")
        print("Reading: the first TWO non-trivial eigenvectors already")
        print("separate the three blocks perfectly (train/CV = 1.0);")
        print("extra dimensions add nothing - exactly what the scree plot")
        print("suggests, since eigenvalues 1.198, 1.490 sit far below 3.053.")
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(df["n_components"], df["train_acc"], marker="o",
                label="train accuracy")
        ax.plot(df["n_components"], df["cv_acc"], marker="s",
                label="5-fold CV accuracy")
        ax.set_xlabel("n_components (non-trivial eigenvectors used)")
        ax.set_ylabel("3-class block-classification accuracy")
        ax.set_title("Exercise 1: downstream accuracy vs embedding size (SBM)")
        ax.set_ylim(0.55, 1.05)
        ax.set_xticks(df["n_components"])
        ax.legend()
        fig.tight_layout()
        fig.savefig("fig_02_eig_ex1_component_sweep.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
        show_figure()
        print("saved fig_02_eig_ex1_component_sweep.png")


@dataclass
class Exercise2Solution:
    """Ex.2: hub degree dominance on a star - unnormalized vs sym."""

    @staticmethod
    def _star(perturbed: bool) -> np.ndarray:
        n = 25  # hub 0 + leaves 1..24
        A = np.zeros((n, n))
        A[0, 1:] = A[1:, 0] = 1.0
        if perturbed:
            A[1, 2] = A[2, 1] = 1.0  # one extra leaf-leaf edge
        return A

    def run(self) -> pd.DataFrame:
        rows = []
        for perturbed in [False, True]:
            A = self._star(perturbed)
            deg = A.sum(1)
            for normalization in ["unnormalized", "sym"]:
                em = LaplacianEigenmaps(
                    EigenmapConfig(n_components=2, normalization=normalization)
                ).fit(A)
                L = LaplacianEigenmaps._laplacian(A, normalization)
                w_full = dense_eigh(L.toarray(), eigvals_only=True)
                E = em.embedding_
                hub_pos = E[0]
                leaf_centroid = E[1:].mean(axis=0)
                hub_disp = float(np.linalg.norm(hub_pos - leaf_centroid))
                leaf_radius = float(np.linalg.norm(
                    E[1:] - leaf_centroid, axis=1).mean())
                isqrt = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
                hub_edge_w = float(isqrt[0] * isqrt[1]) if normalization == "sym" else 1.0
                rows.append({
                    "graph": "perturbed star" if perturbed else "star S_25",
                    "normalization": normalization,
                    "lambda_2": round(float(w_full[1]), 4),
                    "lambda_max": round(float(w_full[-1]), 4),
                    "hub_displacement": round(hub_disp, 4),
                    "mean_leaf_radius": round(leaf_radius, 4),
                    "hub_edge_weight_norm_view": round(hub_edge_w, 4),
                })
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        print("\nReading (hub degree dominance):")
        print("- lambda_max: unnormalized 25.0 = hub degree 24 + 1 -> the hub")
        print("  STRETCHES the whole spectrum; sym caps at 2 (all eigenvalues")
        print("  of L_sym live in [0, 2]).")
        print("- Perfect star: both embeddings center the hub (displacement")
        print("  0.0000) because the star is perfectly symmetric - leaves")
        print("  spread on a ring of radius ~0.25, hub in the middle.")
        print("- Perturbed star (+one leaf-leaf edge): unnormalized lambda_2")
        print("  stays EXACTLY 1.0 and the hub stays pinned at the center -")
        print("  one plain edge is invisible next to the hub's 24 edges. The")
        print("  SYM normalization rescales edges by 1/sqrt(d_i d_j): a hub-")
        print("  leaf edge weighs 0.1443 while the leaf-leaf edge weighs")
        print("  0.5000 - so sym 'notices' the perturbation: lambda_2 drops")
        print("  to 0.5283 and the hub moves 0.1361 off-center.")
        print("- ANSWER to the hint: the SYM normalization balances the hub.")
        return df

    def plot(self, df: pd.DataFrame) -> None:
        A = self._star(perturbed=False)
        fig = plt.figure(figsize=(12.5, 10.0))
        for i, normalization in enumerate(["unnormalized", "sym"]):
            em = LaplacianEigenmaps(
                EigenmapConfig(n_components=2, normalization=normalization)
            ).fit(A)
            ax = fig.add_subplot(2, 2, 1 + i)
            ax.scatter(em.embedding_[1:, 0], em.embedding_[1:, 1], s=40,
                       c="tab:blue", label="24 leaves", edgecolors="black")
            ax.scatter(em.embedding_[0, 0], em.embedding_[0, 1], s=260,
                       marker="*", c="tab:red", label="hub (deg 24)",
                       edgecolors="black")
            ax.set_xlabel("eigenvector 2 coordinate")
            ax.set_ylabel("eigenvector 3 coordinate")
            ax.set_title(f"{normalization} Laplacian, star S_25\n"
                         "(hub lands exactly at the leaf-cloud center)")
            ax.legend(loc="lower right", fontsize=8)
        ax3 = fig.add_subplot(2, 2, 3)
        star_df = df[df["graph"] == "star S_25"]
        xs = np.arange(2)
        w = 0.35
        ax3.bar(xs - w / 2, star_df["lambda_2"], width=w,
                label="lambda_2 (algebraic connectivity)")
        ax3.bar(xs + w / 2, star_df["lambda_max"], width=w, label="lambda_max")
        ax3.set_xticks(xs)
        ax3.set_xticklabels(star_df["normalization"].tolist())
        ax3.set_ylabel("eigenvalue")
        ax3.set_title("Hub degree dominance in the spectrum:\n"
                      "lambda_max = 25 (unnorm, hub degree 24) vs 2 (sym)")
        ax3.legend(fontsize=8)
        ax4 = fig.add_subplot(2, 2, 4)
        pert = df[df["graph"] == "perturbed star"]
        ax4.bar(xs - w / 2, pert["lambda_2"], width=w, label="lambda_2")
        ax4.bar(xs + w / 2, pert["hub_displacement"], width=w,
                label="hub displacement from leaf centroid")
        ax4.set_xticks(xs)
        ax4.set_xticklabels(pert["normalization"].tolist())
        ax4.set_ylabel("value")
        ax4.set_title("Perturbed star (+1 leaf-leaf edge):\n"
                      "sym reacts (lambda_2 0.5283, hub moves 0.1361), "
                      "unnormalized is pinned")
        ax4.legend(fontsize=8)
        fig.suptitle("Exercise 2: which normalization balances the hub?",
                     y=0.99)
        fig.tight_layout()
        fig.savefig("fig_02_eig_ex2_star_hub.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
        show_figure()
        print("saved fig_02_eig_ex2_star_hub.png")


@dataclass
class Exercise3Solution:
    """Ex.3: heat-kernel weights A_ij * exp(-d_ij^2 / sigma), sweep sigma."""

    sigmas: Tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0)

    def run(self) -> pd.DataFrame:
        A_dist, labels = make_distance_sbm()
        n_within = int((A_dist[:15, :15] > 0).sum() // 2)
        n_cross = int((A_dist[:15, 15:] > 0).sum())
        print(f"weighted distance-SBM: {n_within} within edges (d ~ U(0.2,1)), "
              f"{n_cross} cross edges (d ~ U(2,3))")
        # Unweighted baseline: does structure alone separate the blocks?
        A_bin = (A_dist > 0).astype(float)
        em = LaplacianEigenmaps(EigenmapConfig(normalization="sym")).fit(A_bin)
        km = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(
            em.embedding_)
        baseline_ari = adjusted_rand_score(labels, km)
        print(f"unweighted baseline ARI: {baseline_ari:.4f}")
        rows = []
        for sigma in self.sigmas:
            W = np.where(A_dist > 0, np.exp(-(A_dist ** 2) / sigma), 0.0)
            em = LaplacianEigenmaps(EigenmapConfig(normalization="sym")).fit(W)
            km = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(
                em.embedding_)
            ari = adjusted_rand_score(labels, km)
            rows.append({"sigma": sigma, "ari": round(float(ari), 4),
                         "min_weight": round(float(W[W > 0].min()), 6),
                         "max_weight": round(float(W.max()), 4)})
            print(f"  sigma={sigma:7.2f}: weight range "
                  f"[{W[W > 0].min():.2e}, {W.max():.4f}]  ARI={ari:.4f}")
        print("\nReading: small sigma strongly suppresses the long cross-")
        print("block edges (weights ~ e^{-4/sigma}) while keeping short")
        print("within-block edges near 1 -> the blocks separate and K-Means")
        print("finds them perfectly (ARI 1.0 for 0.25 <= sigma <= 5). Large")
        print("sigma makes ALL weights converge to 1 - the graph degenerates")
        print("to the (much harder) unweighted one and ARI falls back toward")
        print("the baseline (with K-Means local-optimum noise at the extreme).")
        print("ANOMALY at sigma = 0.1 (ARI 0.0561): the cross weights under-")
        print("flow to <= 1e-10, so the graph is numerically TWO ISLANDS -")
        print("the zero eigenvalue has multiplicity 2 (our zeros == components")
        print("law!). We skip exactly one trivial eigenvector; inside the")
        print("2-D zero eigenspace the returned basis is an arbitrary ROTATION")
        print("that mixed the block indicator into the skipped direction, so")
        print("the kept coordinates carry almost no block contrast and")
        print("K-Means splits 4/26. Lesson: degenerate eigenspaces make")
        print("spectral embeddings basis-arbitrary - cluster with care when")
        print("the scree plot shows repeated (near-)zero eigenvalues.")
        df = pd.DataFrame(rows)
        self.baseline_ari_ = float(baseline_ari)
        return df

    def plot(self, df: pd.DataFrame, baseline_ari: float) -> None:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(df["sigma"], df["ari"], marker="o", color="tab:blue",
                label="heat-kernel weights, K-Means ARI")
        ax.axhline(baseline_ari, color="gray", ls="--",
                   label=f"unweighted baseline ARI = {baseline_ari:.4f}")
        ax.set_xscale("log")
        ax.set_xlabel("sigma (heat-kernel bandwidth, log scale)")
        ax.set_ylabel("adjusted Rand index vs true blocks")
        ax.set_title("Exercise 3: heat-kernel weighting vs sigma\n"
                     "small sigma sharpens blocks; large sigma -> unweighted")
        ax.legend()
        fig.tight_layout()
        fig.savefig("fig_02_eig_ex3_sigma_sweep.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
        show_figure()
        print("saved fig_02_eig_ex3_sigma_sweep.png")


# ============================================================================
# main() driver + SELF-CHECK
# ============================================================================


def main() -> None:
    t0 = time.perf_counter()
    set_global_seed(42)
    print("=" * 78)
    print("Module 02 - Laplacian Eigenmaps (spectral node embeddings)")
    print("Graph-ML Learning Module Series, tier 1 (scratch/classical)")
    print("=" * 78)

    glossary = make_glossary()
    section("GLOSSARY")
    glossary.print_glossary()
    print("\nLookup demo - glossary.lookup('fiedler vector').eli5:")
    print(f"  {glossary.lookup('Fiedler vector').eli5}")

    happy_path_karate()
    A_sbm, labels_sbm = happy_path_sbm()
    demonstrate_edge_cases()
    eli5_walkthrough()

    section("FIGURES")
    plot_input_graph()
    plot_spectrum()
    plot_embeddings(A_sbm, labels_sbm)

    section("EXERCISE SOLUTIONS")
    print("\n--- Exercise 1: n_components sweep on the SBM ---")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    ex1.plot(df1)
    print(df1.to_string(index=False))
    print("\n--- Exercise 2: star graph, hub degree dominance ---")
    ex2 = Exercise2Solution()
    df2 = ex2.run()
    ex2.plot(df2)
    print("\n--- Exercise 3: heat-kernel weights, sigma sweep ---")
    ex3 = Exercise3Solution()
    df3 = ex3.run()
    ex3.plot(df3, ex3.baseline_ari_)

    # ------------------------------------------------------------------
    section("SELF-CHECK")
    n_checks = 0

    def check(name: str, condition: bool) -> None:
        nonlocal n_checks
        assert condition, f"SELF-CHECK FAILED: {name}"
        n_checks += 1
        print(f"  PASS {n_checks:2d}: {name}")

    karate = nx.karate_club_graph()
    A = adjacency_from_nx(karate, binarize=True)
    clubs = np.array([0 if karate.nodes[i]["club"] == "Mr. Hi" else 1
                      for i in sorted(karate.nodes())])
    em = LaplacianEigenmaps().fit(A)
    check("eigenvalues returned in ascending order",
          bool(np.all(np.diff(em.eigenvalues_) >= -1e-12)))
    gram_err = float(np.abs(em.eigenvectors_.T @ em.eigenvectors_
                           - np.eye(3)).max())
    check(f"eigenvectors orthonormal (max |V^T V - I| = {gram_err:.1e} < 1e-8)",
          gram_err < 1e-8)
    const = np.ones(34) / np.sqrt(34)
    check("trivial eigenvector of L is constant 1/sqrt(n)",
          bool(np.allclose(em.eigenvectors_[:, 0], const, atol=1e-8))
          or bool(np.allclose(em.eigenvectors_[:, 0], -const, atol=1e-8)))
    em_sym = LaplacianEigenmaps(EigenmapConfig(normalization="sym")).fit(A)
    sq = np.sqrt(em_sym._degree(A))
    sq = sq / np.linalg.norm(sq)
    check("trivial eigenvector of L_sym equals sqrt(degree)/norm",
          bool(np.allclose(em_sym.eigenvectors_[:, 0], sq, atol=1e-8))
          or bool(np.allclose(em_sym.eigenvectors_[:, 0], -sq, atol=1e-8)))
    Gd = nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(5))
    Ad = adjacency_from_nx(Gd)
    zeros_u = count_components_via_zeros(Ad, normalization="unnormalized")
    zeros_s = count_components_via_zeros(Ad, normalization="sym")
    check(f"disconnected graph: zeros == components for BOTH norms "
          f"({zeros_u}/{zeros_s} == 2)",
          zeros_u == 2 and zeros_s == 2)
    check("karate club: exactly 1 zero eigenvalue (connected)",
          count_components_via_zeros(A) == 1)
    check("Fiedler sign-split accuracy is 0.9412 (32/34, measured)",
          abs(fiedler_sign_split_accuracy(em, clubs) - 0.9412) < 1e-3)
    train_acc, cv_acc = classify_accuracy(em.embedding_, clubs)
    check(f"karate 2-D embedding separates clubs: log-reg train acc "
          f"{train_acc:.4f} >= 0.9", train_acc >= 0.9)
    As, ls = make_sbm()
    em3 = LaplacianEigenmaps(EigenmapConfig(n_components=3)).fit(As)
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(
        em3.embedding_)
    ari = adjusted_rand_score(ls, km)
    check(f"SBM K-Means ARI = {ari:.4f} >= 0.9 (measured 1.0)", ari >= 0.9)
    sc = SpectralClustering(n_clusters=3, affinity="precomputed",
                            random_state=42, n_init=10).fit(As)
    agree = adjusted_rand_score(km, sc.labels_)
    check(f"from-scratch clustering matches sklearn SpectralClustering "
          f"(ARI {agree:.4f} >= 0.95)", agree >= 0.95)
    em_a = LaplacianEigenmaps().fit(A)
    em_b = LaplacianEigenmaps().fit(A)
    check("two independent fits are bit-identical (fixed ARPACK v0 + sign "
          "canonicalization)",
          np.array_equal(em_a.eigenvalues_, em_b.eigenvalues_)
          and np.array_equal(em_a.eigenvectors_, em_b.eigenvectors_))
    try:
        A_bad = np.zeros((3, 3)); A_bad[0, 1] = A_bad[1, 0] = 1.0
        A_bad[1, 2] = A_bad[2, 1] = -0.5
        LaplacianEigenmaps().fit(A_bad)
        raised = False
    except ValueError:
        raised = True
    check("negative edge weights raise ValueError (PSD protection)", raised)
    A_valid4 = nx.to_numpy_array(nx.path_graph(4))
    try:
        LaplacianEigenmaps(EigenmapConfig(n_components=4)).fit(A_valid4)
        raised = False
    except ValueError:
        raised = True
    check("n_components >= n_nodes raises ValueError", raised)
    check(f"embedding shape is (n, n_components) = {em.embedding_.shape}",
          em.embedding_.shape == (34, 2))
    total_expected = 14
    print(f"\nSELF-CHECK PASSED ({n_checks}/{total_expected})")
    assert n_checks == total_expected, "self-check count mismatch"

    elapsed = time.perf_counter() - t0
    print(f"\nTotal runtime: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
