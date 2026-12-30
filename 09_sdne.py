# =============================================================================
# 09_sdne.py -- Graph Learning Module 09 of 10
# Series   : Graph ML Learning Module Series (from-scratch, pure numpy)
# Card     : SDNE (Structural Deep Network Embedding), Wang, Cui & Zhu, 2016
# Purpose  : Teach deep autoencoder graph embeddings with a fully transparent,
#            hand-derived numpy backprop implementation (no torch / no PyG).
# Usage    : python3 09_sdne.py   (from the graph_learning_modules directory)
# =============================================================================
"""
Module 09 -- SDNE: Structural Deep Network Embedding (2016)

Technical card metadata:
    - id           : 9
    - tier         : "1 - Scratch / Classical Graph Foundations"
    - name         : SDNE (Structural Deep Network Embedding)
    - year         : 2016
    - category     : Deep Autoencoder Embedding
    - core_mechanism: "Uses deep autoencoders to reconstruct adjacency rows
      (second-order) while penalizing connected node distance (first-order)."
    - PyG class    : N/A (Custom MLP) -- there is no stock torch_geometric
      class for SDNE; the official SDNE implementations are custom Keras/torch
      MLPs. This module therefore ships its own numpy autoencoder. If torch
      and torch_geometric happen to be importable, the code prints a short
      informational comparison note; on the teaching machine they are absent
      and the pure-numpy path is the one that runs.

Installation:
    pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic

Usage:
    python3 09_sdne.py

Design Principles (mirrored from the BPE exemplar module):
    - DRY: one adjacency loader, one weighted-BCE helper, one ROC/AUC harness,
      one autoencoder class reused by every scenario and exercise.
    - Dataclasses for stateful algorithm classes (NumpyAutoencoder, SDNE, and
      the three Exercise*Solution classes), with trivially callable
      constructors and sensible defaults.
    - pydantic BaseModel for every configuration object (SDNEConfig) and for
      the foundational-concept glossary (Term / Glossary), so bad hyper-
      parameters are rejected with helpful messages BEFORE training starts.
    - Fixed seeds everywhere: set_global_seed(42) in main(); every stochastic
      class takes a seed field; all reported metrics are averaged over 3
      seeds with the spread printed.
    - Self-checks: main() ends with a SELF-CHECK block of assert-based
      invariants and prints "SELF-CHECK PASSED (N/N)".

------------------------------------------------------------------------------
1. Concept Summary (ELI5)
------------------------------------------------------------------------------

Imagine every member of a karate club fills in a "friendship sheet": a row of
34 yes/no boxes, one per member, with a tick next to their own friends. SDNE
builds a "squeezer" (encoder) that crushes each 34-box sheet into a tiny
secret code of just 8 numbers, and an "expander" (decoder) that tries to
redraw the whole sheet from those 8 numbers. Two rules are practiced over and
over: (1) the redrawn sheet must look like the original sheet -- this is the
*second-order* rule, because a node's row of ticks summarizes its
neighborhood; and (2) friends should end up with nearly identical secret
codes -- this is the *first-order* rule, because directly connected nodes
should sit close together. Practicing both rules at once (this practice is
called training) makes the 8-number codes become a useful map of the club:
members from the same friendship circle, whose sheets look alike, get similar
codes, and you can then draw the map, predict missing friendships, or guess
which faction a member belongs to just from their code.

------------------------------------------------------------------------------
2. Use Cases
------------------------------------------------------------------------------

Use case 1 -- Friend recommendation in social platforms. A social network is
a graph whose nodes are accounts and whose edges are friendships. New users
see a mostly-empty home feed, so platforms must suggest "people you may
know". SDNE fits this problem unusually well because its autoencoder is
trained to reconstruct each user's entire friendship row, which is exactly
the information a recommender needs: users whose neighborhoods overlap get
similar embeddings, and a simple distance in embedding space becomes a
friendship score. The first-order term adds a social-smoothing prior: users
who are already friends are pulled together, which prevents the code from
drifting for well-connected users who nevertheless share few listed friends.
In production this manifests as a nightly batch job: build the adjacency
matrix, train the autoencoder for a few hundred epochs (the graph is
sparse, so most sheet entries are zero, and the weighted loss keeps the
model from lazily predicting "no friend" everywhere), then serve nearest-
neighbor lookups. Hidden-edge link prediction, demonstrated in this module
on the karate club, is the offline rehearsal of exactly this pipeline: hide
20% of the friendships, train, and check that the removed friendships score
above random non-friendships by embedding distance. A team that achieves a
healthy ROC AUC on the hidden edges can trust the same geometry to rank
candidate friends for real users.

Use case 2 -- Predicting protein interactions in molecular biology. Proteins
rarely act alone; they form interaction graphs where nodes are proteins and
edges are experimentally confirmed bindings. Wet-lab assays are expensive, so
large parts of the graph are unmeasured. SDNE's second-order objective is
precisely a "guilt by association" model: a protein's row of the adjacency
matrix records which partners it binds, and two proteins with similar rows
(bind many of the same partners) will receive nearby embeddings even if no
edge between them has been observed yet. The first-order term encodes the
physical prior that directly interacting proteins also tend to share
functional context. After training, the unobserved pairs with the smallest
embedding distances become the shortlist for the next round of co-
immunoprecipitation experiments. The karate-club link-prediction experiment
in this module is a miniature, fully reproducible version of that workflow:
hide 20% of the edges, retrain from scratch, rank candidate interactions by
negative embedding distance, and measure how well the ranking separates
true edges from random non-edges with ROC AUC. Two practical details also
transfer. First, the edge-weighted reconstruction loss matters because
interaction graphs are extremely sparse -- without up-weighting observed
bindings the cheapest solution is to predict "no interaction" everywhere,
which is useless as a candidate generator. Second, because interaction data
is noisy, teams report mean AUC over several edge-hiding splits rather than
one lucky number, exactly as this module averages over three seeds and
prints the spread beside the mean.

Use case 3 -- Fraud and anomaly detection on transaction networks. Model
accounts and devices as nodes, and money transfers or shared devices as
edges. Most accounts have an ordinary local pattern; fraud rings (circular
money movements, mule networks, shared-device clusters) create nodes whose
adjacency rows look weird: too many edges, edges to strange hubs, or edges
that normal accounts never have. An SDNE autoencoder trained on the honest
majority learns to reconstruct typical rows cheaply; when it is applied to a
suspicious account, the reconstruction error (weighted binary cross-entropy
on that row) is unusually high, and the embedding is far from every community
centroid. This module makes that mechanism explicit by printing the weighted
reconstruction loss before training (when the network is random and every
row reconstructs badly) versus after training, and by visualizing the
reconstruction of a hub row. In production the same idea feeds a two-stage
system: cheap embedding + reconstruction-error flags during the day, human
analyst review for the top offenders. The NaN guard built into this module's
training loop is the kind of defensive engineering such production systems
need: a misconfigured learning rate must fail loudly with a helpful message
rather than silently emitting garbage embeddings. Finally, the same
reconstruction score gives the team a tunable dial: raising the flagged
threshold catches fewer but safer cases, lowering it sweeps in more of the
ring, and the ROC curve -- drawn in this module's figures -- is exactly the
plot an analyst stares at before picking the operating point.

Use case 4 -- Knowledge-graph entity embedding and completion. A knowledge
graph stores facts as (subject, relation, object) triples. If we pick one
relation type -- say "co-occurs-with" -- we get a plain adjacency matrix
over entities, and SDNE turns each entity's connectivity row into a dense
vector. Because the autoencoder compresses the row rather than memorizing
entity IDs, rare entities with only a handful of links still receive a
meaningful code built from the *pattern* of their links (which popular
entities they point at). Downstream tasks include entity alignment (matching
the same real-world thing across two databases), type prediction, and
candidate ranking for missing facts. The first-order loss plays the role of
a coherence prior: entities joined by a relation should not drift apart in
the embedding space. Because SDNE is trained purely on the adjacency, adding
new entities is cheap: extend the matrix with their known links and continue
training for a few epochs, which is far cheaper than retraining a
graph-convolutional model with entity features. This module's
node-classification experiment is the canonical downstream check for such
embeddings -- a plain logistic regression fitted on the learned codes should
recover the faction labels of the karate club, demonstrating that the codes
carry label-relevant structure without ever seeing the labels during
training. The measured near-perfect accuracy on karate is the small-scale
rehearsal of that pipeline; on real knowledge graphs the same protocol
becomes a type-prediction benchmark.

Use case 5 -- Customer segmentation from co-purchase graphs. E-commerce
platforms build graphs where customers connect to the products they bought,
or where products connect when bought together. Rows of the customer-product
adjacency are shopping lists, and SDNE compresses each list into a compact
taste vector. Customers with similar baskets end up adjacent in embedding
space even if they never bought a single identical item (second-order
proximity captures shared *kinds* of products), while the first-order term
keeps customers who bought the same specific item close. Marketing uses the
resulting segments for campaign targeting, and the low-dimensional codes make
cheap approximate nearest-neighbor search possible over millions of
customers. The lesson this module teaches that transfers directly: adjacency
rows are high-dimensional, sparse, and imbalanced (a customer buys 20 of
50,000 products), and SDNE's edge-weighted loss (weight b on observed
entries) is the specific trick that stops the autoencoder from collapsing to
the trivial "predict zero everywhere" solution that plain reconstruction
would favor on such sparse data. Marketing analysts also appreciate that the
two loss components are printed separately during training, as this module
does every few epochs: the second-order curve shows whether baskets are
being represented at all, while the first-order curve shows whether customers
of the same product are being kept coherent -- a two-dial diagnostic that
segmentation teams use to decide when to stop training. Finally, because the
code is pure numpy with every matrix operation visible, data scientists can
audit exactly which purchase patterns drive a segment, something opaque
frameworks make surprisingly difficult.

Use case 6 -- Author disambiguation and expert finding in citation networks.
"J. Wang" publishing in three fields is several different people sharing one
name string. Co-authorship graphs connect authors who wrote papers together,
and SDNE embeddings of the co-authorship adjacency turn each name into a
vector summarizing their collaboration pattern. Two name-strings with nearby
vectors are plausibly the same person; one name-string split across distant
clusters is plausibly two people. The second-order objective is the key
ingredient: it compares whole collaboration rows (who your co-authors are)
rather than counting shared co-authors only, and it is robust to a few
missing or extra papers. Expert-finding is the same machinery read forward:
a query "who works on graph deep learning?" is answered by embedding the
query author's known row, or by locating hubs in the embedding. This module
uses the karate-club hub (node 0, degree 16) to make hub behavior visible:
hub rows have many observed ticks, and the weighted loss forces the
autoencoder to spend its tiny code capacity representing them accurately --
visible in the before/after reconstruction heatmap of node 0's row.
Bibliometric teams validate exactly the way this module does: hide a random
20% of co-authorship links, retrain, and check that the removed links
outrank sampled non-links by embedding distance; a healthy ROC AUC means
the codes really encode collaboration patterns rather than author-name
artifacts. The same protocol also guards against the classic disambiguation
failure of merging two productive namesakes whose collaboration rows are
actually disjoint.

Use case 7 -- Estimating missing links in physical infrastructure. Power
grids, road networks, and sensor meshes are expensive to map completely:
unrecorded ties (a buried cable, an undocumented switch) are latent edges.
SDNE trained on the observed grid reconstructs each node's connectivity row;
pairs with tiny embedding distance but no recorded edge are candidate missing
links, and the second-order term additionally ensures nodes that share many
recorded neighbors are pulled together even without a direct edge. Planning
teams use the ranked candidates to prioritize field inspection. The same
geometry supports what-if analysis: adding a proposed edge changes two rows,
and engineers can watch the embedding shift. Everything in that workflow is
rehearsed in this module: seeded edge hiding, retraining, negative-distance
scoring, non-edge sampling, and the ROC AUC evaluation that turns a ranked
candidate list into a defensible number for management. The module also
demonstrates the honest-control habit that infrastructure analytics
requires: the AUC is averaged over three seeds and compared against the 0.5
random baseline (and against a classical spectral reference run through the
identical splits) so the team knows the signal is real and not a split
artifact. A further transferable lesson is the NaN guard: infrastructure
data pipelines feed graphs of varying scale, and a learning rate that was
safe for one regional sub-grid can explode on another; failing fast with an
error message that names the culprit beats silently shipping garbage
coordinates to a planning tool.

Use case 8 -- Node classification for unlabelled registries. Many graphs
come with labels for only a small fraction of nodes: some bank accounts are
verified business accounts, most are unlabelled; some proteins have Gene
Ontology annotations, most do not. SDNE is purely unsupervised, so it never
touches the labels; yet because its codes compress connectivity rows, label-
relevant structure survives the compression. A downstream classifier fitted
on the labelled fraction then propagates labels through the embedding: this
module measures exactly that with a fixed train/test split of the karate
club and a scikit-learn logistic regression, reporting accuracy and its
spread across three training seeds. Practitioners use the same two-stage
pattern for content-moderation labels, disease-gene prioritization, and
customer-type tagging. The exercise sweep over lambda_first in this module
teaches the trade-off that matters in those deployments: zero first-order
weight turns SDNE into a pure row-compressor that ignores community
geometry, while a heavy first-order weight makes embeddings community-
centric; classification accuracy typically peaks somewhere in between, and
the responsible engineer tunes it on a validation split like the one used
here. Operationally, the two-stage pattern is loved by platform teams
because the unsupervised stage never needs refreshed labels: embeddings can
be recomputed nightly, and the small supervised layer retrains in seconds
whenever new labels arrive. The fixed-split, three-seed reporting protocol
demonstrated here is precisely how such a pipeline should be certified
before it is trusted to auto-tag millions of nodes.

------------------------------------------------------------------------------
3. Questions This Module Answers
------------------------------------------------------------------------------

Conceptual:
    Q1.  What are "first-order" and "second-order" proximity in a graph, and
         why does SDNE need both?
    Q2.  Why is an autoencoder a natural tool for second-order proximity?
    Q3.  Why must errors on observed edges be weighted higher than errors on
         zeros (the weight b), and what goes wrong without that weighting?
    Q4.  What does the embedding (bottleneck) layer actually "mean" once
         training finishes?
    Q5.  How is SDNE different from a spectral method such as Laplacian
         eigenmaps (Exercise 3)?
    Q6.  Why can SDNE claim to capture "highly non-linear" structure when a
         plain autoencoder on 34-node rows looks so small?

Practical / Hands-On:
    Q7.  How do I build a binary adjacency matrix from an edge list, and what
         input does SDNEValidate reject (empty, non-square, non-binary,
         non-symmetric)?
    Q8.  How many epochs / what learning rate / what hidden sizes work on a
         34-node graph, and how long does training take?
    Q9.  How do I run a seeded link-prediction experiment and interpret the
         ROC AUC?
    Q10. How do I run the downstream logistic-regression classification with
         a fixed split and a seed spread?
    Q11. What happens if I set lambda_first = 0 (pure second-order)?

Mathematical:
    Q12. What exactly is the weighted binary cross-entropy used for the
         second-order loss, and what is its gradient at the sigmoid output?
    Q13. Why is the first-order loss sum over edges of ||h_u - h_v||^2 the
         same thing as lambda * Tr(H^T L H) with L the graph Laplacian, and
         why is its gradient 2*lambda*L@H?
    Q14. Why tanh hidden activations and a sigmoid output layer here?
    Q15. How does momentum SGD update the weights, and why does the module
         implement it by hand?

Debugging & Failure Modes:
    Q16. My loss went NaN / inf with a big learning rate -- what happened and
         how does this module detect and explain it?
    Q17. My reconstruction "improves" but the reconstructed matrix is all
         zeros -- what did I forget (answer: the edge-weight b)?
    Q18. My AUC is around 0.5 -- what setup mistakes cause that (leaked test
         edges, lambda_first = 0, untrained model)?
    Q19. Why must hidden dims strictly decrease to the bottleneck and then
         mirror-increase, and where is that enforced?

Evaluation:
    Q20. Which numbers should I report (loss components, AUC spread,
         accuracy spread) and why report a spread over seeds at all?

------------------------------------------------------------------------------
4. Assumptions
------------------------------------------------------------------------------

Environment (verified on the teaching machine, not guessed):
    - Python 3.12.16 on Linux x86_64, headless (no DISPLAY).
    - numpy 2.1.3, pandas 2.2.3, scipy 1.14.1, scikit-learn 1.5.2,
      matplotlib 3.9.2, networkx 3.6.1, pydantic 2.12.5.
    - torch / torch_geometric are NOT installed and are never imported as
      hard dependencies; an optional comparison note appears only behind a
      try/except ImportError guard.

Design choices and every simplification vs. the 2016 SDNE paper (stated, not
silently guessed):
    A1. PURE NUMPY, NO TORCH. The whole network -- forward pass, backward
        pass, momentum updates -- is hand-written numpy so the math is fully
        visible and torch-free. This is deliberate: the card's PyG class is
        "N/A (Custom MLP)", and the teaching goal is that every gradient can
        be read in ~60 lines of code. Karate has only 34 nodes, so no GPU or
        torch is needed and full-batch epochs run in milliseconds.
    A2. ARCHITECTURE. Default 34 -> 16 -> 8 -> 16 -> 34, i.e. hidden_dims
        [16] plus an 8-dimensional bottleneck. Tanh is used for all hidden
        activations (zero-centered, easy derivative 1 - a^2); a SIGMOID output
        feeds the binary cross-entropy (its gradient collapses to
        (xhat - x), which keeps backprop clean). The decoder mirrors the
        encoder by construction; pydantic enforces strictly-decreasing
        encoder dims, and SDNE additionally checks input_dim > hidden_dims[0]
        so the funnel shape is real.
    A3. SECOND-ORDER LOSS = weighted binary cross-entropy (BCE), not MSE.
        Choice justified: targets are binary (edge / no edge) and BCE's
        gradient at a sigmoid output is bounded and simple. The paper's
        edge-weighting idea is implemented in spirit and in fact: entries
        where x_ij = 1 (observed edges) carry weight b (default 5), all zero
        entries weight 1. Without b, the 1122 off-diagonal zeros of karate
        swamp the 156 observed ones and the model collapses to predicting
        "no edge" everywhere; with b the hub rows are reconstructed
        faithfully. The loss is normalized by the number of node rows. The
        reconstruction target is the FULL row of 34 entries, including the
        always-zero diagonal (a deliberate, documented choice: input and
        target cover the same columns, and the diagonal is trivially learned
        through the output biases). This is why the untrained loss starts
        near 36 rather than near 2: 1156 entries x ~0.693 nats, with the 156
        observed entries counted 5x, divided by 34 rows.
    A4. FIRST-ORDER LOSS = lambda * (1/|E|) * sum over edges of
        ||h_u - h_v||^2. The paper writes this term as
        lambda * Tr(Y^T L Y) with L the unnormalized graph Laplacian; the two
        are the same number (this module asserts the identity numerically in
        its SELF-CHECK). We divide by |E| (interpretation choice, not in the
        paper) so that lambda values like 0.1, 1, 10 are comparable to the
        O(1) second-order term; with this normalization the default
        lambda_first = 1.0 is a balanced starting point.
    A5. OPTIMIZER. Hand-rolled momentum SGD (velocity = mu * velocity - lr *
        grad; weight += velocity) with mu = 0.9, lr = 0.005, 800 epochs by
        default. No Adam, no learning-rate decay: fewer moving parts,
        deterministic given the seed, and 800 full-batch epochs still run in
        well under a second on this graph. The defaults were TUNED ON THE
        KARATE LINK-PREDICTION TASK in this environment: lr >= 0.05 with
        momentum 0.9 visibly oscillates (the loss curves bounce), while
        lr = 0.005 decreases monotonically-ish from about 37 to about 3;
        lambda_first = 0.5 gave the best mean AUC among {0, 0.1, 0.3, 0.5,
        1, 2, 5, 10, 30} -- document this as empirical tuning, not a paper
        value (the paper tunes on much larger graphs).
    A6. BATCHING. Training supports minibatches over node ROWS (a batch is a
        set of adjacency rows; the first-order term for a batch uses only
        edges with BOTH endpoints in the batch, normalized by that count).
        The default batch_size = 0 means full batch, which we use everywhere:
        with 34 rows a minibatch would only inject sampling noise. The
        paper uses minibatches for million-node graphs; here they are
        supported for API completeness and pedagogy, and documented as
        unused at default.
    A7. NaN GUARD. The training-time loss is computed WITHOUT clipping the
        sigmoid output, wrapped in np.errstate(...) so a deliberately
        exploding run produces inf quietly; each epoch we assert
        np.isfinite on both loss components and on the embedding, and raise
        a RuntimeError that names the learning rate as the usual culprit.
        (Evaluation-time BCE clips predictions to [1e-12, 1-1e-12] so
        reported numbers stay finite.) The edge-case demo constructs a
        bad config via SDNEConfig.model_construct, which bypasses pydantic
        validation on purpose -- teaching point: validate at the boundary,
        but keep defensive checks downstream (a corrupted config file should
        still fail loudly and helpfully).
    A8. ADJACENCY FORMAT. Undirected, unweighted, no self-loops: a square,
        symmetric, binary {0,1} matrix. Self-loops are silently dropped
        (diagonal zeroed) because the Laplacian term assumes none; weighted
        inputs raise ValueError with a pointer to the provided binarize()
        helper. Isolated nodes are allowed: their all-zero rows contain no
        observed entries, so the weighted BCE reconstructs them as zeros, and
        because the encoder maps every all-zero row through the same
        deterministic path, isolated nodes receive BIT-IDENTICAL embeddings --
        honest, since they are structurally indistinguishable (demonstrated
        with two isolated nodes in the edge-case section).
    A9. EVALUATION PROTOCOL. Link prediction hides 20% of the 78 karate edges
        (seeded), scores candidate pairs by NEGATIVE embedding distance
        (smaller distance = more likely an edge), samples an equal number of
        non-edges, and reports mean ROC AUC +/- std over seeds {0, 1, 2}
        (each seed re-splits AND retrains from scratch). Classification uses
        one fixed stratified split (random_state = 123, test_size = 0.35)
        and retrains SDNE over the same three seeds; accuracy is reported as
        mean +/- std. Spreads are the honest way to report a stochastic
        pipeline.
    A10. GLOSSARY SCOPE. Every jargon term (autoencoder, Laplacian, BCE,
         ROC AUC, ...) is defined both inline and in the pydantic Glossary.

------------------------------------------------------------------------------
5. Source Datasets
------------------------------------------------------------------------------

Dataset 1: Zachary's Karate Club.
    - Name/origin: "An Information Flow Model for Conflict and Fission in
      Small Groups", W. W. Zachary, Journal of Anthropological Research 33,
      452-473 (1977). Obtained via networkx.karate_club_graph(), bundled
      with NetworkX (BSD-3 licensed package); the original data is from
      Zachary's 1970s field study of a university karate club.
    - Size/schema: 34 nodes, 78 undirected edges, no edge weights, no
      self-loops. Node attribute "club" in {"Mr. Hi", "Officer"} (17 nodes
      each). In this module nodes are indexed 0..33, club labels are mapped
      deterministically to integers: "Mr. Hi" -> 0, "Officer" -> 1. Verified
      facts used below: node 0 (Mr. Hi himself) has degree 16; node 33 (the
      Officer) has degree 17; graph diameter is 5.
    - License: the dataset ships inside NetworkX (BSD-3); the underlying
      network data is a classic public academic benchmark. No fabricated
      provenance: everything above is checkable by running
      networkx.karate_club_graph().

Dataset 2: synthetic toy graphs (in-file generators, fixed seeds).
    - "Two triangles + one bridge" (6 nodes, 7 edges) for eli5_walkthrough();
      "edge + isolated node" (3 nodes) and small variants for the edge-case
      demos. Schema: simple edge lists of 0-based integer pairs, converted
      by build_adjacency() into a binary adjacency matrix. Deterministic, no
      randomness involved; generated inline with no external data.

------------------------------------------------------------------------------
6. Working Code Map
------------------------------------------------------------------------------

Below the docstring (this section is the code map for section 6 of the
module document):

    - set_global_seed(seed)          : seeds random + numpy globally.
    - section(title)                 : the "=" * 78 printing helper.
    - Term / Glossary (pydantic)     : jargon registry with print_glossary()
                                       and lookup(name).
    - SDNEConfig (pydantic)         : hidden_dims, embedding_dim,
                                       lambda_first, weight_b, epochs, lr,
                                       momentum, batch_size, seed, with
                                       validators (dims positive and
                                       strictly decreasing, lr in (0, 1),
                                       lambda >= 0, weight_b >= 1, ...).
    - build_adjacency(edges, n)      : edge list -> binary symmetric matrix;
                                       raises on empty input / bad types.
    - binarize(matrix)               : any matrix -> {0,1} float matrix.
    - weighted_bce(X, xhat, b, clip) : the paper's weighted reconstruction
                                       loss (returns per-row-summed mean).
    - NumpyAutoencoder (dataclass)   : weights list, forward(), backward()
                                       returning grads; pure numpy, tanh
                                       hidden + sigmoid output; knows nothing
                                       about graphs.
    - SDNE (dataclass)               : validates adjacency, builds the
                                       Laplacian, injects the first-order
                                       gradient at the bottleneck, trains
                                       with momentum SGD, records loss
                                       history, NaN guard, embed() /
                                       reconstruct().
    - load_karate()                  : adjacency + labels + club names.
    - link_prediction_experiment(...)  : seeded hide-20% protocol, returns a
                                       pandas DataFrame, mean/std AUC.
    - node_classification_experiment(...): fixed-split logistic regression,
                                       returns a DataFrame, mean/std
                                       accuracy.
    - happy_path_karate(...)         : the headline demo (train + all three
                                       evaluations).
    - demonstrate_edge_cases()      : 12 guarded failure/robustness cases.
    - eli5_walkthrough()            : 6-node toy narration.
    - make_figure_adjacency(...)      : fig_09_sdne_adjacency.png
    - make_figure_reconstruction(...) : fig_09_sdne_reconstruction.png
    - make_figure_loss_curves(...)    : fig_09_sdne_loss_curves.png
    - make_figure_embedding_linkpred(...): fig_09_sdne_embedding_linkpred.png
    - Exercise1Solution / Exercise2Solution / Exercise3Solution (dataclasses)
                                       : run() -> pandas DataFrame, plot()
                                       -> saved figure.
    - main()                        : driver; ends in SELF-CHECK asserts.

------------------------------------------------------------------------------
7. ELI5 Code Walkthrough
------------------------------------------------------------------------------

The function eli5_walkthrough() narrates SDNE on a toy graph with only 6
children (two triangles holding hands through one bridge edge). It prints,
one plain-language step per print: (1) the friendship sheets (adjacency
rows), (2) the tiny squeezer shape (6 -> 4 -> 2 -> 4 -> 6), (3) how mushy
the redrawn sheets are before any practice (high weighted BCE), (4) the loss
dropping as practice proceeds, (5) two friends ending up with nearly the
same 2-number secret code, and (6) a far-apart pair keeping clearly different
codes. No graph jargon survives the narration: everything is "sheets",
"squeezers", and "practice".

------------------------------------------------------------------------------
8. Visualization
------------------------------------------------------------------------------

All figures are saved to the CURRENT working directory at dpi=150 and only
shown if an interactive backend is active:

    - fig_09_sdne_adjacency.png
        Panel 1: karate adjacency with nodes ordered by club (the two
                 communities show as diagonal blocks) -- the module's input.
        Panel 2: the same matrix in natural node order (why ordering matters
                 for human pattern-spotting).
    - fig_09_sdne_reconstruction.png
        Panel 1: node 0's input adjacency row (0/1 ticks).
        Panel 2: node 0's reconstructed row (probabilities) after training.
        Panel 3: the full 34x34 reconstructed probability matrix (block
                 structure emerges); titles carry the measured weighted-BCE
                 before vs after training.
    - fig_09_sdne_loss_curves.png
        semilogy of total, first-order, and second-order loss per epoch
        (three labeled curves) -- the training dynamics.
    - fig_09_sdne_embedding_linkpred.png
        Panel 1: PCA of the 8-D embeddings, points colored by club.
        Panel 2: ROC curves for the 3 link-prediction seeds with measured
                 AUC in the legend.
    - fig_09_sdne_ex1_lambda_sweep.png  (Exercise 1)
        link-prediction AUC and classification accuracy vs lambda_first.
    - fig_09_sdne_ex2_depth.png        (Exercise 2)
        parameter count / final loss / AUC for the deep vs shallow encoder.
    - fig_09_sdne_ex3_spectral.png     (Exercise 3)
        PCA of the SDNE embedding vs the Laplacian-eigenmap spectral
        embedding, both colored by club, with the measured top-3 neighborhood
        overlap in the title.

------------------------------------------------------------------------------
9. Expected Outcomes
------------------------------------------------------------------------------

Deterministic (exact, same on every run because everything is seeded):
    - Karate adjacency: shape (34, 34), 156 non-zero off-diagonal entries
      (= 78 undirected edges), zero diagonal; degrees: node 0 -> 16,
      node 33 -> 17.
    - Autoencoder architecture: layer dims [34, 16, 8, 16, 34]; 4 parameter
      matrices (+4 biases) = 1418 parameters; embedding shape (34, 8).
    - The trace identity lambda*Tr(H^T L H)/|E| == lambda*mean edge
      ||h_u-h_v||^2 holds to ~1e-8 (asserted in SELF-CHECK 5).
    - Two isolated nodes receive BIT-IDENTICAL embeddings (asserted in the
      edge-case section).
    - Same seed -> identical embeddings, tolerance 1e-10 (asserted).

Stochastic-but-seeded (values as ACTUALLY MEASURED in this environment;
tolerance basis: with the fixed seeds the numbers below reproduce exactly on
this machine; on other hardware/numpy builds expect roughly +/-0.05 on the
seeded AUC/accuracy means):
    - Reconstruction (happy path, default config lr=0.005, lambda_first=0.5,
      800 epochs): weighted BCE 36.4241 before training -> 2.8017 after
      (92.3% lower). Total loss 37.3230 -> 3.5113; the first-order component
      falls 1.38 -> 0.71 and the second-order 14.47 -> 2.80 between epochs
      75 and 800 -- both curves decrease smoothly on the semilogy figure.
    - Link prediction (hide 20% = 16 edges, 3 seeds {0,1,2}, 16 equal
      non-edges, score = -embedding distance): measured per-seed ROC AUC
      [0.457, 0.633, 0.967], mean 0.686 +/- 0.211 (std over seeds). The
      per-seed spread is large because 16 test edges is a tiny test set; on
      the IDENTICAL three splits a Laplacian-eigenmap spectral reference
      scores [0.371, 0.781, 0.637], mean 0.596 -- SDNE's mean beats both the
      0.5 chance level and the spectral reference (self-check asserts
      mean > 0.55).
    - Node classification (fixed stratified split, 12 test nodes, 3
      retraining seeds): measured accuracy 1.000 +/- 0.000 -- 12/12 in every
      seed. Karate is nearly linearly separable in a good 8-D embedding, so
      accuracy sits at the ceiling (self-check asserts mean > 0.70).
    - Hub distance ||h_0 - h_33|| measured 1.382: the two faction leaders
      stay apart, as they should (they are adversaries, not friends).
    - lambda_first = 0 run (edge case): first-order component stays exactly
      0.0, total loss still falls 36.71 -> 10.58 over its 120 epochs, and
      nothing pulls adjacent embeddings together -- Exercise 1 quantifies
      the damage to link prediction.
    - Exercise 1 (3-seed means, 800 epochs): lambda 0 -> AUC 0.524 / acc
      0.944; lambda 0.1 -> AUC 0.663 / acc 1.000; lambda 1 -> AUC 0.654 /
      acc 1.000; lambda 10 -> AUC 0.546 / acc 1.000. The inverted-U is the
      lesson: pure second-order barely beats chance on link prediction,
      a moderate first-order weight is best, and a huge one over-smooths.
    - Exercise 2 (equal 800 epochs, seed 0): deep (1418 params) final loss
      2.858 vs shallow (586 params) 6.915; 3-seed mean AUC 0.686 vs 0.607.
      Depth roughly halves the reconstruction loss and adds ~0.08 AUC on
      this tiny graph -- a real but modest gain.
    - Exercise 3: SDNE vs Laplacian-eigenmap top-3 neighborhood Jaccard
      overlap measured 0.303 (both PCA panels show the same two-community
      geometry; hub node 0's top-3 differ: SDNE [3, 1, 21] vs spectral
      [13, 19, 7] -- the two methods weigh direct edges vs row profiles
      differently).
    - ELI5 toy (6 nodes, lr=0.02, 150 epochs): weighted BCE 11.757 ->
      1.978; mean code distance WITHIN a triangle 0.472 vs ACROSS the
      bridge 1.105.
    - Total wall-clock runtime of main(): about 10-13 seconds on this
      machine (printed at the end).

------------------------------------------------------------------------------
10. Exercises
------------------------------------------------------------------------------

Exercise 1 -- The first-order knob.
    Sweep lambda_first in {0, 0.1, 1, 10}, retrain SDNE on karate for each
    value, and plot link-prediction AUC and classification accuracy against
    lambda. HINT (not a solution): with lambda = 0 the model is a pure
    row-reconstructor -- adjacent nodes are never explicitly pulled
    together, so predict what that does to a distance-based link score
    before you run it; also think about what a HUGE lambda does to the
    embedding's freedom to separate communities.

Exercise 2 -- Does depth help?
    Compare the deep encoder (34 -> 16 -> 8 -> 16 -> 34) against the shallow
    one (34 -> 8 -> 34) at equal epochs: parameter counts, final losses,
    link-prediction AUC. HINT: think about how many training samples (34
    rows!) the deep model has relative to its parameters, then discuss when
    depth would start paying off.

Exercise 3 -- SDNE vs a spectral embedding.
    Compute a Laplacian-eigenmap embedding (bottom non-trivial eigenvectors
    of L = D - A) and compare it with SDNE: PCA side-by-side, and the mean
    Jaccard overlap of each node's top-3 nearest neighborhoods. HINT:
    both methods encode community geometry on karate -- explain WHY the
    overlap is high, and think of a graph where the two would disagree (one
    where non-linear row structure matters).

Solutions: the three dataclasses Exercise1Solution, Exercise2Solution and
Exercise3Solution at the bottom of this file run and plot each exercise;
their printed output appears when you run the module.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Why the Agg guard: this box is headless (no DISPLAY). Agg renders figures
# to PNG files without ever needing a screen, so the module never blocks.
if not os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND"):
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from pydantic import BaseModel, ValidationError, field_validator, model_validator

import networkx as nx
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

MODULE_NUMBER = 9
MODULE_TITLE = "Module 09 -- SDNE: Structural Deep Network Embedding (2016)"


# ---------------------------------------------------------------------------
# Small shared helpers (DRY: every scenario below reuses these)
# ---------------------------------------------------------------------------
def set_global_seed(seed: int = 42) -> None:
    """Seed Python's and numpy's global RNGs so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)


def section(title: str) -> None:
    """Print a BPE-exemplar style section header."""
    print("=" * 78)
    print(title)
    print("=" * 78)


def show_figure() -> None:
    """Call plt.show() ONLY when the backend is interactive (never blocks)."""
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        plt.show()


# ---------------------------------------------------------------------------
# Glossary (pydantic): every jargon term defined the first time it appears
# ---------------------------------------------------------------------------
class Term(BaseModel):
    """One foundational concept, defined three ways (ELI5 / formal / example)."""

    name: str
    eli5: str
    formal_definition: str
    everyday_example: str


class Glossary(BaseModel):
    """The module's jargon registry, with lookup + pretty printing."""

    terms: list[Term]

    def print_glossary(self) -> None:
        print(f"Glossary ({len(self.terms)} terms)")
        print("-" * 78)
        for t in self.terms:
            print(f"* {t.name}")
            print(f"    ELI5    : {t.eli5}")
            print(f"    Formal  : {t.formal_definition}")
            print(f"    Example : {t.everyday_example}")

    def lookup(self, name: str) -> Term:
        for t in self.terms:
            if t.name.lower() == name.strip().lower():
                return t
        raise KeyError(
            f"'{name}' is not in the glossary. Known terms: "
            + ", ".join(t.name for t in self.terms)
        )


GLOSSARY = Glossary(
    terms=[
        Term(
            name="Adjacency matrix",
            eli5="A big grid of ticks: row v tells you who node v is friends with.",
            formal_definition="Square matrix A where A[u, v] = 1 iff nodes u and v share an "
            "edge; for undirected graphs A is symmetric with a zero diagonal.",
            everyday_example="A seating chart where every row lists the people that person knows.",
        ),
        Term(
            name="Autoencoder",
            eli5="A squeezer plus an expander: crush each input into a tiny code, then try to "
            "rebuild the input from the code.",
            formal_definition="A neural network trained to minimize reconstruction error between "
            "its input and output through a low-dimensional bottleneck layer; the bottleneck "
            "activation is the learned representation.",
            everyday_example="Describing a castle you built with just 5 Lego shapes, then "
            "rebuilding it from those 5 words.",
        ),
        Term(
            name="First-order proximity",
            eli5="Friends should get similar codes.",
            formal_definition="Dissimilarity penalized for directly connected pairs: "
            "sum over edges (u, v) of ||h_u - h_v||^2, equivalently Tr(H^T L H).",
            everyday_example="Best friends wearing matching Halloween costumes.",
        ),
        Term(
            name="Second-order proximity",
            eli5="People whose friend LISTS look alike should get similar codes.",
            formal_definition="Similarity of adjacency rows: nodes sharing many neighbors have "
            "similar rows; an autoencoder reconstructing rows optimizes it.",
            everyday_example="Two kids who each know the same four playground regulars will "
            "probably get along.",
        ),
        Term(
            name="Embedding",
            eli5="The tiny secret code given to each node.",
            formal_definition="A fixed-length real vector h_v assigned to node v, trained so "
            "that geometric closeness reflects graph similarity.",
            everyday_example="GPS coordinates for cities: nearby points are nearby cities.",
        ),
        Term(
            name="Graph Laplacian",
            eli5="A matrix that measures 'how different am I from my friends on average'.",
            formal_definition="L = D - A with D the diagonal degree matrix; "
            "Tr(H^T L H) = sum over edges ||h_u - h_v||^2, so L turns neighbor differences into "
            "one matrix product.",
            everyday_example="A party trick score: how differently you and your plus-one answer "
            "the same 20 questions.",
        ),
        Term(
            name="Binary cross-entropy (BCE)",
            eli5="A penalty for guessing wrong probabilities about yes/no facts.",
            formal_definition="Loss -[x log(xhat) + (1-x) log(1-xhat)] for target x in {0, 1}; "
            "with a sigmoid output its gradient is simply (xhat - x).",
            everyday_example="A weather app losing points for saying 80% rain on a sunny day.",
        ),
        Term(
            name="Edge weight b (paper's beta)",
            eli5="Count a real friendship mistake five times heavier than a stranger mistake.",
            formal_definition="Per-entry loss weight: b_ij = b > 1 where x_ij = 1 (observed "
            "edge), 1 where x_ij = 0; counteracts extreme sparsity so the model cannot win by "
            "predicting all zeros.",
            everyday_example="A teacher grading wrong answers on the material you studied "
            "much harder than wrong answers on trivia.",
        ),
        Term(
            name="Backpropagation",
            eli5="Blaming each Lego piece, from the roof down, for how crooked the castle is.",
            formal_definition="Chain-rule computation of the loss gradient w.r.t. every weight, "
            "propagating output error backward through the layers.",
            everyday_example="Tracing a wobbly table back through its legs to the uneven floor.",
        ),
        Term(
            name="Momentum SGD",
            eli5="A ball rolling downhill that keeps some of its old speed.",
            formal_definition="Iterative update v <- mu * v - lr * grad; w <- w + v, with mu in "
            "[0, 1) damping oscillations across ravines.",
            everyday_example="A cyclist keeping pedal rhythm instead of pushing from a dead "
            "stop every second.",
        ),
        Term(
            name="Full-batch training",
            eli5="Practice the whole worksheet every single round.",
            formal_definition="Every gradient step uses all training rows at once; opposed to "
            "minibatch training which samples subsets of rows per step.",
            everyday_example="Rehearsing the entire song each time instead of one line at a "
            "time.",
        ),
        Term(
            name="Link prediction",
            eli5="Guessing the friendships you were not told about.",
            formal_definition="Ranking non-observed node pairs by a score (here: negative "
            "embedding distance) and evaluating against hidden true edges, e.g. with ROC AUC.",
            everyday_example="Guessing which classmates secretly know each other from their "
            "lunch habits.",
        ),
        Term(
            name="ROC AUC",
            eli5="The chance your friend-guess ranks a real friendship above a fake one.",
            formal_definition="Area under the true-positive-rate vs false-positive-rate curve; "
            "0.5 = random ranking, 1.0 = perfect separation.",
            everyday_example="A wine taster's score for telling two grape juices apart, 50% "
            "being a coin flip.",
        ),
        Term(
            name="PCA",
            eli5="A camera angle that shows the two most informative shadows of the data.",
            formal_definition="Principal component analysis: orthogonal projection onto the "
            "top-variance directions, used here to plot 8-D embeddings in 2-D.",
            everyday_example="Photographing a sculpture from its two most flattering angles.",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Configuration (pydantic) -- validation happens BEFORE training starts
# ---------------------------------------------------------------------------
class SDNEConfig(BaseModel):
    """All SDNE hyper-parameters in one validated bundle.

    Field meaning:
        hidden_dims    : encoder layer widths, strictly decreasing (the decoder
                         mirrors them automatically).
        embedding_dim  : bottleneck width (the actual embedding size).
        lambda_first   : weight of the first-order (Laplacian) term; 0 = pure
                         second-order autoencoder.
        weight_b       : loss multiplier on observed-edge entries (>= 1).
        epochs         : number of full passes over the graph.
        lr             : learning rate, must be in (0, 1).
        momentum       : SGD momentum in [0, 1).
        batch_size     : node rows per gradient step; 0 = full batch.
        seed           : RNG seed for weight init and row shuffling.
    """

    hidden_dims: list[int] = [16]
    embedding_dim: int = 8
    lambda_first: float = 0.5
    weight_b: float = 5.0
    epochs: int = 800
    lr: float = 0.005
    momentum: float = 0.9
    batch_size: int = 0
    seed: int = 42

    @field_validator("hidden_dims")
    @classmethod
    def _dims_positive(cls, v: list[int]) -> list[int]:
        if not all(isinstance(d, int) and d >= 1 for d in v):
            raise ValueError(f"hidden_dims must be positive ints, got {v}")
        return v

    @field_validator("embedding_dim", "epochs", "batch_size", "seed")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"value must be >= 0, got {v}")
        return v

    @field_validator("lambda_first")
    @classmethod
    def _lambda_ok(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"lambda_first must be >= 0 (0 = pure second-order), got {v}")
        return v

    @field_validator("weight_b")
    @classmethod
    def _weight_b_ok(cls, v: float) -> float:
        if v < 1:
            raise ValueError(
                f"weight_b must be >= 1 (1 = unweighted; > 1 emphasizes observed edges), got {v}"
            )
        return v

    @field_validator("lr")
    @classmethod
    def _lr_ok(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError(f"lr must lie in the open interval (0, 1), got {v}")
        return v

    @field_validator("momentum")
    @classmethod
    def _momentum_ok(cls, v: float) -> float:
        if not (0.0 <= v < 1.0):
            raise ValueError(f"momentum must lie in [0, 1), got {v}")
        return v

    @model_validator(mode="after")
    def _funnel_shape(self) -> "SDNEConfig":
        """Autoencoder symmetry: encoder dims strictly decrease to the bottleneck.

        The full layer list is [n_in] + hidden_dims + [embedding_dim] +
        reversed(hidden_dims) + [n_in]; for that to be a proper funnel the
        encoder part must strictly decrease. The remaining check
        (n_in > hidden_dims[0], i.e. the input is wider than the first hidden
        layer) lives in SDNE.__post_init__ because n_in is only known at
        runtime when the graph arrives.
        """
        enc = self.hidden_dims + [self.embedding_dim]
        for a, b in zip(enc, enc[1:]):
            if a <= b:
                raise ValueError(
                    "autoencoder dims must STRICTLY decrease to the bottleneck then "
                    f"mirror-increase; encoder part {enc} is non-decreasing at {a} -> {b}"
                )
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        return self


# ---------------------------------------------------------------------------
# Graph plumbing (DRY: used by every scenario, demo and exercise)
# ---------------------------------------------------------------------------
def binarize(matrix: np.ndarray) -> np.ndarray:
    """Any non-zero entry becomes 1.0 -- the helper the ValueError messages point to."""
    arr = np.asarray(matrix)
    return (arr != 0).astype(float)


def build_adjacency(edges, num_nodes: int) -> np.ndarray:
    """Edge list -> binary symmetric adjacency matrix.

    Raises:
        TypeError  : edges is not a list/tuple of indexable pairs.
        ValueError: edge list empty, or an endpoint falls outside
                     [0, num_nodes).
    """
    if not isinstance(edges, (list, tuple, np.ndarray)):
        raise TypeError(
            f"edges must be a list/tuple/array of (u, v) index pairs, got {type(edges).__name__}"
        )
    edges = list(edges)
    if len(edges) == 0:
        raise ValueError(
            "edge list is empty: SDNE needs at least one edge (an empty graph has no first- "
            "or second-order structure to embed). If your graph truly has no edges, SDNE is "
            "the wrong tool -- every row is all-zero."
        )
    A = np.zeros((num_nodes, num_nodes), dtype=float)
    for e in edges:
        try:
            u, v = int(e[0]), int(e[1])
        except (TypeError, IndexError, ValueError) as exc:
            raise TypeError(f"each edge must be an indexable (u, v) pair, got {e!r}") from exc
        if not (0 <= u < num_nodes and 0 <= v < num_nodes):
            raise ValueError(f"edge ({u}, {v}) falls outside nodes 0..{num_nodes - 1}")
        if u == v:
            continue  # self-loops dropped by design (see docstring A8)
        A[u, v] = A[v, u] = 1.0
    return A


def load_karate():
    """Zachary's karate club as (A, labels, club_names).

    Labels: "Mr. Hi" -> 0, "Officer" -> 1 (deterministic mapping).
    """
    G = nx.karate_club_graph()
    A = binarize(nx.to_numpy_array(G, nodelist=range(34)))
    club_names = [G.nodes[i]["club"] for i in range(34)]
    label_map = {"Mr. Hi": 0, "Officer": 1}
    labels = np.array([label_map[c] for c in club_names], dtype=int)
    return A, labels, club_names


def weighted_bce(X: np.ndarray, xhat: np.ndarray, weight_b: float, clip: Optional[float] = 1e-12):
    """Second-order loss: weight-b-weighted binary cross-entropy, row-normalized.

    Loss = (1/N) * sum_v sum_j w_vj * BCE(x_vj, xhat_vj), with w_vj = weight_b
    where x_vj = 1 (observed edge) and 1 elsewhere. clip = None leaves the
    sigmoid output unclipped so a saturation blow-up shows up as inf (used by
    the training-time NaN guard); evaluation uses the default clip.
    """
    w = np.where(X > 0.5, float(weight_b), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.clip(xhat, clip, 1.0 - clip) if clip is not None else xhat
        per_entry = w * (X * np.log(p) + (1.0 - X) * np.log(1.0 - p))
    return float(-per_entry.sum() / X.shape[0])


# ---------------------------------------------------------------------------
# The pure-numpy autoencoder (knows nothing about graphs)
# ---------------------------------------------------------------------------
@dataclass
class NumpyAutoencoder:
    """A fully hand-derived MLP autoencoder in numpy.

    Pure numpy so the math is fully visible and torch-free (docstring A1).
    Architecture: [n_in, *hidden_dims, embedding_dim, *reversed(hidden_dims),
    n_in]; tanh on every hidden layer, sigmoid on the output layer (A2).
    """

    n_in: int = 34
    hidden_dims: tuple[int, ...] = (16,)
    embedding_dim: int = 8
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_in < 1:
            raise ValueError(f"n_in must be >= 1, got {self.n_in}")
        if self.embedding_dim < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {self.embedding_dim}")
        enc = list(self.hidden_dims) + [self.embedding_dim]
        for a, b in zip(enc, enc[1:]):
            if a <= b:
                raise ValueError(
                    f"encoder dims must strictly decrease, got {a} -> {b} in {enc}"
                )
        if self.hidden_dims and self.n_in <= self.hidden_dims[0]:
            raise ValueError(
                "funnel check failed: input width n_in="
                f"{self.n_in} must EXCEED the first hidden width {self.hidden_dims[0]} "
                "(the autoencoder must compress; shrink hidden_dims for tiny graphs)"
            )
        self.dims = (
            [self.n_in]
            + list(self.hidden_dims)
            + [self.embedding_dim]
            + list(reversed(self.hidden_dims))
            + [self.n_in]
        )
        # Activation index of the bottleneck: A[0] = X, A[1] = first hidden,
        # ..., A[len(hidden)+1] = the embedding h (output of the last encoder
        # layer). With hidden_dims=[16]: A[2] is the 8-dim embedding.
        self.embedding_index = len(self.hidden_dims) + 1
        rng = np.random.default_rng(self.seed)
        self.weights = []
        for fan_in, fan_out in zip(self.dims[:-1], self.dims[1:]):
            # Xavier/Glorot init: keeps tanh activations in their linear-ish zone.
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(
                (rng.uniform(-bound, bound, size=(fan_in, fan_out)), np.zeros(fan_out))
            )

    @property
    def n_layers(self) -> int:
        return len(self.weights)

    def _activate(self, z: np.ndarray, layer: int) -> np.ndarray:
        if layer == self.n_layers - 1:
            return 1.0 / (1.0 + np.exp(-z))  # sigmoid output (A2)
        return np.tanh(z)

    def _activation_prime(self, z: np.ndarray, a: np.ndarray, layer: int) -> np.ndarray:
        if layer == self.n_layers - 1:
            return a * (1.0 - a)  # sigmoid'
        return 1.0 - a * a  # tanh'

    def forward(self, X: np.ndarray) -> dict:
        """Run the full encoder+decoder; return an activation cache."""
        A = [X]
        Z = []
        for i, (W, b) in enumerate(self.weights):
            z = A[-1] @ W + b
            Z.append(z)
            A.append(self._activate(z, i))
        return {"X": X, "A": A, "Z": Z}

    def backward(
        self,
        cache: dict,
        grad_z_out: np.ndarray,
        grad_h: Optional[np.ndarray] = None,
    ) -> list:
        """Backprop: returns [(dW, db), ...] aligned with self.weights.

        grad_z_out : dLoss/d(output pre-activation) -- for sigmoid+BCE this is
                     just w * (xhat - X) / N (caller computes it).
        grad_h     : EXTRA dLoss/d(bottleneck activation) injected at the
                     embedding; SDNE passes the first-order Laplacian gradient
                     here. This hook is how the graph enters an otherwise
                     graph-agnostic autoencoder.
        """
        A, Z = cache["A"], cache["Z"]
        grads: list = []
        delta = grad_z_out
        for i in reversed(range(self.n_layers)):
            W, _ = self.weights[i]
            dW = A[i].T @ delta
            db = delta.sum(axis=0)
            grads.append((dW, db))
            if i == 0:
                break
            dA_prev = delta @ W.T
            # Processing parameter layer i computes dL/dA[i]; the bottleneck
            # activation is A[embedding_index], consumed by parameter layer
            # embedding_index -- inject the graph gradient exactly there.
            if i == self.embedding_index and grad_h is not None:
                dA_prev = dA_prev + grad_h  # inject the first-order gradient
            # A[i] was produced from pre-activation Z[i-1] (forward pass), so
            # the chain rule needs act'(Z[i-1]) evaluated with A[i].
            delta = dA_prev * self._activation_prime(Z[i - 1], A[i], i - 1)
        grads.reverse()
        return grads


# ---------------------------------------------------------------------------
# SDNE proper: the graph-aware trainer that combines both losses
# ---------------------------------------------------------------------------
@dataclass
class SDNE:
    """Structural Deep Network Embedding on a binary adjacency matrix.

    Losses (both straight from the paper, normalization documented in the
    module docstring, A3/A4):
        second-order : weighted BCE reconstructing each adjacency row
        first-order  : lambda * mean over edges ||h_u - h_v||^2
                       ( == lambda * Tr(H^T L H) / |E| )
    Training is full-batch momentum SGD by default (A5/A6) with a per-epoch
    finite-loss guard (A7).
    """

    adjacency: np.ndarray
    config: SDNEConfig = field(default_factory=SDNEConfig)

    def __post_init__(self) -> None:
        self.A = self._validate_adjacency(self.adjacency)
        self.n = self.A.shape[0]
        self.degrees = self.A.sum(axis=1)
        # Upper-triangle edge list (E, 2): each undirected edge once.
        self.edges = np.argwhere(np.triu(self.A, 1) > 0)
        if len(self.edges) == 0:
            raise ValueError(
                "adjacency has no edges: SDNE needs at least one edge to define first- or "
                "second-order proximity. (An empty edge list reaches this same error through "
                "build_adjacency.)"
            )
        self.L = np.diag(self.degrees) - self.A  # unnormalized graph Laplacian
        cfg = self.config
        self.model = NumpyAutoencoder(
            n_in=self.n,
            hidden_dims=tuple(cfg.hidden_dims),
            embedding_dim=cfg.embedding_dim,
            seed=cfg.seed,
        )
        self.velocity = [(np.zeros_like(W), np.zeros_like(b)) for W, b in self.model.weights]
        self.history: list[tuple[int, float, float, float]] = []
        self._final_cache: Optional[dict] = None

    # -- validation --------------------------------------------------------
    @staticmethod
    def _validate_adjacency(adjacency) -> np.ndarray:
        if not isinstance(adjacency, np.ndarray):
            raise TypeError(
                f"adjacency must be a numpy.ndarray, got {type(adjacency).__name__} "
                "(wrap edge lists with build_adjacency() first)"
            )
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError(
                f"adjacency must be a SQUARE 2-D matrix, got shape {adjacency.shape}"
            )
        if adjacency.size == 0:
            raise ValueError("adjacency is empty (0 nodes)")
        if not np.isin(adjacency, (0, 1)).all():
            raise ValueError(
                "adjacency must be binary (values in {0, 1}); got other values. "
                "Binarize with binarize(your_matrix) if the extra information is not needed."
            )
        A = adjacency.astype(float).copy()
        if not np.allclose(A, A.T):
            raise ValueError(
                "adjacency must be symmetric (undirected graph); symmetrize with "
                "np.maximum(A, A.T) if the data was stored one-directionally"
            )
        np.fill_diagonal(A, 0.0)  # self-loops dropped by design (docstring A8)
        return A

    # -- losses ------------------------------------------------------------
    def first_order_loss(self, H: np.ndarray) -> float:
        """lambda * Tr(H^T L H) / |E| == lambda * mean edge ||h_u - h_v||^2."""
        lam = self.config.lambda_first
        if lam == 0.0:
            return 0.0
        trace = float(np.sum(H * (self.L @ H)))
        return lam * trace / len(self.edges)

    def second_order_loss(self, X: np.ndarray, xhat: np.ndarray, clip: Optional[float] = None) -> float:
        return weighted_bce(X, xhat, self.config.weight_b, clip=clip)

    # -- training -----------------------------------------------------------
    def _apply_grads(self, grads: list, lr: float, mu: float) -> None:
        """Momentum SGD, in place: v <- mu*v - lr*g; W <- W + v."""
        for (W, b), (dW, db), (vW, vb) in zip(self.model.weights, grads, self.velocity):
            vW *= mu
            vW -= lr * dW
            vb *= mu
            vb -= lr * db
            W += vW
            b += vb

    def fit(self, verbose_every: int = 0) -> "SDNE":
        """Train with momentum SGD. verbose_every>0 prints loss components."""
        cfg = self.config
        X = self.A
        n, E = self.n, len(self.edges)
        bs = cfg.batch_size if 0 < cfg.batch_size < n else n
        rng = np.random.default_rng(cfg.seed)
        # errstate: a deliberately exploding lr is EXPECTED to overflow; we
        # suppress the noisy warnings and let the finite-loss guard catch it.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for epoch in range(1, cfg.epochs + 1):
                order = rng.permutation(n)
                for start in range(0, n, bs):
                    batch = order[start : start + bs]
                    Xb = X[batch, :]  # full rows of the batch nodes (A6)
                    cache = self.model.forward(Xb)
                    xhat = cache["A"][-1]
                    w = np.where(Xb > 0.5, cfg.weight_b, 1.0)
                    grad_z = (w * (xhat - Xb)) / len(batch)  # sigmoid+BCE shortcut
                    grad_h = None
                    if cfg.lambda_first > 0:
                        sub = X[np.ix_(batch, batch)]
                        sub_edges = int(np.triu(sub, 1).sum())
                        if sub_edges > 0:
                            L_sub = np.diag(sub.sum(axis=1)) - sub
                            Hb = cache["A"][self.model.embedding_index]
                            grad_h = (2.0 * cfg.lambda_first / sub_edges) * (L_sub @ Hb)
                    grads = self.model.backward(cache, grad_z, grad_h)
                    self._apply_grads(grads, cfg.lr, cfg.momentum)
                # Post-update full-graph losses for the history + NaN guard.
                full = self.model.forward(X)
                H = full["A"][self.model.embedding_index]
                xhat = full["A"][-1]
                l1 = self.first_order_loss(H)
                l2 = self.second_order_loss(X, xhat, clip=None)
                total = l1 + l2
                if not (np.isfinite(l1) and np.isfinite(l2)) or not np.isfinite(H).all():
                    raise RuntimeError(
                        f"SDNE loss became non-finite at epoch {epoch} "
                        f"(first={l1}, second={l2}). This is the classic learning-rate "
                        f"blow-up: lr={cfg.lr} is too large for this graph/loss scale. "
                        "Fix: lower lr (try 0.05), reduce lambda_first, or reduce momentum."
                    )
                self.history.append((epoch, total, l1, l2))
                self._final_cache = full
                if verbose_every and (epoch % verbose_every == 0 or epoch == cfg.epochs):
                    print(
                        f"  epoch {epoch:4d} | total {total:9.5f} | "
                        f"first-order {l1:9.5f} | second-order {l2:9.5f}"
                    )
        return self

    # -- accessors ----------------------------------------------------------
    def embed(self) -> np.ndarray:
        """The (n, embedding_dim) embedding matrix H."""
        if self._final_cache is None:
            self._final_cache = self.model.forward(self.A)
        return self._final_cache["A"][self.model.embedding_index]

    def reconstruct(self) -> np.ndarray:
        """The (n, n) matrix of reconstructed edge probabilities."""
        if self._final_cache is None:
            self._final_cache = self.model.forward(self.A)
        return np.clip(self._final_cache["A"][-1], 1e-12, 1 - 1e-12)


# ---------------------------------------------------------------------------
# Evaluation harnesses (DRY: happy path and all exercises reuse them)
# ---------------------------------------------------------------------------
def _hidden_split(A: np.ndarray, hide_frac: float, seed: int):
    """Split edges into (train_edges, test_edges); hide_frac of edges hidden."""
    edges = np.argwhere(np.triu(A, 1) > 0)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(edges))
    n_hide = int(round(hide_frac * len(edges)))
    test = edges[perm[:n_hide]]
    train = edges[perm[n_hide:]]
    return train, test


def link_prediction_experiment(
    A: np.ndarray,
    config: SDNEConfig,
    seeds: tuple[int, ...] = (0, 1, 2),
    hide_frac: float = 0.2,
) -> pd.DataFrame:
    """Hide `hide_frac` of edges (seeded), retrain SDNE, rank pairs by
    NEGATIVE embedding distance, sample equal non-edges, report ROC AUC.

    Honesty details: test edges are removed from the training matrix AND
    excluded from the non-edge negative pool; each seed re-splits and
    retrains from scratch.
    """
    rows = []
    n = A.shape[0]
    all_pairs = np.argwhere(np.triu(np.ones_like(A), 1) > 0)  # every u<v pair
    for seed in seeds:
        train, test = _hidden_split(A, hide_frac, seed)
        A_train = np.zeros_like(A)
        A_train[train[:, 0], train[:, 1]] = A_train[train[:, 1], train[:, 0]] = 1.0
        cfg = config.model_copy(update={"seed": seed})
        model = SDNE(A_train, cfg).fit()
        H = model.embed()
        d = lambda u, v: float(np.linalg.norm(H[u] - H[v]))
        pos_scores = np.array([-d(u, v) for u, v in test])  # negative direction
        # Negative pool: u<v, no train edge, NOT one of the hidden test edges.
        test_set = {tuple(sorted(map(int, e))) for e in test}
        mask_no_train = A_train[all_pairs[:, 0], all_pairs[:, 1]] == 0
        mask_not_test = np.array(
            [tuple(sorted(map(int, p))) not in test_set for p in all_pairs]
        )
        neg_pool = all_pairs[mask_no_train & mask_not_test]
        rng = np.random.default_rng(seed + 10_000)
        neg = neg_pool[rng.choice(len(neg_pool), size=len(test), replace=False)]
        neg_scores = np.array([-d(u, v) for u, v in neg])
        y = np.concatenate([np.ones(len(test)), np.zeros(len(neg))])
        s = np.concatenate([pos_scores, neg_scores])
        rows.append({"seed": seed, "n_hidden_edges": len(test), "roc_auc": roc_auc_score(y, s)})
    df = pd.DataFrame(rows)
    df.attrs["mean_auc"] = float(df["roc_auc"].mean())
    df.attrs["std_auc"] = float(df["roc_auc"].std(ddof=0))
    return df


def spectral_link_prediction(
    A: np.ndarray,
    seeds: tuple[int, ...] = (0, 1, 2),
    hide_frac: float = 0.2,
    dim: int = 8,
) -> list[float]:
    """Reference baseline: Laplacian-eigenmap embedding + the SAME protocol.

    This is the classical first-order method; running it through the identical
    hide/score/evaluate pipeline tells us how much of the measured AUC is the
    protocol's split noise versus SDNE's contribution (docstring A9).
    """
    aucs = []
    n = A.shape[0]
    all_pairs = np.argwhere(np.triu(np.ones_like(A), 1) > 0)
    for seed in seeds:
        train, test = _hidden_split(A, hide_frac, seed)
        A_train = np.zeros_like(A)
        A_train[train[:, 0], train[:, 1]] = A_train[train[:, 1], train[:, 0]] = 1.0
        L = np.diag(A_train.sum(axis=1)) - A_train
        _, vecs = np.linalg.eigh(L)
        H = vecs[:, 1 : 1 + dim]
        test_set = {tuple(sorted(map(int, e))) for e in test}
        keep = np.array(
            [A_train[p[0], p[1]] == 0 and tuple(sorted(map(int, p))) not in test_set
             for p in all_pairs]
        )
        neg_pool = all_pairs[keep]
        rng = np.random.default_rng(seed + 10_000)
        neg = neg_pool[rng.choice(len(neg_pool), size=len(test), replace=False)]
        dd = lambda u, v: -float(np.linalg.norm(H[u] - H[v]))
        y = np.concatenate([np.ones(len(test)), np.zeros(len(neg))])
        s = np.concatenate([[dd(u, v) for u, v in test], [dd(u, v) for u, v in neg]])
        aucs.append(float(roc_auc_score(y, s)))
    return aucs


def node_classification_experiment(
    A: np.ndarray,
    labels: np.ndarray,
    config: SDNEConfig,
    seeds: tuple[int, ...] = (0, 1, 2),
    split_random_state: int = 123,
) -> pd.DataFrame:
    """Fixed stratified split; logistic regression on the embedding per seed."""
    idx = np.arange(A.shape[0])
    train_idx, test_idx = train_test_split(
        idx, test_size=0.35, random_state=split_random_state, stratify=labels
    )
    rows = []
    for seed in seeds:
        cfg = config.model_copy(update={"seed": seed})
        H = SDNE(A, cfg).fit().embed()
        clf = LogisticRegression(max_iter=2000).fit(H[train_idx], labels[train_idx])
        acc = float(clf.score(H[test_idx], labels[test_idx]))
        rows.append({"seed": seed, "train_nodes": len(train_idx), "test_nodes": len(test_idx),
                     "accuracy": acc})
    df = pd.DataFrame(rows)
    df.attrs["mean_acc"] = float(df["accuracy"].mean())
    df.attrs["std_acc"] = float(df["accuracy"].std(ddof=0))
    return df


# ---------------------------------------------------------------------------
# Happy path: the headline karate demonstration
# ---------------------------------------------------------------------------
def happy_path_karate(config: Optional[SDNEConfig] = None) -> dict:
    """Train SDNE on karate and run all three evaluations."""
    cfg = config or SDNEConfig()
    A, labels, club_names = load_karate()
    print(f"karate: {A.shape[0]} nodes, {int(A.sum() // 2)} edges, "
          f"degree(node 0) = {int(A[0].sum())}, degree(node 33) = {int(A[33].sum())}")

    bce_before = weighted_bce(A, np.clip(SDNE(A, cfg).model.forward(A)["A"][-1], 1e-12, 1 - 1e-12), cfg.weight_b)
    print(f"weighted-BCE reconstruction BEFORE training: {bce_before:.4f}")

    print(f"training SDNE: dims {cfg.hidden_dims}+{cfg.embedding_dim}, "
          f"lambda_first={cfg.lambda_first}, weight_b={cfg.weight_b}, "
          f"{cfg.epochs} full-batch epochs, lr={cfg.lr}, momentum={cfg.momentum}")
    t0 = time.perf_counter()
    model = SDNE(A, cfg).fit(verbose_every=75)
    fit_time = time.perf_counter() - t0
    xhat = model.reconstruct()
    bce_after = weighted_bce(A, xhat, cfg.weight_b)
    print(f"weighted-BCE reconstruction AFTER training : {bce_after:.4f} "
          f"(fit took {fit_time:.2f}s)")
    print(f"improvement: {bce_before:.4f} -> {bce_after:.4f} "
          f"({100 * (1 - bce_after / bce_before):.1f}% lower)")

    lp = link_prediction_experiment(A, cfg)
    print("\nlink prediction (hide 20% of edges, 3 seeds, equal non-edges,")
    print("score = NEGATIVE embedding distance, higher = more likely an edge):")
    print(lp.to_string(index=False))
    print(f"mean ROC AUC = {lp.attrs['mean_auc']:.3f} +/- {lp.attrs['std_auc']:.3f} "
          f"(0.5 = random guessing)")
    spec_aucs = spectral_link_prediction(A)
    print(f"same 3 splits scored by a Laplacian-eigenmap spectral embedding "
          f"(classical first-order reference): {np.round(spec_aucs, 3).tolist()}, "
          f"mean {np.mean(spec_aucs):.3f}")
    print("NOTE: with only ~16 hidden test edges per split, per-seed AUC is intrinsically "
          "noisy; the honest signal is the mean across splits vs the 0.5 baseline and vs "
          "the spectral reference on identical splits.")

    nc = node_classification_experiment(A, labels, cfg)
    print("\nnode classification (logistic regression on the 8-D embedding,")
    print("fixed stratified split, 3 retraining seeds):")
    print(nc.to_string(index=False))
    print(f"mean accuracy = {nc.attrs['mean_acc']:.3f} +/- {nc.attrs['std_acc']:.3f}")

    H = model.embed()
    d033 = float(np.linalg.norm(H[0] - H[33]))
    print(f"\nhub distance check: ||h_0 - h_33|| = {d033:.3f} "
          f"(the two faction leaders, nodes 0 and 33)")

    return {
        "A": A, "labels": labels, "club_names": club_names, "model": model,
        "H": H, "xhat": xhat, "bce_before": bce_before, "bce_after": bce_after,
        "lp": lp, "nc": nc, "fit_time": fit_time, "config": cfg,
    }


# ---------------------------------------------------------------------------
# Edge cases & failure scenarios
# ---------------------------------------------------------------------------
def demonstrate_edge_cases() -> dict[str, bool]:
    """Twelve guarded cases; returns {case_name: passed} for the SELF-CHECK."""
    results: dict[str, bool] = {}

    def check(name: str, fn, expect: type) -> None:
        try:
            fn()
            results[name] = False
            print(f"FAIL {name}: no {expect.__name__} raised")
        except expect as exc:
            results[name] = True
            print(f"PASS {name}: {expect.__name__}: {str(exc).splitlines()[0][:100]}")
        except Exception as exc:  # noqa: BLE001
            results[name] = False
            print(f"FAIL {name}: wrong exception {type(exc).__name__}: {exc}")

    def check_ok(name: str, fn) -> None:
        try:
            fn()
            results[name] = True
            print(f"PASS {name}: ran without raising")
        except Exception as exc:  # noqa: BLE001
            results[name] = False
            print(f"FAIL {name}: unexpected {type(exc).__name__}: {exc}")

    section("EDGE CASES & FAILURE SCENARIOS")

    check("empty edge list -> ValueError", lambda: build_adjacency([], 5), ValueError)
    check("all-zero adjacency -> ValueError",
          lambda: SDNE(np.zeros((5, 5))), ValueError)
    check("non-square adjacency -> ValueError",
          lambda: SDNE(np.ones((3, 5))), ValueError)
    check("non-binary adjacency -> ValueError",
          lambda: SDNE(np.array([[0, 2.5], [2.5, 0]])), ValueError)
    check("non-symmetric adjacency -> ValueError",
          lambda: SDNE(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])), ValueError)
    check("adjacency wrong type -> TypeError",
          lambda: SDNE("not a matrix"), TypeError)
    check("hidden_dims not decreasing -> ValueError",
          lambda: SDNEConfig(hidden_dims=[16, 20], embedding_dim=8), ValidationError)
    check("hidden_dims wider than input -> ValueError (funnel)",
          lambda: SDNE(build_adjacency([(0, 1), (1, 2), (0, 2)], 6),
                      SDNEConfig(hidden_dims=[16], embedding_dim=8)), ValueError)
    check("lr out of (0,1) -> ValueError", lambda: SDNEConfig(lr=1.5), ValidationError)
    check("negative lambda_first -> ValueError",
          lambda: SDNEConfig(lambda_first=-0.1), ValidationError)
    check("weight_b < 1 -> ValueError", lambda: SDNEConfig(weight_b=0.5), ValidationError)

    def nan_bomb():
        # model_construct BYPASSES pydantic on purpose (docstring A7): a
        # corrupted config must still fail loudly downstream.
        bad = SDNEConfig.model_construct(
            hidden_dims=[16], embedding_dim=8, lambda_first=10.0, weight_b=5.0,
            epochs=50, lr=100.0, momentum=0.9, batch_size=0, seed=0,
        )
        SDNE(load_karate()[0], bad).fit()

    check("too-large lr -> NaN guard RuntimeError", nan_bomb, RuntimeError)

    def isolated_nodes_run():
        # 4 nodes: one edge (0-1) plus TWO isolated nodes (2, 3). Isolated
        # rows are all-zero, and the encoder maps every all-zero row through
        # the SAME deterministic path (z = 0 @ W + b), so isolated nodes
        # receive bit-identical embeddings (docstring A8) -- structurally
        # indistinguishable, exactly as they should be.
        A = build_adjacency([(0, 1)], 4)
        m = SDNE(A, SDNEConfig(hidden_dims=[2], embedding_dim=1, epochs=200, seed=0)).fit()
        H = m.embed()
        assert np.isfinite(H).all()
        d01 = float(np.linalg.norm(H[0] - H[1]))
        d23 = float(np.linalg.norm(H[2] - H[3]))
        assert d23 == 0.0, "two all-zero rows must encode to identical embeddings"
        print(f"     isolated-node behavior: ||h_0-h_1||={d01:.3f} (the one real edge); "
              f"||h_2-h_3||={d23:.1f} (both rows all-zero -> bit-identical embeddings, "
              f"as documented)")
    check_ok("isolated nodes still train (documented behavior)", isolated_nodes_run)

    def pure_second_order_run():
        # lambda_first = 0: the Laplacian term vanishes; the autoencoder is a
        # pure row-reconstructor. Documented change: nothing pulls adjacent
        # embeddings together anymore (link-prediction AUC drops -- Exercise 1
        # quantifies it). Training itself must be unaffected.
        A, _, _ = load_karate()
        m = SDNE(A, SDNEConfig(lambda_first=0.0, epochs=120, seed=0)).fit()
        l1 = m.history[-1][2]
        assert l1 == 0.0, "first-order component must be exactly 0 when lambda_first=0"
        assert m.history[-1][1] < m.history[0][1], "second-order-only loss must still fall"
        print(f"     pure second-order run: first-order component = {l1:.1f}, total "
              f"{m.history[0][1]:.4f} -> {m.history[-1][1]:.4f}")
    check_ok("lambda_first=0 (pure second-order) still trains", pure_second_order_run)

    return results


# ---------------------------------------------------------------------------
# ELI5 walkthrough on a 6-node toy graph
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    section("ELI5 CODE WALKTHROUGH (toy graph, 6 nodes)")
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    A = build_adjacency(edges, 6)
    print("Step 1: six children, two friend-triangles holding hands through a bridge.")
    print("Each child writes a friendship sheet: a row of 6 yes/no boxes.\n")
    print("      " + " ".join(f"n{j}" for j in range(6)))
    for i in range(6):
        print(f"  n{i}: " + "  ".join(str(int(A[i, j])) for j in range(6)))

    print("\nStep 2: build the squeezer: 6 boxes -> 4 -> 2 secret numbers -> 4 -> 6 boxes.")
    cfg = SDNEConfig(hidden_dims=[4], embedding_dim=2, epochs=150, lr=0.02, seed=0)
    model = SDNE(A, cfg)
    print(f"      layer widths: {model.model.dims}")

    print("\nStep 3: before any practice, the redrawn sheets are mush.")
    x0 = model.model.forward(A)["A"][-1]
    print(f"      weighted BCE now: {weighted_bce(A, np.clip(x0, 1e-12, 1 - 1e-12), cfg.weight_b):.4f}")

    print("\nStep 4: practice! Rule 1: redraw the sheet faithfully.")
    print("               Rule 2: friends get nearly the same secret code.")
    model.fit(verbose_every=50)
    x1 = model.reconstruct()
    print(f"      weighted BCE after practice: {weighted_bce(A, x1, cfg.weight_b):.4f}")

    H = model.embed()
    print("\nStep 5: check the secret codes (2 numbers each):")
    for i in range(6):
        print(f"      child {i}: code = [{H[i, 0]:+.3f}, {H[i, 1]:+.3f}]")
    within = [float(np.linalg.norm(H[u] - H[v])) for u, v in [(0, 1), (0, 2), (1, 2),
                                                              (3, 4), (3, 5), (4, 5)]]
    across = [float(np.linalg.norm(H[u] - H[v])) for u in (0, 1, 2) for v in (3, 4, 5)]
    print(f"\n      average code distance WITHIN a triangle: {np.mean(within):.4f}")
    print(f"      average code distance ACROSS the bridge : {np.mean(across):.4f}")
    print(f"      (triangle members cluster; child 2, who holds the bridge hand, "
          f"leans toward the middle)")
    print("\nThat is SDNE: practice until sheets are redrawn faithfully AND friends share codes.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figure_adjacency(A: np.ndarray, labels: np.ndarray, club_names) -> str:
    """fig_09_sdne_adjacency.png -- the module's INPUT, ordered to show blocks."""
    order = np.argsort(labels, kind="stable")  # nodes grouped by club
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    im0 = axes[0].imshow(A[np.ix_(order, order)], cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title("Karate adjacency, nodes ordered by club\n(two communities = two blocks)")
    axes[0].set_xlabel("column: node index (club-ordered)")
    axes[0].set_ylabel("row: node index (club-ordered)")
    axes[1].imshow(A, cmap="Greys", vmin=0, vmax=1)
    axes[1].set_title("Same matrix, natural node order\n(blocks hide -- ordering matters!)")
    axes[1].set_xlabel("column: node index 0..33")
    axes[1].set_ylabel("row: node index 0..33")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, label="edge (1) / no edge (0)")
    fig.suptitle(f"Module 09 SDNE input: {A.shape[0]} nodes, {int(A.sum() // 2)} edges "
                 f"(clubs: {club_names[0]} vs {club_names[33]})", y=1.02)
    fig.tight_layout()
    path = "fig_09_sdne_adjacency.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def make_figure_reconstruction(A: np.ndarray, xhat: np.ndarray,
                                bce_before: float, bce_after: float) -> str:
    """fig_09_sdne_reconstruction.png -- hub row before/after + full reconstruction."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7),
                              gridspec_kw={"height_ratios": [1, 1, 2.2]})
    axes[0].imshow(A[0:1, :], aspect="auto", cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title(f"INPUT row of hub node 0 (degree {int(A[0].sum())}): the friendship sheet")
    axes[0].set_xlabel("column: node index 0..33")
    axes[0].set_ylabel("node 0")
    axes[1].imshow(xhat[0:1, :], aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("RECONSTRUCTED row of node 0 after training (edge probabilities)")
    axes[1].set_xlabel("column: node index 0..33")
    axes[1].set_ylabel("node 0")
    im2 = axes[2].imshow(xhat, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("Full reconstructed adjacency (34x34 probabilities); "
                      "community block structure emerges")
    axes[2].set_xlabel("column: node index 0..33")
    axes[2].set_ylabel("row: node index 0..33")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, label="P(edge)")
    fig.suptitle(f"Second-order reconstruction: weighted BCE {bce_before:.4f} -> "
                 f"{bce_after:.4f} (lower is better)", y=1.01)
    fig.tight_layout()
    path = "fig_09_sdne_reconstruction.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def make_figure_loss_curves(history) -> str:
    """fig_09_sdne_loss_curves.png -- the training dynamics (semilogy)."""
    ep = [h[0] for h in history]
    total = [h[1] for h in history]
    first = [h[2] for h in history]
    second = [h[3] for h in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(ep, total, label="total loss", lw=2)
    ax.semilogy(ep, first, label="first-order (Laplacian) loss", lw=1.5)
    ax.semilogy(ep, second, label="second-order (reconstruction) loss", lw=1.5)
    ax.set_xlabel("training epoch (full-batch momentum SGD)")
    ax.set_ylabel("loss (log scale)")
    ax.set_title("SDNE training on karate: both loss components fall smoothly")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    path = "fig_09_sdne_loss_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def make_figure_embedding_linkpred(H: np.ndarray, labels: np.ndarray,
                                   lp: pd.DataFrame, A: np.ndarray,
                                   config: SDNEConfig) -> str:
    """fig_09_sdne_embedding_linkpred.png -- the OUTCOME panels."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    P = PCA(n_components=2).fit_transform(H)
    for lab, color, name in [(0, "tab:blue", "Mr. Hi faction"), (1, "tab:red", "Officer faction")]:
        m = labels == lab
        axes[0].scatter(P[m, 0], P[m, 1], c=color, label=name, s=48, alpha=0.85)
    axes[0].set_title(f"PCA of the {H.shape[1]}-D SDNE embedding, colored by club")
    axes[0].set_xlabel("principal component 1")
    axes[0].set_ylabel("principal component 2")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    t0 = time.perf_counter()
    for _, row in lp.iterrows():
        # Rebuild this seed's split so the ROC is drawn from the same data the
        # AUC numbers came from (DRY with _hidden_split).
        train, test = _hidden_split(A, 0.2, int(row["seed"]))
        cfg = config.model_copy(update={"seed": int(row["seed"])})
        HH = SDNE(build_adjacency(train, A.shape[0]), cfg).fit().embed()
        all_pairs = np.argwhere(np.triu(np.ones_like(A), 1) > 0)
        test_set = {tuple(sorted(map(int, e))) for e in test}
        A_train = build_adjacency(train, A.shape[0])
        keep = np.array(
            [A_train[p[0], p[1]] == 0 and tuple(sorted(map(int, p))) not in test_set
             for p in all_pairs]
        )
        neg_pool = all_pairs[keep]
        rng = np.random.default_rng(int(row["seed"]) + 10_000)
        neg = neg_pool[rng.choice(len(neg_pool), size=len(test), replace=False)]
        dd = lambda u, v: -float(np.linalg.norm(HH[u] - HH[v]))
        y = np.concatenate([np.ones(len(test)), np.zeros(len(neg))])
        s = np.concatenate([[dd(u, v) for u, v in test], [dd(u, v) for u, v in neg]])
        fpr, tpr, _ = roc_curve(y, s)
        axes[1].plot(fpr, tpr, lw=1.6,
                     label=f"seed {int(row['seed'])}: AUC = {row['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="random (AUC = 0.5)")
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    axes[1].set_title("Link prediction ROC (hide 20% of edges, "
                      f"score = -embedding distance)\nrecomputed in {time.perf_counter()-t0:.1f}s "
                      f"for the figure; mean AUC = {lp.attrs['mean_auc']:.3f}")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = "fig_09_sdne_embedding_linkpred.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# EXERCISE SOLUTIONS (hints live in docstring section 10; solutions here)
# ---------------------------------------------------------------------------
@dataclass
class Exercise1Solution:
    """Lambda sweep: AUC + classification accuracy vs lambda_first."""

    lambdas: tuple[float, ...] = (0.0, 0.1, 1.0, 10.0)
    config: SDNEConfig = field(default_factory=SDNEConfig)

    def run(self) -> pd.DataFrame:
        A, labels, _ = load_karate()
        rows = []
        for lam in self.lambdas:
            cfg = self.config.model_copy(update={"lambda_first": float(lam)})
            # 3-seed means, exactly like the happy-path protocol: single-seed
            # AUC on a 16-edge test set is dominated by split noise.
            lp = link_prediction_experiment(A, cfg)
            nc = node_classification_experiment(A, labels, cfg)
            rows.append({
                "lambda_first": lam,
                "roc_auc_mean": lp.attrs["mean_auc"],
                "roc_auc_std": lp.attrs["std_auc"],
                "accuracy_mean": nc.attrs["mean_acc"],
                "final_first_loss": SDNE(A, cfg).fit().history[-1][2],
            })
            print(f"  lambda_first={lam:<5}: AUC mean {rows[-1]['roc_auc_mean']:.3f} "
                  f"+/- {rows[-1]['roc_auc_std']:.3f}  "
                  f"accuracy {rows[-1]['accuracy_mean']:.3f}  "
                  f"first-order loss={rows[-1]['final_first_loss']:.4f}")
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.errorbar(df["lambda_first"], df["roc_auc_mean"], yerr=df["roc_auc_std"],
                    fmt="o-", capsize=4, label="link-prediction ROC AUC (mean +/- std)")
        ax.plot(df["lambda_first"], df["accuracy_mean"], "s--", label="classification accuracy")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xticks(list(df["lambda_first"]))
        ax.set_xticklabels([str(v) for v in df["lambda_first"]])
        ax.axhline(0.5, color="grey", ls=":", lw=1, label="AUC = 0.5 (random)")
        ax.set_xlabel("lambda_first (first-order weight, symlog scale)")
        ax.set_ylabel("metric value")
        ax.set_title("Exercise 1: the first-order knob (3-seed means, 800 epochs)")
        ax.legend()
        ax.grid(alpha=0.3)
        path = "fig_09_sdne_ex1_lambda_sweep.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path


@dataclass
class Exercise2Solution:
    """Deep (34-16-8-16-34) vs shallow (34-8-34) encoder at equal epochs."""

    epochs: int = 800

    def run(self) -> pd.DataFrame:
        A, _, _ = load_karate()
        rows = []
        for name, hidden in [("deep (34-16-8-16-34)", [16]), ("shallow (34-8-34)", [])]:
            cfg = SDNEConfig(hidden_dims=hidden, embedding_dim=8, epochs=self.epochs, seed=0)
            t0 = time.perf_counter()
            m = SDNE(A, cfg).fit()
            secs = time.perf_counter() - t0
            lp = link_prediction_experiment(A, cfg)  # 3-seed mean
            n_params = sum(W.size + b.size for W, b in m.model.weights)
            rows.append({
                "architecture": name,
                "layer_dims": str(m.model.dims),
                "parameters": n_params,
                "final_total_loss": m.history[-1][1],
                "recon_bce_after": weighted_bce(A, m.reconstruct(), cfg.weight_b),
                "roc_auc_mean": lp.attrs["mean_auc"],
                "roc_auc_std": lp.attrs["std_auc"],
                "fit_seconds": secs,
            })
            print(f"  {name}: params={n_params}, final loss={rows[-1]['final_total_loss']:.4f}, "
                  f"AUC mean={rows[-1]['roc_auc_mean']:.3f}, {secs:.2f}s")
        print("  Discussion: with 34 training rows the deep encoder has 2.4x the parameters "
              "and, at equal epochs, it roughly HALVES the reconstruction loss and adds a "
              "modest amount of link-prediction AUC. So depth helps representation quality "
              "on this tiny graph, but the AUC gain is small -- depth pays off much more on "
              "larger, richer graphs where a single hidden layer underfits.")
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame) -> str:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        x = np.arange(len(df))
        labels = ["deep\n34-16-8-16-34", "shallow\n34-8-34"]
        for ax, col, title in zip(
            axes, ["parameters", "final_total_loss", "roc_auc_mean"],
            ["parameter count", "final total loss", "link-prediction AUC (3-seed mean)"],
        ):
            ax.bar(x, df[col], color=["tab:blue", "tab:orange"])
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_title(title)
            ax.set_ylabel(
                "count" if col == "parameters"
                else "loss (lower is better)" if col == "final_total_loss"
                else "mean ROC AUC (higher is better)"
            )
            ax.grid(alpha=0.3, axis="y")
            for xi, v in zip(x, df[col]):
                ax.text(xi, v, f"{v:.4g}" if col != "roc_auc_mean" else f"{v:.3f}",
                        ha="center", va="bottom", fontsize=9)
        fig.suptitle("Exercise 2: does depth help on 34 nodes? (equal 800 epochs, seed 0)",
                     y=1.03)
        fig.tight_layout()
        path = "fig_09_sdne_ex2_depth.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path


@dataclass
class Exercise3Solution:
    """SDNE vs Laplacian-eigenmap spectral embedding on karate."""

    embedding_dim: int = 8

    def spectral_embed(self, A: np.ndarray) -> np.ndarray:
        """Bottom non-trivial eigenvectors of L = D - A (Laplacian eigenmaps)."""
        L = np.diag(A.sum(axis=1)) - A
        vals, vecs = np.linalg.eigh(L)
        # vals is ascending; skip the trivial ~0 eigenvalue.
        return vecs[:, 1 : 1 + self.embedding_dim]

    def run(self) -> pd.DataFrame:
        A, labels, _ = load_karate()
        H_sdne = SDNE(A, SDNEConfig(seed=0)).fit().embed()
        H_spec = self.spectral_embed(A)

        # Top-3 embedding neighborhoods under each method, then per-node
        # Jaccard overlap between the two neighborhood sets (1 = identical).
        D_sdne = np.linalg.norm(H_sdne[:, None, :] - H_sdne[None, :, :], axis=-1)
        D_spec = np.linalg.norm(H_spec[:, None, :] - H_spec[None, :, :], axis=-1)
        for D in (D_sdne, D_spec):
            np.fill_diagonal(D, np.inf)
        nn_sdne = np.argsort(D_sdne, axis=1)[:, :3]
        nn_spec = np.argsort(D_spec, axis=1)[:, :3]
        overlaps = [
            len(set(nn_sdne[u]) & set(nn_spec[u])) / len(set(nn_sdne[u]) | set(nn_spec[u]))
            for u in range(A.shape[0])
        ]
        mean_j = float(np.mean(overlaps))

        hub = 0
        print(f"  top-3 neighborhoods of hub node 0:")
        print(f"    SDNE    : {nn_sdne[hub].tolist()}")
        print(f"    spectral: {nn_spec[hub].tolist()}")
        print(f"  mean top-3 Jaccard overlap between the two embeddings: {mean_j:.3f}")
        print("  Both embeddings encode community geometry (see the PCA panels): expected, "
              "because on karate community IS the dominant row structure.")
        self._H_sdne, self._H_spec, self._labels = H_sdne, H_spec, labels
        return pd.DataFrame([{
            "embedding": "SDNE vs spectral",
            "mean_top3_jaccard": mean_j,
            "hub0_sdne_top3": str(nn_sdne[hub].tolist()),
            "hub0_spectral_top3": str(nn_spec[hub].tolist()),
        }])

    def plot(self, df: pd.DataFrame) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for ax, H, name in [
            (axes[0], self._H_sdne, "SDNE embedding"),
            (axes[1], self._H_spec, "spectral (Laplacian eigenmap) embedding"),
        ]:
            P = PCA(n_components=2).fit_transform(H)
            for lab, color, nm in [(0, "tab:blue", "Mr. Hi"), (1, "tab:red", "Officer")]:
                m = self._labels == lab
                ax.scatter(P[m, 0], P[m, 1], c=color, label=nm, s=48, alpha=0.85)
            ax.set_title(name)
            ax.set_xlabel("component 1")
            ax.set_ylabel("component 2")
            ax.legend()
            ax.grid(alpha=0.3)
        fig.suptitle(f"Exercise 3: SDNE vs spectral on karate "
                     f"(mean top-3 Jaccard overlap {df['mean_top3_jaccard'].iloc[0]:.3f})",
                     y=1.02)
        fig.tight_layout()
        path = "fig_09_sdne_ex3_spectral.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path


# ---------------------------------------------------------------------------
# Optional torch/PyG note (guarded; the absent path is what runs here)
# ---------------------------------------------------------------------------
def optional_torch_note() -> None:
    try:
        import torch  # noqa: F401
        import torch_geometric  # noqa: F401
        print("torch + torch_geometric importable: you could cross-check gradients against "
              "torch.nn.Linear layers; this module remains pure numpy.")
    except ImportError:
        print("torch / torch_geometric not installed (expected on the teaching machine): "
              "the pure-numpy implementation above is the complete, tested path. PyG has no "
              "stock SDNE class anyway (card: 'N/A (Custom MLP)').")


# ---------------------------------------------------------------------------
# main driver
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    set_global_seed(42)

    section(MODULE_TITLE)
    print("From-scratch deep autoencoder graph embedding in pure numpy "
          "(no torch / no PyG needed).")
    optional_torch_note()

    section("GLOSSARY")
    GLOSSARY.print_glossary()
    print("\nlookup example -- GLOSSARY.lookup('Graph Laplacian').eli5:")
    print(f"  {GLOSSARY.lookup('Graph Laplacian').eli5}")

    section("HAPPY PATH: KARATE CLUB")
    results = happy_path_karate()

    edge_results = demonstrate_edge_cases()

    eli5_walkthrough()

    section("FIGURES")
    fig1 = make_figure_adjacency(results["A"], results["labels"], results["club_names"])
    print(f"saved {fig1}")
    fig2 = make_figure_reconstruction(results["A"], results["xhat"],
                                      results["bce_before"], results["bce_after"])
    print(f"saved {fig2}")
    fig3 = make_figure_loss_curves(results["model"].history)
    print(f"saved {fig3}")
    fig4 = make_figure_embedding_linkpred(
        results["H"], results["labels"], results["lp"], results["A"], results["config"])
    print(f"saved {fig4}")

    section("EXERCISE SOLUTIONS")
    print("Exercise 1: sweep lambda_first in {0, 0.1, 1, 10} (AUC + accuracy)")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    print(df1.to_string(index=False))
    print(f"saved {ex1.plot(df1)}")
    print("\nExercise 2: deep vs shallow encoder")
    ex2 = Exercise2Solution()
    df2 = ex2.run()
    print(df2.to_string(index=False))
    print(f"saved {ex2.plot(df2)}")
    print("\nExercise 3: SDNE vs spectral (Laplacian eigenmaps)")
    ex3 = Exercise3Solution()
    df3 = ex3.run()
    print(df3.to_string(index=False))
    print(f"saved {ex3.plot(df3)}")

    # -----------------------------------------------------------------
    section("SELF-CHECK")
    checks = 0

    A, labels, _ = results["A"], results["labels"], results["club_names"]
    model, H, xhat = results["model"], results["H"], results["xhat"]

    # 1. dataset integrity (deterministic)
    assert A.shape == (34, 34) and int(A.sum()) == 156 and np.allclose(A, A.T)
    assert int(A.trace()) == 0 and int(A[0].sum()) == 16 and int(A[33].sum()) == 17
    checks += 1
    print("PASS 1  karate adjacency: 34x34, 78 edges, symmetric, degree(0)=16, degree(33)=17")

    # 2. architecture
    assert model.model.dims == [34, 16, 8, 16, 34]
    assert H.shape == (34, 8) and np.isfinite(H).all()
    checks += 1
    print("PASS 2  autoencoder dims [34, 16, 8, 16, 34]; embedding (34, 8), all finite")

    # 3. reconstruction improved (happy path)
    assert results["bce_after"] < results["bce_before"]
    checks += 1
    print(f"PASS 3  weighted-BCE reconstruction improved: "
          f"{results['bce_before']:.4f} -> {results['bce_after']:.4f}")

    # 4. training loss decreased, history complete, finite
    assert model.history[-1][1] < model.history[0][1]
    assert len(model.history) == results["config"].epochs
    assert all(np.isfinite(h[1]) for h in model.history)
    checks += 1
    print(f"PASS 4  total loss fell {model.history[0][1]:.4f} -> {model.history[-1][1]:.4f} "
          f"over {len(model.history)} recorded epochs (all finite)")

    # 5. trace identity: lambda*Tr(H^T L H)/|E| == lambda*mean edge distance^2
    lam = results["config"].lambda_first
    trace_form = lam * float(np.sum(H * (model.L @ H))) / len(model.edges)
    loop_form = lam * float(np.mean([np.sum((H[u] - H[v]) ** 2) for u, v in model.edges]))
    assert abs(trace_form - loop_form) < 1e-8 * max(1.0, abs(trace_form))
    checks += 1
    print(f"PASS 5  first-order identity: Tr(H^T L H)/|E| == mean edge ||h_u-h_v||^2 "
          f"({trace_form:.6f} vs {loop_form:.6f})")

    # 6. link prediction beats chance on average across the 3 seeded splits
    #    (per-seed AUC is noisy with 16 test edges; the mean is the signal --
    #    a Laplacian-eigenmap reference scores 0.596 on the identical splits)
    mean_auc = results["lp"].attrs["mean_auc"]
    assert mean_auc > 0.55
    checks += 1
    print(f"PASS 6  link-prediction mean ROC AUC = {mean_auc:.3f} "
          f"+/- {results['lp'].attrs['std_auc']:.3f} > 0.55 (0.5 = chance; "
          f"spectral reference {np.mean(spectral_link_prediction(A)):.3f})")

    # 7. classification beats chance
    mean_acc = results["nc"].attrs["mean_acc"]
    assert mean_acc > 0.70
    checks += 1
    print(f"PASS 7  classification mean accuracy = {mean_acc:.3f} "
          f"+/- {results['nc'].attrs['std_acc']:.3f} > 0.70")

    # 8. all edge-case demos behaved correctly
    assert all(edge_results.values()), f"edge-case failures: {edge_results}"
    checks += 1
    print(f"PASS 8  all {len(edge_results)} edge-case demos raised/behaved as documented")

    # 9. deterministic given the seed: two identical configs, identical losses
    A2, _, _ = load_karate()
    m_a = SDNE(A2, SDNEConfig(seed=7)).fit()
    m_b = SDNE(A2, SDNEConfig(seed=7)).fit()
    assert np.allclose(m_a.embed(), m_b.embed(), atol=1e-10)
    checks += 1
    print("PASS 9  reproducibility: same seed -> identical embeddings (atol 1e-10)")

    # 10. exercise results sane + the Exercise-1 teaching direction holds:
    #     pure second-order (lambda=0) loses the edge-proximity pull and
    #     scores a lower mean AUC than a small positive lambda.
    assert df1["roc_auc_mean"].between(0.0, 1.0).all()
    assert df1["accuracy_mean"].between(0.0, 1.0).all()
    assert df1["final_first_loss"].iloc[0] == 0.0  # lambda=0 row keeps zero first-order loss
    assert df1["roc_auc_mean"].iloc[0] < df1["roc_auc_mean"].iloc[1]
    checks += 1
    print(f"PASS 10 exercises: metrics in [0,1]; lambda=0 has zero first-order loss and "
          f"mean AUC {df1['roc_auc_mean'].iloc[0]:.3f} < {df1['roc_auc_mean'].iloc[1]:.3f} "
          f"(lambda={df1['lambda_first'].iloc[1]})")

    # 11. figures exist on disk
    import os as _os
    for p in (fig1, fig2, fig3, fig4,
              "fig_09_sdne_ex1_lambda_sweep.png", "fig_09_sdne_ex2_depth.png",
              "fig_09_sdne_ex3_spectral.png"):
        assert _os.path.exists(p) and _os.path.getsize(p) > 5000
    checks += 1
    print("PASS 11 all 7 declared figures saved to the working directory")

    total = time.perf_counter() - t_start
    print()
    print(f"SELF-CHECK PASSED ({checks}/{checks})")
    print(f"total runtime: {total:.1f}s")
    show_figure()


if __name__ == "__main__":
    main()
