# =============================================================================
# 10_struc2vec.py -- Graph Learning Module 10 of 10
# Series   : Graph ML Learning Module Series (from-scratch, pure numpy)
# Card     : struc2vec: Learning Node Representations from Structural Identity
#            (Ribeiro, Saverese & Figueiredo, 2017)
# Purpose  : A faithful-but-simplified, fully self-contained struc2vec:
#            k-hop degree-ring DTW distances -> multilayer similarity graph
#            -> biased walks -> skip-gram embeddings, in pure numpy, plus the
#            "twins" experiment that proves structural identity beats
#            graph distance, and a homophily (DeepWalk-style) baseline.
# Usage    : python3 10_struc2vec.py   (from the graph_learning_modules directory)
# =============================================================================
"""
Module 10 -- struc2vec: Structural Role Embeddings (2017)

Technical card metadata:
    - id           : 10
    - tier         : "1 - Scratch / Classical Graph Foundations"
    - name         : Struc2Vec
    - year         : 2017
    - category     : Structural Role Embedding
    - core_mechanism: "Constructs a multilayer graph based on k-hop degree
      sequence similarity to embed structurally equivalent nodes close
      together regardless of distance."
    - PyG class    : N/A (Custom) -- there is no stock torch_geometric
      class for struc2vec; the reference implementations are custom
      pipelines. This module therefore ships the whole pipeline in numpy.
      If torch/torch_geometric happen to be importable, a short
      informational note prints; on the teaching machine they are absent
      and the pure-numpy path is the one that runs.

Installation:
    pip install numpy pandas scipy scikit-learn matplotlib networkx pydantic

Usage:
    python3 10_struc2vec.py

Design Principles (mirrored from the BPE exemplar module):
    - DRY: one adjacency loader, one DTW function, one multilayer walk
      engine, ONE SkipGramTrainer shared by struc2vec AND the DeepWalk-style
      homophily baseline (so the walk strategy is the only difference
      between them), one cosine helper reused by every experiment.
    - Dataclasses for stateful algorithm classes (Struc2Vec,
      SkipGramTrainer, and the three Exercise*Solution classes), with
      trivially callable constructors and sensible defaults.
    - pydantic BaseModel for the configuration object (Struc2VecConfig)
      and for the foundational-concept glossary (Term / Glossary); bad
      hyper-parameters are rejected with helpful messages BEFORE any
      O(n^2) computation starts.
    - Fixed seeds everywhere: set_global_seed(42) in main(); every
      stochastic class takes a seed; stochastic metrics are reported as
      measured values with the protocol that produced them.
    - Self-checks: main() ends with a SELF-CHECK block of assert-based
      invariants and prints "SELF-CHECK PASSED (N/N)".

------------------------------------------------------------------------------
1. Concept Summary (ELI5)
------------------------------------------------------------------------------

Two children on opposite ends of a playground build EXACTLY the same
sandcastle: same number of towers, same number of buckets, same everything
-- except one child's sandcastle sits in the north corner and the other's
in the south corner. If you only ever walk between children who stand next
to each other, you will never notice the two sandcastles match. struc2vec
does something smarter: at several zoom levels it looks at each child's
"neighborhood shape" -- how many friends does this child have, how popular
are those friends, how popular are the friends of those friends -- and
writes down a sorted list of popularity numbers for each zoom level. Two
children whose lists match get a magic teleport rope, no matter how far
apart they stand. Then a game of tag is played where players can hop along
teleport ropes as well as along ordinary neighbor steps, and every place a
player tags gets written in a diary. Children who keep showing up in the
same diary pages -- because their teleport ropes connect them -- must be
playing the same ROLE, so they get nearly identical secret codes. That is
the whole trick: structural equivalence (same shape of neighborhood) is
captured even when graph distance is huge, which ordinary
walk-based methods like DeepWalk fundamentally cannot do.

------------------------------------------------------------------------------
2. Use Cases
------------------------------------------------------------------------------

Use case 1 -- Catching fraud rings across communities. Fraudsters rarely
invent brand-new behavior; they replay a structural role: an account that
briefly touches many merchants, burns through balances, and disappears.
Detection systems built on homophily ("similar nodes are close in the
graph") cluster accounts by community -- the fraudster's neighborhood --
so a fraudster hiding inside a legitimate community looks normal there,
and the same trick in a different community looks like an unrelated event.
struc2vec instead compares k-hop degree rings: the burnt-out account has
the same ring signature as a known-fraud account on the other side of the
network, and the multilayer walk drags their embeddings together. The
practical deployment is a two-stage monitor: nightly role embeddings for
all accounts, plus an alert whenever a new account lands near a known-fraud
role cluster regardless of which community it joined. This module's twins
experiment is the controlled miniature of that claim: two structurally
identical units joined only by a long bridge, where the DeepWalk-style
baseline provably fails to pair the twins while struc2vec succeeds -- the
same separation that makes role-based fraud detection worth its
computational cost. The honest evaluation lesson transfers too: the module
measures the baseline's twin similarity against RANDOM pair similarity, so
the reader can see the baseline treats twins exactly like strangers.

Use case 2 -- Interchangeable infrastructure components. Two substations in
different cities can play the same role in their grids: same number of
incoming feeders, whose own connectivities match at the next zoom level.
Planners want role equivalence because spares, maintenance protocols, and
failure simulations transfer across interchangeable components. Community-
aware embeddings are useless here -- the two substations are in different
continents, hence different communities and huge graph distance. struc2vec
compares degree rings at k = 1, 2, 3 hops, so "3 feeders, each serving 2
distribution nodes, one of which is a leaf" is a fingerprint that matches
across cities. The multilayer construction also degrades gracefully: a
component whose local ring is unremarkable but whose 2-hop ring matches
gets its evidence weighted at that layer. In this module the karate-club
scenario rehearses exactly this analysis: hub node 0 (degree 16) and hub
node 33 (degree 17) sit in OPPOSED communities, yet their layer-1 ring
signatures make 33 the top structural partner of 0 (f_1 = 0.701, the
largest value in node 0's similarity row) -- the infrastructure analyst's
"same component, different city" in miniature. The degree-ring heatmap
figure is the artifact an engineer would actually inspect before trusting
an interchangeability recommendation, and the module prints the full
ranking so the recommendation can be checked by hand rather than taken
on faith.

Use case 3 -- Social roles in organizations: brokers, bridges, hubs.
Sociologists since Burt have argued that who you ARE in a network matters
as much as where you sit: brokers who bridge otherwise disconnected groups
accrue advantages that pure community membership cannot explain. HR
analytics wants to find everyone playing a given role -- but homophily
embeddings cluster by department, so the broker in sales and the broker in
engineering never land together. struc2vec's ring comparison notices that
both connect otherwise-separated clusters: their 1-hop rings contain
nodes from multiple communities, and the pattern persists at deeper zoom
levels. Succession planning uses the result directly: when a key employee
departs, the company searches not for their community neighbors but for
the node with the most similar structural embedding -- the person actually
doing the same job shape. The karate scenario in this module demonstrates
the community/role separation with a metric: the fraction of each node's
top-5 embedding partners that belong to the OTHER club is far higher for
struc2vec (measured 0.465) than for the DeepWalk baseline (0.041),
because role partners cross community lines while homophily partners
almost never do. That cross-club fraction is precisely the "same role,
different department" signal an HR team would buy, and the module also
shows where the signal lives: the layer-1 similarity ranking names the
opposed faction leader as the best structural match for each hub, a
result a community-based analysis is structurally incapable of
producing.

Use case 4 -- Protein function annotation by structural motif. Two proteins
in different organisms can perform the same function because they occupy
the same structural position in their respective interaction networks --
same number of binding partners, whose own connectivity patterns match --
without sharing sequence or community. Annotation transfer by homophily
fails when the two organisms' networks are separate graphs entirely, or
when within one organism the two proteins never co-occur in any pathway.
struc2vec's DTW-based ring comparison was designed for exactly this: DTW
tolerates rings of DIFFERENT LENGTHS by matching one element against
several, so a protein with 6 partners can still be judged structurally
similar to one with 8 if the popularity profiles align. The log-degree
transform (this module implements it, as the paper does) prevents one
mega-hub from dominating the distance. An annotation pipeline embeds the
merged network, then transfers functional labels from annotated proteins
to their top structural partners -- the same read-across logic as the Les
Miserables exercise, which finds the characters whose structural
embeddings sit closest to the protagonist hub Valjean. Biologists get a
ranked candidate list with the structural rationale visible in the ring
heatmaps, and the module's trap-graph exercise states the caution that
comes with it: collapsing each node to a single statistic (its own
degree) makes read-across catastrophically wrong, so the full ring
sequence, not one number, is what carries the signal.

Use case 5 -- Network security: device fingerprints. A security team
fingerprinting an enterprise network does not care which subnet a laptop
sits in; it cares whether the laptop BEHAVES like a laptop -- a handful of
connections to infrastructure servers -- or suddenly like a database
server with dozens of peer connections. That is a structural-role
question, and subnets are communities, so homophily-based anomaly
detectors confuse "new subnet" with "new behavior". struc2vec embeds
devices by their degree rings at several zoom levels: all ordinary laptops
share one role pocket regardless of floor or building, and a compromised
device that starts scanning peers drifts toward the server/multi-peer
role pocket. The multilayer mechanism matters in the attack scenario: a
device whose 1-hop ring still looks laptop-ish but whose 2-hop ring now
reaches dozens of new machines collects its evidence at layer 2, where
the differences live. This module's edge-case section rehearses the
underlying mechanics on tiny graphs (star centers, hermit nodes,
degenerate layers) so the security engineer can reason about what the
walk does when rings go empty or when every node looks identical -- the
failure modes that produce false positives in production. The hermit
demos carry a subtle operational lesson too: two unconnected devices that
talk only to each other end up with near-identical role codes (measured
cosine +0.971 in the karate-plus-hermits case), which is exactly how a
covert pairing should surface in the embedding.

Use case 6 -- Understanding the web graph beyond PageRank. Pages with
identical link shapes play identical roles: pure hubs that link outward to
many low-degree pages, authorities receiving many inbound links, content
farms that replicate one another's linking pattern across a hundred
unrelated topics. Community-aware embeddings cluster pages by topic, so a
content farm about finance and one about travel never meet. struc2vec
compares their degree rings -- and because the farm template produces the
same ring signature in every topic, the farms collapse into one tight
role pocket. Search teams use role embeddings three ways: as ranking
features (role is a topic-independent quality signal), for crawl
prioritization (a page whose role is "hub of fresh leaves" deserves a
different revisit policy), and for spam detection that survives topic
shifts. The twins experiment in this module is the controlled version of
the content-farm story: two identical units that share NO neighborhood
whatsoever, connected only through an innocent-looking bridge, are pulled
to mean cosine +0.905 by struc2vec while the baseline leaves them at
-0.504 -- and the per-pair table plus the asserted direction make the
comparison reproducible. Any team deploying role-based web features
should be able to pass that twins test on their own stack -- this
module's self-check encodes the test so it can be run in CI, the same way
a search-quality gate would.

Use case 7 -- Transport networks: interchanges that play the same part.
A station with three trunk lines and two feeders in Lisbon plays the same
role as its structural twin in Seoul: same connection counts at one hop,
same pattern of busy-ness among its neighbors at two hops. City-to-city
benchmarking wants exactly this equivalence -- "find our city's version of
Shinjuku" -- but the two cities are different graphs, and even within one
city, stations at opposite ends have huge graph distance. struc2vec
handles both obstructions: rings are local descriptions, so cross-graph or
far-apart stations are comparable as long as their sorted degree profiles
match; and the multilayer construction lets the comparison use whatever
zoom level carries signal. Design transfers follow: the passenger-flow
models, signage strategies, and failure drills validated at one
interchange can be proposed for its structural twins, with the ring
heatmap showing exactly which zoom levels support the equivalence. The
karate scenario in this module is the rehearsal: hub 0 and hub 33 are the
two big interchanges of their little network, embedded side by side by
structure even though they are the two FACTION LEADERS -- the most
distant, most opposed nodes in the community sense. When the community
plot and the degree-quartile plot of the embedding disagree, the analyst
has learned the module's central lesson.

Use case 8 -- Molecular chemistry: functional groups as roles. Inside a
molecule graph (atoms = nodes, bonds = edges), an atom's chemistry is
largely its structural role: the carbon in a carbonyl group has a
signature -- one double-bonded oxygen neighbor of degree 1, one or two
carbon neighbors of moderate degree -- that recurs in every molecule
containing that group, at wildly different positions. Reaction prediction
asks "which atom plays the leaving-group role?", and property prediction
benefits from features that say what role each atom plays rather than
where it sits. Homophily embeddings cluster atoms by molecular
neighborhood (which molecule region they are in), blurring the same role
across distant parts of a large molecule or across different molecules
entirely. struc2vec's sorted degree rings at k = 1, 2, 3 capture the local
bonding fingerprint, and DTW's length tolerance lets a 6-neighbor atom
match an 8-neighbor atom whose profile otherwise aligns -- the same
trick the paper's authors demonstrate on protein-role-like structures.
The Les Miserables exercise trains the identical pipeline on a named
network and lists the top structural partners of the hub character,
which is chemically the question "which other atoms are in the same
electronic environment as this one?" asked on a graph the reader can
actually read.

------------------------------------------------------------------------------
3. Questions This Module Answers
------------------------------------------------------------------------------

Conceptual:
    Q1.  What is the difference between HOMOPHILY ("similar nodes are
         nearby") and STRUCTURAL EQUIVALENCE ("similar nodes have the same
         neighborhood shape"), and why does it matter which one your
         embedding captures?
    Q2.  Why can a DeepWalk-style uniform-walk method NEVER (in reasonable
         walk lengths) place far-apart twins close together?
    Q3.  What do the K layers of the multilayer graph mean intuitively
         ("zoom levels"), and what lives at each zoom?
    Q4.  Why compare sorted DEGREE SEQUENCES of k-hop rings instead of
         something richer like raw adjacency rows (as SDNE does)?
    Q5.  What does gamma control, and what happens at gamma -> 0 vs large
         gamma?
    Q6.  Why does the emitted walk contain only NODE IDs, dropping the
         layer the walker was in?
    Q7.  Why does moving between layers NOT emit a new token in the walk?

Practical / Hands-On:
    Q8.  How do I choose K (number of layers) for a given graph, and what
         does the K-sweep exercise show about which similarities survive
         at each K?
    Q9.  How many walks, of what length, are enough on a 14-77 node graph?
    Q10. How do I read the f_k similarity heatmap panels -- what is a
         "role block"?
    Q11. When should I just use DeepWalk instead of struc2vec?

Mathematical:
    Q12. What exactly is the DTW recurrence used here, and why is it the
         right tool when two rings have different lengths?
    Q13. Why f_k(u,v) = exp(-d_k(u,v)/c_k) with c_k the layer's mean
         distance -- and what is defined to happen when c_k = 0 (an
         all-identical layer)?
    Q14. Why take the LOG of degrees before comparing, and why is that
         safe inside rings?
    Q15. What is the full-softmax skip-gram update this module implements,
         and why is it exact but slower than negative sampling?

Debugging & Failure Modes:
    Q16. What happens when a node's k-hop ring is EMPTY (k exceeds its
         eccentricity), and what policy did we choose for one-empty vs
         both-empty?
    Q17. What happens when an entire layer's pairwise distances are all
         zero (e.g., K larger than the diameter), and why does the layer
         then degenerate to "everyone is similar to everyone"?
    Q18. What happens when a walk state has NO candidates (isolated node
         at K=1), and what is the documented fallback?
    Q19. My similarity matrix is all ones -- what did I set wrong?
         (answer: K much larger than the diameter)

Evaluation:
    Q20. How does the twins experiment PROVE the structural claim, and
         what measurement would falsify it?

------------------------------------------------------------------------------
4. Assumptions
------------------------------------------------------------------------------

Environment (verified on the teaching machine, not guessed):
    - Python 3.12.16 on Linux x86_64, headless (no DISPLAY).
    - numpy 2.1.3, pandas 2.2.3, scipy 1.14.1, scikit-learn 1.5.2,
      matplotlib 3.9.2, networkx 3.6.1, pydantic 2.12.5.
    - torch / torch_geometric are NOT installed and are never imported as
      hard dependencies; an optional informational note appears only behind
      a try/except ImportError guard.

Interpretation choices and EVERY simplification vs. the 2017 struc2vec
paper (stated, never silently guessed):
    A1. EXACTLY-k RINGS. The task brief (and the common implementation
        reading) defines R_k(u) as the sorted degrees of nodes at EXACTLY k
        hops from u (a BFS ring), EXCLUDING u itself. The paper's prose
        says "within k hops", which would include u at k >= 1. We follow
        the brief: rings are exactly-k BFS shells. Consequences, stated:
        u's OWN degree never enters its own ring; it only enters the rings
        of u's neighbors (as their ring member). Disconnected nodes never
        appear in each other's rings (BFS distance undefined), so their
        similarity rests entirely on their own components' ring patterns.
    A2. LOG TRANSFORM. Ring degrees are log-transformed (np.log) before
        DTW, as in the paper, to dampen hub dominance: |log 2 - log 4| is
        much smaller than |2 - 4|. Rings only contain reachable nodes,
        whose degree is >= 1, so plain log is finite; we still clip with
        np.maximum(deg, 1) as cheap insurance (documented; it changes
        nothing on valid rings). use_log=True by default; setting it to
        False gives raw-degree comparison (a knob learners can play with).
    A3. DTW. Exact dynamic-programming DTW on the two ascending-sorted
        (log-)degree sequences with cost |a_i - b_j| and the classic
        recurrence D[i,j] = cost + min(D[i-1,j], D[i,j-1], D[i-1,j-1]).
        Each DP row is computed with a running-minimum prefix-scan
        identity (code comment explains the algebra) so the Python loop
        runs over rows, not cells -- needed to keep all-pairs DTW inside
        the runtime budget. DTW tolerates rings of different lengths
        (one element may match several), which raw elementwise difference
        cannot -- that is Exercise 2's point.
    A4. NORMALIZATION c_k. f_k(u,v) = exp(-d_k(u,v)/c_k) where c_k is the
        MEAN of the layer's pairwise distances over the pairs that were
        computed (skipped pairs excluded). If c_k = 0 (every computed
        pair is identical -- e.g., K beyond the diameter, or an edgeless
        graph), the exponential is undefined; we then define f_k = 1 for
        pairs with d = 0 and 0 otherwise, which on such layers means "all
        computed pairs are maximally similar". Documented behavior, and it
        is mathematically the exp(-d/c) limit for identical pairs.
    A5. EMPTY-RING POLICY. If BOTH rings are empty (both nodes have nobody
        at exactly k hops), d_k = 0: "no evidence of difference" -- two
        hermit nodes are therefore maximally structurally similar, which
        is arguably CORRECT since they have identical (empty) structure.
        (Embedding nuance, demonstrated in the edge cases: hermits inside a
        REAL graph converge to near-identical embeddings because their only
        co-occurrence is each other; in a PURE all-hermit graph the
        skip-gram has no anchoring structure, so embedding cosines there
        are uninformative even though the layers say f = 1.)
        If EXACTLY ONE ring is empty, the pair is SKIPPED at that layer
        (f_k = 0): "no similarity evidence at this scale". Consequence:
        a star center (empty 2-hop ring) has no layer-2 similarity edges
        to leaves; it must exercise inter-layer moves or layer-1 edges.
        Both policies are demonstrated in the edge-case section.
    A6. SELF-EXCLUSION. f_k(u,u) would be exp(0) = 1 and would let a walk
        stall on its own node forever; the diagonal of every F_k is set to
        0 so intra-layer moves always go to a DIFFERENT node.
    A7. INTER-LAYER WEIGHT = PLAIN gamma (the brief's sanctioned
        simplification). From state (u,k), the candidate moves are: every
        v with f_k(u,v) > 0 (weight f_k(u,v)), plus "go up" (weight gamma,
        if k < K) and "go down" (weight gamma, if k > 1). Effect: the
        probability of leaving the layer is gamma * n_directions /
        (W_{u,k} + gamma * n_directions) with W_{u,k} = total similarity
        mass of u at layer k, so walks naturally LINGER in layers where u
        has strong similarity evidence, and gamma is a direct
        "restlessness" knob (gamma -> 0 pins walks to layer 1; large gamma
        roams layers). The paper ties the inter-layer weight to w_{u,k}
        (the similarity mass), which modulates restlessness per node; we
        use the plain-gamma version and note that lingering still emerges
        from the W term in the denominator.
    A8. WALK PROTOCOL. Walks start at (u, k) for EVERY node u and EVERY
        layer k ("walks per node per layer", per the brief). Walk length
        is counted in EMITTED tokens. A layer change emits NO token (the
        node did not change -- only the zoom did); the loop is capped at
        4 * walk_length steps so pathological layer-bouncing cannot livelock
        (documented; practically never hit). If a state has zero total
        weight (no similar partners AND no layer change available, e.g.,
        an isolated node at K=1), the documented fallback is a uniform
        random GRAPH-neighbor hop; if the node has no graph neighbors at
        all, the walk terminates early. Emitted tokens are bare node IDs;
        the layer is dropped from the token stream, as in the paper.
    A9. SKIP-GRAM. Full softmax over the vocabulary (no negative
        sampling): minibatch SGD, symmetric window, constant learning
        rate, embeddings = the input embedding matrix. This is slower per
        step than word2vec's sampled softmax but EXACT and simple; at
        vocab <= 77 it is instant. Constant lr (no decay) documented.
        epochs defaults to 40, TUNED HERE (measured): 8 epochs leaves twin
        cosines at ~0.2 (undertrained); 40 epochs at lr=0.05 reaches
        ~0.9-0.98; larger lr (0.1-0.5) DEGRADES the tiny-corpus training
        (overshoot), so lr stays 0.05.
    A10. HOMOPHILY BASELINE. The DeepWalk-style baseline is uniform random
        walks on the ORIGINAL graph fed through the SAME SkipGramTrainer,
         with the SAME total number of walks (num_walks * K per node) so
         token budgets match. The ONLY difference from struc2vec is the
         walk strategy -- which is the fair way to isolate what the
         multilayer machinery buys.
    A11. SKIPPED PAPER OPTIMIZATIONS. The paper's scalability tricks
         (compressing the graph by degree-ordering, OPTICS-based
         hierarchical compression, approximate DTW) are NOT implemented:
         they exist for graphs with thousands of nodes, and this module
         runs n <= 77 (twins 14, karate 34, Les Miserables 77). All-pairs
         DTW at K layers is O(K n^2 d^2) with d the ring size -- fine at
         this scale, documented as the complexity note.
    A12. ADJACENCY FORMAT. Undirected, unweighted, binary, symmetric,
         square; self-loops dropped (diagonal zeroed). Isolated nodes and
         even edgeless graphs are ALLOWED (see A5 for the semantics);
         weighted inputs raise ValueError; wrong container types raise
         TypeError. An edgeless graph is degenerate but well-defined here
         (every ring empty, every computed pair identical -> f = 1).
    A13. EVALUATION PROTOCOL AND ITS HONEST LIMITS. The twins claim is
         measured as the mean cosine of the 7 reflection-twin pairs (and of
         the 6 "far twins" at graph distance >= 3) under both methods.
         Two noise floors are reported: the CROSS-ROLE mean (pairs from
         different role groups -- the honest floor) and a plain random
         non-twin sample, which we explicitly note is INFLATED because many
         non-twin pairs share a role (all 8 spokes are mutually
         structurally identical). The direction (struc2vec twins > baseline
         twins) is ASSERTED, as is 6-of-7 individual pairs: pair (11,12)
         are DIRECT NEIGHBORS on the bridge -- the one pair a homophily
         method can also find -- and their near-tie is printed, not hidden.
         For karate we assert what the method actually delivers: the
         layer-1 similarity f_1 ranks the OPPOSED hub 33 as node 0's top
         structural partner (deterministic), and the embedding's role
         signal is quantified by the cross-club fraction of top-5 partners
         (struc2vec far above baseline). We do NOT claim a high embedding
         cosine(0, 33): on this asymmetric 34-node graph, skip-gram
         similarity is shared-CONTEXT similarity, the hubs' broader context
         clouds differ (deep k-rings are community-flavored at this
         scale), and the measured cosine stays negative -- stated openly in
         the output and discussed as the module's most instructive nuance.
         The symmetric twins graph is where structural identity becomes
         embedding identity.
    A14. LES MISERABLES INDEXING. Exercise 3 maps node names to indices by
         SORTED name for determinism, uses K = 3 with reduced walk counts
         (num_walks = 6) for runtime, and reports names.
    A15. SEEDING. One seed per config drives the walk RNG and the
         skip-gram RNG (np.random.default_rng); identical seeds reproduce
         identical embeddings bit-for-bit (asserted in SELF-CHECK).

------------------------------------------------------------------------------
5. Source Datasets
------------------------------------------------------------------------------

Dataset 1: Zachary's Karate Club.
    - Name/origin: W. W. Zachary, "An Information Flow Model for Conflict
      and Fission in Small Groups", J. Anthropological Research 33,
      452-473 (1977). Obtained via networkx.karate_club_graph(), bundled
      with NetworkX (BSD-3 licensed package).
    - Size/schema: 34 nodes, 78 undirected edges, node attribute "club" in
      {"Mr. Hi", "Officer"} (17 each). Labels mapped "Mr. Hi" -> 0,
      "Officer" -> 1. Verified facts used here: degree(0) = 16,
      degree(33) = 17, diameter = 5, radius = 3. License: BSD-3 via
      NetworkX; classic public academic benchmark.

Dataset 2: Les Miserables co-occurrence network.
    - Name/origin: D. E. Knuth, "The Stanford GraphBase: A Platform for
      Combinatorial Computing", ACM Press (1993). Obtained via
      networkx.les_miserables_graph(), bundled with NetworkX (BSD-3).
    - Size/schema: 77 nodes (character names, e.g., 'Valjean'), 254
      undirected weighted edges (co-occurrence counts; weights IGNORED
      here, binarized, documented). Verified: 'Valjean' has degree 36,
      the largest. License: BSD-3 via NetworkX; data compiled by Knuth
      from Victor Hugo's novel.

Dataset 3: synthetic graphs (in-file generators, deterministic schemas).
    - twins_graph(): 14 nodes / 25 edges. Nodes 0-4 clique A (0 = bridge
      attachment), 5-9 clique B (5 = attachment), 10-13 the bridge path
      0-10-11-12-13-5. Fully deterministic (no RNG involved; the "fixed
      seed" is trivially the construction itself). Reflection twin pairs
      (with graph distances): (0,5)=5, (1,6)=7, (2,7)=7, (3,8)=7, (4,9)=7,
      (10,13)=3, (11,12)=1 -- note (11,12) are DIRECT NEIGHBORS on the
      bridge, so they are the one pair a homophily method can also pair;
      far twins (graph distance >= 3) are the first six.
    - star_clique_trap_graph() (Exercise 2): 11 nodes. Node 0 = star
      center (leaves 1-4), node 5 = 5-clique member (mates 6-9), joined by
      path 0-10-5. deg(0) = deg(5) = 5 with different rings -- the trap.
    - hermit/star toys in the edge cases and eli5_walkthrough(): schemas
      printed inline by the code.

------------------------------------------------------------------------------
6. Working Code Map
------------------------------------------------------------------------------

Below the docstring (this section is the code map for section 6 of the
module document):

    - set_global_seed / section / show_figure : shared printing + seeding.
    - Term / Glossary (pydantic)             : jargon registry with
                                               print_glossary() + lookup().
    - Struc2VecConfig (pydantic)             : K, gamma, num_walks,
                                               walk_length, use_log,
                                               distance_mode, dim, window,
                                               epochs, lr, batch_size,
                                               seed; validators (gamma > 0,
                                               walk_length >= 2, K >= 1,
                                               distance_mode in
                                               {"dtw","degree"}, ...).
    - build_adjacency / binarize / load_karate / load_les_miserables :
                                               graph plumbing (DRY).
    - bfs_distances(A)                       : all-pairs hop counts.
    - dtw_distance(a, b)                     : exact DTW, row-scan
                                               vectorized; 0 for two empty
                                               sequences, inf for one.
    - cosine_matrix(E)                       : pairwise cosine similarities.
    - Struc2Vec (dataclass)                  : validates input, builds the
                                               K similarity layers (with a
                                               sequence-pair DTW cache),
                                               samples biased multilayer
                                               walks, trains the shared
                                               skip-gram, exposes embed().
    - uniform_walks(A, ...)                  : DeepWalk-style baseline
                                               walk generator.
    - SkipGramTrainer (dataclass)            : full-softmax skip-gram,
                                               shared by struc2vec AND the
                                               baseline (DRY).
    - twins_graph / star_clique_trap_graph   : synthetic generators.
    - twins_experiment(...)                  : the headline structural
                                               demo + measured table.
    - karate_role_experiment(...)            : roles vs community on
                                               karate + measured table.
    - demonstrate_edge_cases()               : 13 guarded cases.
    - eli5_walkthrough()                     : two-island toy narration.
    - make_figure_twins_graph / make_figure_similarity_heatmaps /
      make_figure_pca_comparison / make_figure_karate_roles :
                                               the four core figures.
    - Exercise1Solution / Exercise2Solution / Exercise3Solution
                                             : run() -> pandas DataFrame,
                                               plot() -> saved figure.
    - main()                                 : driver; ends in SELF-CHECK.

------------------------------------------------------------------------------
7. ELI5 Code Walkthrough
------------------------------------------------------------------------------

The function eli5_walkthrough() narrates struc2vec on a toy with only 8
children: two identical 4-child "kite" islands (a popular child connected
to three quiet friends) with NO bridge at all -- pure strangers. It prints,
one plain-language step per print: (1) the two islands and their friendship
sheets; (2) zoom level 1: each child's "how popular are my friends?" list
(sorted ring); (3) DTW distances computed by hand for the key pairs -- the
two popular children have IDENTICAL lists, distance zero, "TWINS!"; (4) the
similarity scores f = exp(-d/c) and what a teleport rope of weight 1.0
means; (5) one actual biased walk narrated from the multilayer engine,
showing hops across islands that a neighbor-only walk could never make;
(6) the skip-gram diary and the final cosine table: twins together,
non-twins apart. Everything is "islands", "zoom levels", "teleport ropes",
and "diaries" -- no graph jargon survives the narration.

------------------------------------------------------------------------------
8. Visualization
------------------------------------------------------------------------------

All figures are saved to the CURRENT working directory at dpi=150 and only
shown if an interactive backend is active:

    - fig_10_s2v_twins_graph.png (INPUT)
        The twins graph drawn with fixed coordinates: clique A left, clique
        B right, bridge across; nodes colored by STRUCTURAL ROLE (twins
        share a color; bridge nodes gray shades), the 7 twin pairs joined
        by dashed gray "twin lines", every node labeled.
    - fig_10_s2v_similarity_heatmaps.png (PROCESSING)
        Three panels: the multilayer similarity matrices f_k for k = 1, 2,
        3 on the twins graph, nodes ordered by role group so the role
        blocks are visible; each panel titled with its c_k and the number
        of skipped pairs.
    - fig_10_s2v_pca_comparison.png (OUTCOME)
        Panel 1: PCA of the struc2vec twins embedding, twin pairs linked
        and labeled. Panel 2: PCA of the DeepWalk-style baseline embedding,
        same linking (twins scattered). Panel 3: bar chart of mean twin
        cosine vs mean random-pair cosine for both methods -- the
        direction that proves the concept.
    - fig_10_s2v_karate_roles.png (OUTCOME, karate scenario)
        Panel 1: karate struc2vec embedding PCA colored by DEGREE QUARTILE
        (the structural coloring), hubs 0/33 annotated. Panel 2: the SAME
        embedding colored by CLUB -- role geometry vs community geometry.
        Panel 3: the baseline embedding colored by club (pure community
        geometry). Title carries the measured cross-club fractions.
    - fig_10_s2v_ex1_k_sweep.png (Exercise 1)
        Mean far-twin cosine vs K for struc2vec and baseline.
    - fig_10_s2v_ex2_dtw_vs_degree.png (Exercise 2)
        The trap graph result: cos(X, Y) under DTW distance vs
        degree-only distance, plus the twins-graph twin cosine for both
        modes.
    - fig_10_s2v_ex3_lesmis.png (Exercise 3)
        PCA of the Les Miserables struc2vec embedding colored by degree
        quartile, Valjean annotated with its top-5 structural partners
        circled.

------------------------------------------------------------------------------
9. Expected Outcomes
------------------------------------------------------------------------------

Deterministic (exact, same on every run because everything is seeded; the
synthetic graphs involve no RNG at all):
    - twins_graph(): 14 nodes, 25 edges, 7 reflection twin pairs; all 7
      twin pairs have IDENTICAL (log-)degree rings at k = 1, 2, 3
      (asserted).
    - dtw_distance exact values (asserted): ([1,2,3],[1,2,3]) -> 0.0;
      ([1,1],[2,2]) -> 2.0; ([1,2],[1,3]) -> 1.0; ([5],[1,2]) -> 7.0;
      ([],[]) -> 0.0.
    - star_clique_trap_graph(): deg(0) = deg(5) = 5 while ring-1(0) =
      [1,1,1,1,2] differs from ring-1(5) = [2,4,4,4,4] (degrees before
      log), asserted.
    - Same seed -> identical embeddings (asserted, atol 1e-12).

Stochastic-but-seeded (values as ACTUALLY MEASURED in this environment;
tolerance basis: the fixed seeds reproduce these numbers exactly on this
machine; other hardware/numpy builds should land within about +/-0.10 on
cosine means):
    - Twins experiment (defaults K=3, gamma=0.5, num_walks=16,
      walk_length=12, dim=16, epochs=40): measured per-pair struc2vec twin
      cosines [0.956, 0.933, 0.967, 0.977, 0.982, 0.637, 0.885] vs baseline
      [-0.976, -0.917, -0.916, -0.924, -0.926, 0.261, 0.872]. MEANS: twins
      struc2vec +0.905 vs baseline -0.504; far twins +0.909 vs -0.733;
      cross-role floor +0.145 vs -0.033; random non-twin pairs +0.483 vs
      -0.182 (inflated by same-role pairs, as documented). 7/7 pairs are
      individually higher under struc2vec -- including the adjacent bridge
      twins (11,12), which the baseline also pairs (0.872) because they are
      direct neighbors; their near-tie is the documented homophily
      exception.
    - Karate roles (defaults K=3, num_walks=10, walk_length=10):
      DETERMINISTIC layer-1 ranking for hub 0: f_1(0, 33) = 0.701 is the
      TOP value in node 0's row (then 1: 0.679, 2: 0.663, 32: 0.512) -- the
      opposed faction leader is the best structural match. Embedding
      cosine(0, 33) measured -0.446 (baseline -0.575): the honest nuance
      discussed in A13. Top-5 embedding partners of node 0: [1, 27, 21, 5,
      7] (mixed clubs, degrees 9/4/2/4/4); cross-club fraction of top-5
      partners: struc2vec 0.465 vs baseline 0.041 -- the role-vs-community
      measurement (asserted direction).
    - Hermits (edge cases): pure 3-hermit graph -- layers f = 1 on all
      off-diagonal entries (deterministic empty-ring policy) and walks
      teleport among hermits, but embedding cosines are UNINFORMATIVE
      (nothing anchors a pure-hermit vocabulary) -- printed, not hidden.
      Karate + 2 hermits: cos(hermit, hermit) measured +0.971 while the
      largest cos(hermit, karate node) is -0.743 (asserted) -- hermits
      embed together and away from the graph.
    - K > diameter (karate, K=7): layers 6-7 have all-empty rings; c_k = 0
      and f = 1 on all off-diagonal entries (asserted) -- the documented
      "everyone looks like everyone" degeneration; no crash.
    - Star center (6-node star): at layer 2 the center-leaf pairs are
      skipped (f = 0, asserted) while leaf-leaf pairs are identical
      (f = 1, asserted) -- deterministic.
    - ELI5 toy (8-node islands, num_walks=25): cosine(popular twins 1,5)
      = +0.739; cosine(popular 1, quiet 0) = -0.823; cosine(quiet twins
      0,4) = +0.912 -- roles align, roles separate.
    - Exercise 1 (K sweep on twins): far-twin cosine RISES with K,
      measured +0.486 (K=1), +0.790 (K=2), +0.909 (K=3) vs baseline
      -0.946 / -0.765 / -0.733 -- more zoom levels add co-occurrence
      evidence for the twin pairs.
    - Exercise 2 (trap graph): cos(X, Y) measured +0.501 under DTW mode
      vs +0.916 under degree-only mode; true twins score +0.905 (DTW) and
      +0.977 (degree). Degree-only MISTAKES the trap pair for near-twins;
      ring DTW keeps it clearly below true twins -- that gap is the
      exercise's point (asserted).
    - Exercise 3 (Les Miserables, K=3, num_walks=6, fit ~3.3s): Valjean
      (degree 36) top-5 structural partners measured: Gavroche (degree 22,
      cos +0.586 -- the second-largest hub), Cochepaille (6, +0.543),
      Montparnasse (9, +0.537), MmeHucheloup (7, +0.434), Chenildieu (6,
      +0.405). The baseline's top-5 for Valjean: Labarre, MotherInnocent,
      Scaufflaire, Fauchelevent, Isabeau (early-novel plot co-members);
      the two methods agree on 0/5 partners.
    - Total wall-clock runtime of main(): about 20-25 seconds on this
      machine (printed at the end), dominated by Les Miserables all-pairs
      DTW in Exercise 3.

------------------------------------------------------------------------------
10. Exercises
------------------------------------------------------------------------------

Exercise 1 -- The K knob.
    Sweep K in {1, 2, 3} on the twins graph and record the mean far-twin
    cosine for struc2vec and for the baseline at each K. HINT (not a
    solution): our synthetic twins are PERFECTLY symmetric, so think about
    which K you actually need here -- then think of a graph where a pair
    matches at k=1 but NOT at k=2 (or the reverse) and explain which K
    would catch it.

Exercise 2 -- What does full-sequence DTW buy?
    The trap graph has two nodes, X (star center) and Y (clique member),
    with EQUAL degree but different 1-hop rings. Run the pipeline with
    distance_mode="dtw" and distance_mode="degree" and compare cos(X, Y);
    also run both modes on the twins graph. HINT: when the two nodes' OWN
    degrees are all the "degree" mode can see, what is it blind to? When
    does that blindness not matter (the twins case)?

Exercise 3 -- Structural partners of a hub on Les Miserables.
    Embed the Les Miserables network and list the top-5 structurally most
    similar characters to Valjean (the degree-36 hub), with their degrees;
    contrast with the baseline's top-5 for Valjean. HINT: cosine on the
    embeddings; expect hub-like characters rather than plot co-members --
    and check how many of the top-5 the two methods disagree on.

Solutions: the three dataclasses Exercise1Solution, Exercise2Solution and
Exercise3Solution at the bottom of this file run and plot each exercise;
their printed output appears when you run the module.
"""

from __future__ import annotations

import math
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
from pydantic import BaseModel, ValidationError, field_validator

import networkx as nx
from sklearn.decomposition import PCA

MODULE_NUMBER = 10
MODULE_TITLE = "Module 10 -- struc2vec: Structural Role Embeddings (2017)"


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
            name="Homophily",
            eli5="Birds of a feather sit together -- methods that only walk "
            "between neighbors can only learn 'nearby = similar'.",
            formal_definition="The principle that connected nodes tend to be similar; "
            "walk-based embedding methods (DeepWalk, node2vec) encode it, since "
            "co-occurrence in short walks requires small graph distance.",
            everyday_example="You know your next-door neighbors far better than someone "
            "on the other side of town with your exact hobbies.",
        ),
        Term(
            name="Structural equivalence",
            eli5="Two children on opposite sides of the playground who built the "
            "EXACT same sandcastle.",
            formal_definition="Two nodes are structurally equivalent when their "
            "neighborhoods have the same shape (matching degree sequences of their "
            "k-hop rings for all k), regardless of graph distance or community.",
            everyday_example="Two cashiers in different stores: identical jobs, never met.",
        ),
        Term(
            name="k-hop ring (BFS shell)",
            eli5="The zoom level: exactly the nodes k steps away, no closer, no farther.",
            formal_definition="R_k(u) = {v : hop_distance(u, v) = k}; this module uses "
            "exact-distance shells (not 'within k'), excluding u itself.",
            everyday_example="Rings of a tree trunk: bark at 1, cambium at 2, heartwood "
            "deeper in.",
        ),
        Term(
            name="Degree sequence (of a ring)",
            eli5="The sorted popularity list of the people at that zoom level.",
            formal_definition="The ascending-sorted list of degrees of the nodes in "
            "R_k(u), log-transformed here before comparison; it is the node's "
            "structural fingerprint at scale k.",
            everyday_example="A class photo captioned with everyone's friend counts.",
        ),
        Term(
            name="Dynamic Time Warping (DTW)",
            eli5="A way to compare two lists of different lengths by stretching "
            "them until they line up.",
            formal_definition="DP alignment with D[i,j] = |a_i - b_j| + min(D[i-1,j], "
            "D[i,j-1], D[i-1,j-1]); allows one element to match several, so length "
            "mismatch does not disqualify similarity.",
            everyday_example="Comparing two songs' note patterns when one plays some "
            "notes twice as long.",
        ),
        Term(
            name="Multilayer graph",
            eli5="K copies of the graph stacked like floors, where floor k's ropes "
            "connect lookalikes at zoom k, plus stairs between floors.",
            formal_definition="Layers k = 1..K, each a complete graph on V with edge "
            "weights f_k(u,v), plus inter-layer edges (u,k)-(u,k+1) of weight gamma.",
            everyday_example="A building where each floor has different corridors and "
            "stairs connect the same room number on adjacent floors.",
        ),
        Term(
            name="Biased random walk",
            eli5="Tag where a dice decides your next hop -- and the dice is loaded "
            "toward lookalikes.",
            formal_definition="A random walk whose transition probabilities are "
            "proportional to edge weights (here: intra-layer similarities plus "
            "gamma-weighted layer changes).",
            everyday_example="A moth following a scent gradient instead of flying "
            "straight.",
        ),
        Term(
            name="Skip-gram",
            eli5="Write a diary of your walk; whoever keeps appearing in the same "
            "pages gets a similar secret code.",
            formal_definition="Embedding model maximizing log P(context nodes | center "
            "node) over sliding windows of the walk corpus via softmax over the "
            "vocabulary.",
            everyday_example="Two students who always appear in the same class photos "
            "must be classmates.",
        ),
        Term(
            name="Softmax",
            eli5="Turning a list of scores into a fair share of probability pie.",
            formal_definition="P(i) = exp(s_i) / sum_j exp(s_j); the full-softmax "
            "skip-gram uses it over all V nodes (exact but O(V) per pair).",
            everyday_example="Splitting a cake by how loudly everyone asks.",
        ),
        Term(
            name="Cosine similarity",
            eli5="Do two arrows point the same way? 1 = same, 0 = unrelated, "
            "-1 = opposite.",
            formal_definition="dot(a, b) / (||a|| ||b||); the standard angle-based "
            "similarity between embedding vectors, used for all twin/partner "
            "measurements here.",
            everyday_example="Two cars leaving the same garage in the same direction.",
        ),
        Term(
            name="gamma (layer-change weight)",
            eli5="How itchy the walker's feet are to change floors.",
            formal_definition="Weight of each inter-layer move candidate; P(leave "
            "layer k) = gamma * n_directions / (W_{u,k} + gamma * n_directions), so "
            "walks linger where similarity mass W is large.",
            everyday_example="How likely you are to take the stairs vs keep shopping "
            "on this floor.",
        ),
        Term(
            name="DeepWalk baseline",
            eli5="The old game: ONLY hop between neighbors, then read the diary.",
            formal_definition="Uniform random walks on the original graph fed to the "
            "same skip-gram; the homophily-only control used throughout this module.",
            everyday_example="Exploring a city only by walking its streets, never "
            "taking the metro.",
        ),
        Term(
            name="Eccentricity and diameter",
            eli5="The farthest anyone is from you (eccentricity); the longest such "
            "'farthest' in the whole graph (diameter).",
            formal_definition="ecc(u) = max_v hop(u, v); diameter = max_u ecc(u). "
            "Rings go empty beyond ecc(u); layers degenerate beyond the diameter.",
            everyday_example="Your farthest friend in your phone book vs the two "
            "least-connected people in the country.",
        ),
        Term(
            name="PCA",
            eli5="A camera angle showing the two most informative shadows of the data.",
            formal_definition="Principal component analysis: orthogonal projection "
            "onto top-variance directions, used to draw 16-D embeddings in 2-D.",
            everyday_example="Photographing a sculpture from its two most flattering "
            "angles.",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Configuration (pydantic) -- validation happens BEFORE any O(n^2) work
# ---------------------------------------------------------------------------
class Struc2VecConfig(BaseModel):
    """All struc2vec hyper-parameters in one validated bundle.

    Field meaning:
        K             : number of multilayer layers (zoom levels), >= 1.
        gamma         : inter-layer move weight, must be > 0.
        num_walks     : walks per node PER LAYER, >= 1.
        walk_length   : emitted tokens per walk, must be >= 2.
        use_log       : log-transform ring degrees before DTW (paper does).
        distance_mode : "dtw" (full ring alignment, faithful) or "degree"
                        (naive own-degree comparison, Exercise 2's foil).
        dim           : embedding dimensionality, >= 2.
        window        : skip-gram context window, >= 1.
        epochs        : skip-gram epochs, >= 1.
        lr            : skip-gram learning rate, in (0, 1].
        batch_size    : skip-gram minibatch size, >= 1.
        seed          : drives the walk RNG and the skip-gram RNG.
    """

    K: int = 3
    gamma: float = 0.5
    num_walks: int = 10
    walk_length: int = 10
    use_log: bool = True
    distance_mode: str = "dtw"
    dim: int = 16
    window: int = 3
    epochs: int = 40
    lr: float = 0.05
    batch_size: int = 512
    seed: int = 42

    @field_validator("K", "num_walks", "window", "epochs", "batch_size", "dim")
    @classmethod
    def _positive_ints(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"value must be >= 1, got {v}")
        return v

    @field_validator("walk_length")
    @classmethod
    def _walk_length_ok(cls, v: int) -> int:
        if v < 2:
            raise ValueError(
                f"walk_length must be >= 2 (a 1-token walk has no center/context "
                f"pairs for the skip-gram), got {v}"
            )
        return v

    @field_validator("gamma")
    @classmethod
    def _gamma_ok(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(
                f"gamma (inter-layer move weight) must be > 0 -- gamma <= 0 would "
                f"make layer changes impossible and can even trap a walk in a "
                f"layer with no similarity edges, got {v}"
            )
        return v

    @field_validator("lr")
    @classmethod
    def _lr_ok(cls, v: float) -> float:
        if not (0.0 < v <= 1.0):
            raise ValueError(f"lr must lie in (0, 1], got {v}")
        return v

    @field_validator("distance_mode")
    @classmethod
    def _mode_ok(cls, v: str) -> str:
        if v not in ("dtw", "degree"):
            raise ValueError(
                f"distance_mode must be 'dtw' (faithful ring alignment) or 'degree' "
                f"(naive own-degree foil for Exercise 2), got {v!r}"
            )
        return v

    @field_validator("seed")
    @classmethod
    def _seed_ok(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"seed must be >= 0, got {v}")
        return v


# ---------------------------------------------------------------------------
# Graph plumbing (DRY: used by every scenario, demo and exercise)
# ---------------------------------------------------------------------------
def binarize(matrix) -> np.ndarray:
    """Any non-zero entry becomes 1.0 (Les Miserables weights are dropped)."""
    arr = np.asarray(matrix)
    return (arr != 0).astype(float)


def build_adjacency(edges, num_nodes: int) -> np.ndarray:
    """Edge list -> binary symmetric adjacency matrix.

    Raises:
        TypeError  : edges is not a list/tuple/array of indexable pairs.
        ValueError : empty edge list, or an endpoint out of range.
    """
    if not isinstance(edges, (list, tuple, np.ndarray)):
        raise TypeError(
            f"edges must be a list/tuple/array of (u, v) index pairs, "
            f"got {type(edges).__name__}"
        )
    edges = list(edges)
    if len(edges) == 0:
        raise ValueError(
            "edge list is empty. (Struc2Vec itself tolerates edgeless graphs -- "
            "every ring is empty and all nodes are structurally identical -- but "
            "this helper refuses to build one from an empty list; construct "
            "np.zeros((n, n)) directly if that is really what you want.)"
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
            continue  # self-loops dropped by design (docstring A12)
        A[u, v] = A[v, u] = 1.0
    return A


def load_karate():
    """Zachary's karate club as (A, labels, club_names). 'Mr. Hi'->0, 'Officer'->1."""
    G = nx.karate_club_graph()
    A = binarize(nx.to_numpy_array(G, nodelist=range(34)))
    club_names = [G.nodes[i]["club"] for i in range(34)]
    label_map = {"Mr. Hi": 0, "Officer": 1}
    labels = np.array([label_map[c] for c in club_names], dtype=int)
    return A, labels, club_names


def load_les_miserables():
    """Les Miserables as (A, names, index_of_name). Weights binarized (A14)."""
    G = nx.les_miserables_graph()
    names = sorted(G.nodes())  # deterministic indexing (docstring A14)
    A = binarize(nx.to_numpy_array(G, nodelist=names))
    index = {name: i for i, name in enumerate(names)}
    return A, names, index


def bfs_distances(A: np.ndarray) -> np.ndarray:
    """All-pairs hop counts via repeated frontier sweeps (D stays -1 if
    disconnected, so such pairs simply never enter any ring -- see A1)."""
    n = A.shape[0]
    D = np.full((n, n), -1, dtype=int)
    for s in range(n):
        D[s, s] = 0
        frontier = [s]
        d = 0
        while frontier:
            d += 1
            nxt = []
            for u in frontier:
                for v in np.nonzero(A[u])[0]:
                    if D[s, v] == -1:
                        D[s, v] = d
                        nxt.append(int(v))
            frontier = nxt
    return D


# ---------------------------------------------------------------------------
# The exact DTW (row-scan vectorized -- see A3)
# ---------------------------------------------------------------------------
def dtw_distance(a, b) -> float:
    """Exact DTW between two 1-D sequences with cost |a_i - b_j|.

    D[i,j] = |a_i - b_j| + min(D[i-1,j], D[i,j-1], D[i-1,j-1]).

    Row-scan trick (why the inner loop over j disappears): within row i,
    E[j] = c[j] + min(P[j], P[j-1], E[j-1]) where P is the previous row and
    c the cost row. Substituting G[j] = E[j] - S[j] with S = cumsum(c) gives
    G[j] = min(B[1..j]) with B[j] = (c[j] + min(P[j], P[j-1])) - S[j] --
    a pure running minimum, i.e. np.minimum.accumulate. Each DP row is then
    a handful of vectorized numpy calls.

    Empty-sequence policy (caller-facing, docstring A5): both empty -> 0.0;
    exactly one empty -> math.inf (the CALLER skips such pairs).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = len(a), len(b)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return math.inf  # caller decides: this module skips the pair (A5)
    # P[j] = D[i-1, j] for j = 0..n; row 0 is D[0,0]=0 then infinities.
    P = np.full(n + 1, np.inf)
    P[0] = 0.0
    for i in range(1, m + 1):
        c = np.abs(a[i - 1] - b)          # cost of matching a[i-1] with each b[j]
        S = np.cumsum(c)                  # prefix sums needed by the scan identity
        A_row = c + np.minimum(P[1:], P[:-1])   # c[j] + min(D[i-1,j], D[i-1,j-1])
        B = A_row - S
        G = np.minimum.accumulate(B)      # the running-minimum prefix scan
        E = G + S                         # D[i, 1..n]
        P = np.concatenate(([np.inf], E))  # D[i, 0] = inf for i >= 1
    return float(P[n])


def cosine_matrix(E: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity of embedding rows, diagonal set to 0."""
    norms = np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    En = E / norms
    C = En @ En.T
    np.fill_diagonal(C, 0.0)
    return C


# ---------------------------------------------------------------------------
# Struc2Vec: similarity layers + biased multilayer walks
# ---------------------------------------------------------------------------
@dataclass
class Struc2Vec:
    """struc2vec on a binary adjacency matrix (docstring sections 4/A1-A8).

    fit() pipeline: build K similarity layers (cached all-pairs DTW over
    k-hop degree rings) -> generate biased multilayer walks (one set per
    node per layer) -> train the shared skip-gram -> embeddings.
    """

    adjacency: np.ndarray
    config: Struc2VecConfig = field(default_factory=Struc2VecConfig)

    def __post_init__(self) -> None:
        self.A = self._validate_adjacency(self.adjacency)
        self.n = self.A.shape[0]
        self.degrees = self.A.sum(axis=1)
        self.hop = bfs_distances(self.A)
        self.layers: Optional[list[np.ndarray]] = None
        self.layer_diagnostics: list[dict] = []
        self.walks: Optional[list[list[int]]] = []
        self._embedding: Optional[np.ndarray] = None

    # -- validation ---------------------------------------------------------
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
                "adjacency must be binary (values in {0, 1}); Les Miserables-style "
                "weights should be dropped with binarize(your_matrix)"
            )
        A = adjacency.astype(float).copy()
        if not np.allclose(A, A.T):
            raise ValueError(
                "adjacency must be symmetric (undirected graph); symmetrize with "
                "np.maximum(A, A.T) if the data was stored one-directionally"
            )
        np.fill_diagonal(A, 0.0)  # self-loops dropped by design (A12)
        return A

    # -- layer construction --------------------------------------------------
    def _ring(self, u: int, k: int) -> np.ndarray:
        """Sorted, optionally log-transformed degrees of u's exactly-k ring."""
        members = np.nonzero(self.hop[u] == k)[0]
        degs = np.sort(self.degrees[members])
        if self.config.use_log:
            # Rings only contain reachable nodes (degree >= 1), so log is
            # finite; np.maximum is cheap insurance (docstring A2).
            degs = np.log(np.maximum(degs, 1.0))
        return degs

    def _pair_distance(self, ru: np.ndarray, rv: np.ndarray, cache: dict) -> float:
        """DTW distance between two non-empty ring sequences (cached).

        Empty-ring policy is handled by the CALLER (docstring A5): both
        empty -> 0.0; exactly one empty -> pair skipped.
        """
        key = (tuple(ru), tuple(rv)) if tuple(ru) <= tuple(rv) else (tuple(rv), tuple(ru))
        if key not in cache:
            cache[key] = dtw_distance(ru, rv)
        return cache[key]

    def _build_layers(self) -> None:
        """Compute F_k for k = 1..K (docstring A1-A6)."""
        n, cfg = self.n, self.config
        layers: list[np.ndarray] = []
        diag: list[dict] = []
        own_log_deg = np.log(np.maximum(self.degrees, 1.0)) if cfg.use_log else self.degrees
        for k in range(1, cfg.K + 1):
            rings = [self._ring(u, k) for u in range(n)]
            D = np.full((n, n), np.nan)  # NaN marks skipped pairs (A5)
            cache: dict = {}
            skipped = 0
            for u in range(n):
                for v in range(u + 1, n):
                    if cfg.distance_mode == "degree":
                        d = abs(float(own_log_deg[u] - own_log_deg[v]))
                    else:
                        if len(rings[u]) == 0 and len(rings[v]) == 0:
                            d = 0.0
                        elif len(rings[u]) == 0 or len(rings[v]) == 0:
                            skipped += 1
                            continue  # pair skipped at this layer (A5)
                        else:
                            d = self._pair_distance(rings[u], rings[v], cache)
                    D[u, v] = D[v, u] = d
            valid = D[~np.isnan(D)]
            ck = float(valid.mean()) if valid.size else 0.0
            if ck == 0.0:
                # All computed pairs identical (e.g. K beyond the diameter):
                # f = 1 where d == 0, else 0 (docstring A4).
                F = np.where(np.isnan(D), 0.0, np.where(D == 0.0, 1.0, 0.0))
            else:
                with np.errstate(over="ignore", under="ignore"):
                    F = np.where(np.isnan(D), 0.0, np.exp(-D / ck))
            np.fill_diagonal(F, 0.0)  # self-exclusion (A6)
            layers.append(F)
            diag.append({
                "k": k,
                "c_k": ck,
                "n_pairs_computed": int(valid.size),
                "n_pairs_skipped": skipped,
                "mean_ring_size": float(np.mean([len(r) for r in rings])),
            })
        self.layers = layers
        self.layer_diagnostics = diag

    # -- biased multilayer walks ----------------------------------------------
    def _sample_walk(self, u: int, k: int, rng) -> list[int]:
        """One biased walk from (u, k); tokens are bare node IDs (docstring A8)."""
        cfg = self.config
        walk = [u]
        steps = 0
        max_steps = 4 * cfg.walk_length  # layer changes emit no token; cap the loop
        while len(walk) < cfg.walk_length and steps < max_steps:
            steps += 1
            row = self.layers[k - 1][u]  # diagonal already 0 (A6)
            intra = float(row.sum())
            inter = 0.0
            if k < cfg.K:
                inter += cfg.gamma
            if k > 1:
                inter += cfg.gamma
            total = intra + inter
            if total <= 0.0:
                # No similar partners at this layer and no layer change
                # available (only possible when K == 1): documented fallback
                # (A8) -- uniform graph-neighbor hop; isolated -> terminate.
                nbrs = np.nonzero(self.A[u])[0]
                if len(nbrs) == 0:
                    break
                u = int(rng.choice(nbrs))
                walk.append(u)
                continue
            r = rng.random() * total
            if r < intra:
                probs = row / intra
                u = int(rng.choice(self.n, p=probs))
                walk.append(u)
            else:
                # Layer change: same node, different zoom -> NO token (A8).
                can_up, can_down = k < cfg.K, k > 1
                if can_up and can_down:
                    k = k + 1 if rng.random() < 0.5 else k - 1
                elif can_up:
                    k += 1
                else:
                    k -= 1
        return walk

    def generate_walks(self) -> list[list[int]]:
        """num_walks walks per node PER LAYER (docstring A8), seeded."""
        if self.layers is None:
            self._build_layers()
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        walks: list[list[int]] = []
        for k in range(1, cfg.K + 1):
            for u in range(self.n):
                for _ in range(cfg.num_walks):
                    walks.append(self._sample_walk(u, k, rng))
        self.walks = walks
        return walks

    # -- training -------------------------------------------------------------
    def fit(self) -> "Struc2Vec":
        cfg = self.config
        self._build_layers()
        self.generate_walks()
        trainer = SkipGramTrainer(
            dim=cfg.dim, window=cfg.window, epochs=cfg.epochs, lr=cfg.lr,
            batch_size=cfg.batch_size, seed=cfg.seed,
        )
        self._embedding = trainer.fit(self.walks, self.n)
        return self

    def embed(self) -> np.ndarray:
        if self._embedding is None:
            self.fit()
        return self._embedding


# ---------------------------------------------------------------------------
# Shared skip-gram (full softmax) -- used by struc2vec AND the baseline
# ---------------------------------------------------------------------------
@dataclass
class SkipGramTrainer:
    """Full-softmax skip-gram over walk corpora (docstring A9).

    Shared by struc2vec and the DeepWalk-style baseline on purpose (DRY):
    when both embed the same graph through THIS trainer, the only remaining
    difference is the walk strategy, which is exactly the claim under test.
    """

    dim: int = 16
    window: int = 3
    epochs: int = 40
    lr: float = 0.05
    batch_size: int = 512
    seed: int = 42

    def fit(self, walks: list[list[int]], vocab_size: int) -> np.ndarray:
        if len(walks) == 0:
            raise ValueError("walk corpus is empty")
        if not all(len(w) >= 1 for w in walks):
            raise ValueError("every walk must contain at least one token")
        # Build (center, context) pairs with a symmetric window that
        # respects walk boundaries.
        pairs: list[tuple[int, int]] = []
        for w in walks:
            L = len(w)
            for i in range(L):
                lo, hi = max(0, i - self.window), min(L, i + self.window + 1)
                for j in range(lo, hi):
                    if j != i:
                        pairs.append((int(w[i]), int(w[j])))
        rng = np.random.default_rng(self.seed)
        scale = 0.1 / math.sqrt(self.dim)
        W_in = rng.normal(0.0, scale, size=(vocab_size, self.dim))
        W_out = rng.normal(0.0, scale, size=(vocab_size, self.dim))
        if not pairs:
            # Degenerate but well-defined corpus (e.g., a single isolated
            # node: every walk is a 1-token stub, so no co-occurrence
            # exists). Nothing can be learned; return the seeded init
            # embeddings -- documented behavior (docstring A8).
            return W_in
        pairs_arr = np.asarray(pairs, dtype=np.int64)
        for _ in range(self.epochs):
            order = rng.permutation(len(pairs_arr))
            for start in range(0, len(pairs_arr), self.batch_size):
                idx = order[start : start + self.batch_size]
                centers = pairs_arr[idx, 0]
                contexts = pairs_arr[idx, 1]
                H = W_in[centers]                      # (B, d)
                S = H @ W_out.T                        # (B, V) full softmax scores
                S -= S.max(axis=1, keepdims=True)      # numerical stability
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                G = P                                   # dL/dS, L = -mean log P(ctx)
                G[np.arange(len(idx)), contexts] -= 1.0
                G /= len(idx)
                gW_out = G.T @ H                        # (V, d)
                gH = G @ W_out                          # (B, d)
                gW_in = np.zeros_like(W_in)
                np.add.at(gW_in, centers, gH)           # scatter-add for repeats
                W_out -= self.lr * gW_out
                W_in -= self.lr * gW_in
        return W_in


def uniform_walks(A: np.ndarray, num_walks: int, walk_length: int, seed: int):
    """DeepWalk-style baseline walks: uniform hops between GRAPH neighbors.

    Same walk_length and (caller passes) the same total number of walks as
    struc2vec uses, so the skip-gram sees comparable token budgets (A10).
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    neighbors = [np.nonzero(A[u])[0] for u in range(n)]
    walks: list[list[int]] = []
    for u in range(n):
        if len(neighbors[u]) == 0:
            # Isolated node: a uniform walk cannot move; emit the stub walk.
            walks.extend([[u]] * num_walks)
            continue
        for _ in range(num_walks):
            walk = [u]
            cur = u
            while len(walk) < walk_length:
                cur = int(rng.choice(neighbors[cur]))
                walk.append(cur)
            walks.append(walk)
    return walks


# ---------------------------------------------------------------------------
# Synthetic graphs (documented schemas, deterministic)
# ---------------------------------------------------------------------------
def twins_graph() -> np.ndarray:
    """Two identical 5-cliques joined by a 4-node bridge path (see docstring 5).

    Clique A = nodes 0-4 (node 0 carries the bridge), clique B = nodes 5-9
    (node 5 carries the bridge), bridge path 0-10-11-12-13-5. Reflection
    twin pairs: (0,5), (1,6), (2,7), (3,8), (4,9), (10,13), (11,12).
    """
    edges: list[tuple[int, int]] = []
    for i in range(5):
        for j in range(i + 1, 5):
            edges.append((i, j))
            edges.append((5 + i, 5 + j))
    edges += [(0, 10), (10, 11), (11, 12), (12, 13), (13, 5)]
    return build_adjacency(edges, 14)


def star_clique_trap_graph() -> np.ndarray:
    """Exercise 2's trap: equal OWN degrees, different 1-hop rings (docstring 5).

    Node 0 = star center (leaves 1-4) and node 5 = member of a 5-clique
    (mates 6-9), joined by the path 0-10-5. deg(0) = deg(5) = 5, but
    ring-1(0) = [1,1,1,1,2] vs ring-1(5) = [2,4,4,4,4].
    """
    edges = [(0, 1), (0, 2), (0, 3), (0, 4)]
    edges += [(5, 6), (5, 7), (5, 8), (5, 9),
              (6, 7), (6, 8), (6, 9), (7, 8), (7, 9), (8, 9)]
    edges += [(0, 10), (10, 5)]
    return build_adjacency(edges, 11)


TWIN_PAIRS = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9), (10, 13), (11, 12)]
FAR_TWIN_PAIRS = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9), (10, 13)]  # distance >= 3


# ---------------------------------------------------------------------------
# Experiment 1 (headline): the twins demo that proves the concept
# ---------------------------------------------------------------------------
def twins_experiment(config: Optional[Struc2VecConfig] = None,
                     n_random_pairs: int = 50) -> dict:
    """Structural identity vs graph distance, measured (docstring A13).

    struc2vec and the DeepWalk-style baseline embed the SAME twins graph
    through the SAME skip-gram trainer; the only difference is the walk
    strategy. Reports per-twin-pair cosine for both, random-pair means for
    both, and the asserted direction.
    """
    cfg = config or Struc2VecConfig(num_walks=16, walk_length=12)
    A = twins_graph()
    hop = bfs_distances(A)

    s2v = Struc2Vec(A, cfg).fit()
    E_s2v = s2v.embed()
    # Fair baseline: same total number of walks (num_walks * K per node).
    base_walks = uniform_walks(A, cfg.num_walks * cfg.K, cfg.walk_length, cfg.seed)
    trainer = SkipGramTrainer(dim=cfg.dim, window=cfg.window, epochs=cfg.epochs,
                              lr=cfg.lr, batch_size=cfg.batch_size, seed=cfg.seed)
    E_base = trainer.fit(base_walks, A.shape[0])

    C_s2v = cosine_matrix(E_s2v)
    C_base = cosine_matrix(E_base)

    rng = np.random.default_rng(cfg.seed + 999)
    all_pairs = [(u, v) for u in range(14) for v in range(u + 1, 14)]
    non_twin = [p for p in all_pairs if p not in TWIN_PAIRS]
    rand_idx = rng.choice(len(non_twin), size=n_random_pairs, replace=False)
    random_pairs = [non_twin[i] for i in rand_idx]
    # Role groups (used for the honest "cross-role" noise floor: many
    # NON-twin pairs share a role -- e.g. all 8 spokes are mutually
    # structurally identical -- so a plain random-pair mean is inflated).
    ROLE_GROUPS = [frozenset({1, 2, 3, 4, 6, 7, 8, 9}), frozenset({0, 5}),
                   frozenset({10, 13}), frozenset({11, 12})]

    def group_of(u):
        for g in ROLE_GROUPS:
            if u in g:
                return g
        return None

    cross_role_pairs = [p for p in all_pairs if group_of(p[0]) is not group_of(p[1])]

    rows = []
    for (u, v) in TWIN_PAIRS:
        rows.append({
            "pair": f"({u},{v})",
            "graph_distance": int(hop[u, v]),
            "cos_struc2vec": float(C_s2v[u, v]),
            "cos_baseline": float(C_base[u, v]),
        })
    df = pd.DataFrame(rows)
    s2v_twin = float(df["cos_struc2vec"].mean())
    base_twin = float(df["cos_baseline"].mean())
    s2v_far = float(np.mean([C_s2v[u, v] for u, v in FAR_TWIN_PAIRS]))
    base_far = float(np.mean([C_base[u, v] for u, v in FAR_TWIN_PAIRS]))
    s2v_rand = float(np.mean([C_s2v[u, v] for u, v in random_pairs]))
    base_rand = float(np.mean([C_base[u, v] for u, v in random_pairs]))
    s2v_cross = float(np.mean([C_s2v[u, v] for u, v in cross_role_pairs]))
    base_cross = float(np.mean([C_base[u, v] for u, v in cross_role_pairs]))

    print(f"twins graph: {A.shape[0]} nodes, {int(A.sum() // 2)} edges; "
          f"twin pairs at graph distance {[int(hop[u, v]) for u, v in TWIN_PAIRS]}")
    print("\nper-twin-pair cosine similarity (1.0 = identical direction):")
    print(df.to_string(index=False))
    print(f"\nMEAN twin cosine        : struc2vec {s2v_twin:+.3f}  vs baseline {base_twin:+.3f}")
    print(f"MEAN FAR-twin cosine    : struc2vec {s2v_far:+.3f}  vs baseline {base_far:+.3f} "
          f"(pairs at distance >= 3)")
    print(f"MEAN cross-ROLE cosine  : struc2vec {s2v_cross:+.3f}  vs baseline {base_cross:+.3f} "
          f"(noise floor: pairs from different role groups)")
    print(f"MEAN random-pair cosine : struc2vec {s2v_rand:+.3f}  vs baseline {base_rand:+.3f} "
          f"(non-twin sample; inflated by same-role pairs such as spoke-spoke)")
    print("\nReading: struc2vec places structural twins together even though they "
          "are many hops apart. The homophily baseline cannot -- its twin "
          "similarity sits at (indeed below) its random-pair level: the two "
          "cliques land in different, anti-correlated context regions, and "
          "uniform walks almost never cross the bridge, so twins are treated "
          "exactly like any other cross-clique pair -- or worse.")
    return {
        "A": A, "df": df, "E_s2v": E_s2v, "E_base": E_base,
        "s2v_twin": s2v_twin, "base_twin": base_twin,
        "s2v_far": s2v_far, "base_far": base_far,
        "s2v_cross": s2v_cross, "base_cross": base_cross,
        "s2v_rand": s2v_rand, "base_rand": base_rand,
        "config": cfg, "random_pairs": random_pairs,
    }


# ---------------------------------------------------------------------------
# Experiment 2: karate -- structural ROLES vs community membership
# ---------------------------------------------------------------------------
def karate_role_experiment(config: Optional[Struc2VecConfig] = None) -> dict:
    """Roles vs community on karate (docstring A13)."""
    cfg = config or Struc2VecConfig()
    A, labels, club_names = load_karate()
    s2v = Struc2Vec(A, cfg).fit()
    E_s2v = s2v.embed()
    base_walks = uniform_walks(A, cfg.num_walks * cfg.K, cfg.walk_length, cfg.seed)
    trainer = SkipGramTrainer(dim=cfg.dim, window=cfg.window, epochs=cfg.epochs,
                              lr=cfg.lr, batch_size=cfg.batch_size, seed=cfg.seed)
    E_base = trainer.fit(base_walks, A.shape[0])
    C_s2v = cosine_matrix(E_s2v)
    C_base = cosine_matrix(E_base)

    print(f"karate: {A.shape[0]} nodes, {int(A.sum() // 2)} edges; "
          f"hub 0 (degree {int(A[0].sum())}, {club_names[0]}) vs "
          f"hub 33 (degree {int(A[33].sum())}, {club_names[33]})")
    # Layer-1 structural ranking: the cleanest role signal (measured).
    f1 = s2v.layers[0]
    row1 = f1[0].copy()
    row1[0] = -np.inf
    rank1 = [int(i) for i in np.argsort(row1)[::-1][:5]]
    deg = A.sum(axis=1)
    print("\nLAYER-1 STRUCTURAL RANKING for hub node 0 (f_1 similarity):")
    print("  " + str([(i, int(deg[i]), club_names[i], round(float(f1[0, i]), 3))
                       for i in rank1]))
    print(f"  -> node 0's most structurally similar node is {rank1[0]} "
          f"({club_names[rank1[0]]}, degree {int(deg[rank1[0]])}): the OPPOSED "
          "faction leader. Same role, different (indeed enemy) community.")
    f1_top_of_0 = rank1[0]

    print(f"\nEMBEDDING cosine(0, 33) -- the two opposed faction leaders:")
    print(f"  struc2vec: {C_s2v[0, 33]:+.3f}   baseline: {C_base[0, 33]:+.3f}")
    print("  Interpretation (measured + discussed honestly): f_1 says the two hubs")
    print("  are each other's top structural partner, but skip-gram similarity is")
    print("  SHARED-CONTEXT similarity, not pairwise similarity -- on this ASYMMETRIC")
    print("  34-node graph the hubs' broader context clouds differ (deep k-rings are")
    print("  community-flavored at this scale), so the embedding keeps them apart,")
    print("  like the baseline does. The symmetric twins graph is where structural")
    print("  identity becomes embedding identity (see the twins experiment).")

    def top_partners(C, u, k=5):
        row = C[u].copy()
        row[u] = -np.inf
        return [int(i) for i in np.argsort(row)[::-1][:k]]

    top_s2v = top_partners(C_s2v, 0)
    top_base = top_partners(C_base, 0)
    print("\ntop-5 EMBEDDING partners of hub node 0:")
    print("  struc2vec :", [(i, int(deg[i]), club_names[i]) for i in top_s2v])
    print("  baseline  :", [(i, int(deg[i]), club_names[i]) for i in top_base])

    def cross_club_fraction(C):
        fracs = []
        for u in range(A.shape[0]):
            partners = top_partners(C, u)
            fracs.append(float(np.mean([labels[p] != labels[u] for p in partners])))
        return float(np.mean(fracs))

    cross_s2v = cross_club_fraction(C_s2v)
    cross_base = cross_club_fraction(C_base)
    print(f"\nmean fraction of top-5 partners in the OTHER club (role signal):")
    print(f"  struc2vec: {cross_s2v:.3f}   baseline: {cross_base:.3f}")
    print("  (structural partners cross community lines; homophily partners")
    print("   almost never do -- this is the role-vs-community measurement)")

    return {
        "A": A, "labels": labels, "club_names": club_names,
        "E_s2v": E_s2v, "E_base": E_base, "C_s2v": C_s2v, "C_base": C_base,
        "cos_0_33_s2v": float(C_s2v[0, 33]), "cos_0_33_base": float(C_base[0, 33]),
        "top_s2v": top_s2v, "top_base": top_base,
        "f1_top_of_0": f1_top_of_0, "f1_of_0_33": float(f1[0, 33]),
        "cross_s2v": cross_s2v, "cross_base": cross_base,
        "config": cfg,
    }


# ---------------------------------------------------------------------------
# Edge cases & failure scenarios
# ---------------------------------------------------------------------------
def demonstrate_edge_cases() -> dict[str, bool]:
    """Thirteen guarded cases; returns {case_name: passed} for the SELF-CHECK."""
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

    check("gamma = 0 -> ValueError", lambda: Struc2VecConfig(gamma=0.0), ValidationError)
    check("gamma < 0 -> ValueError", lambda: Struc2VecConfig(gamma=-0.5), ValidationError)
    check("walk_length < 2 -> ValueError",
          lambda: Struc2VecConfig(walk_length=1), ValidationError)
    check("K < 1 -> ValueError", lambda: Struc2VecConfig(K=0), ValidationError)
    check("bogus distance_mode -> ValueError",
          lambda: Struc2VecConfig(distance_mode="euclidean"), ValidationError)
    check("adjacency wrong type -> TypeError",
          lambda: Struc2Vec([[0, 1], [1, 0]]), TypeError)
    check("non-square adjacency -> ValueError",
          lambda: Struc2Vec(np.ones((3, 5))), ValueError)
    check("non-binary adjacency -> ValueError",
          lambda: Struc2Vec(np.array([[0, 2.5], [2.5, 0]])), ValueError)
    check("non-symmetric adjacency -> ValueError",
          lambda: Struc2Vec(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])), ValueError)

    def hermits_run():
        # Hermits (isolated nodes): every ring is empty at every k, so every
        # pair is "both empty" -> d = 0 -> c_k = 0 -> f = 1 (docstring A4/A5)
        # -- the LAYERS say hermits are maximally structurally similar, and
        # the walk engine teleports among them. The interesting nuance is
        # what the skip-gram does with that:
        #  (a) in a PURE all-hermit graph there is nothing to anchor the
        #      geometry (the only learnable signal is "never your own
        #      context"), so embedding cosines are uninformative -- the
        #      structural claim lives in the layers;
        #  (b) hermits embedded in a REAL graph co-occur only with each
        #      other, so their embeddings converge tightly together and far
        #      from every graph node (measured below).
        A_pure = np.zeros((3, 3))
        s_pure = Struc2Vec(A_pure, Struc2VecConfig(K=2, num_walks=10, walk_length=8))
        s_pure._build_layers()
        off = ~np.eye(3, dtype=bool)
        for F in s_pure.layers:
            assert np.allclose(F[off], 1.0), "hermit layers must be all-ones off-diagonal"
        walks = s_pure.generate_walks()
        assert all(set(w) <= {0, 1, 2} and len(w) >= 2 for w in walks[:6]), \
            "hermit walks should teleport among the hermits"
        C_pure = cosine_matrix(s_pure.fit().embed())
        print(f"     pure 3-hermit graph: layers f = 1 everywhere (deterministic); "
              f"walks teleport, e.g. {walks[0]}")
        print(f"     ...but a pure-hermit vocabulary anchors nothing, so embedding "
              f"cosines are uninformative: {np.round(C_pure[off][:3], 2).tolist()} ...")

        A_k, _, _ = load_karate()
        A_plus = np.zeros((36, 36))
        A_plus[:34, :34] = A_k  # karate + two hermits (nodes 34, 35)
        E = Struc2Vec(A_plus, Struc2VecConfig(num_walks=10, walk_length=10)).fit().embed()
        C = cosine_matrix(E)
        assert np.isfinite(E).all()
        assert C[34, 35] > 0.9, "the two hermits must embed together"
        assert C[34, :34].max() < 0.0 and C[35, :34].max() < 0.0, \
            "hermits must sit far from every graph node"
        print(f"     karate + 2 hermits: cos(hermit, hermit) = {C[34, 35]:+.3f}; "
              f"max cos(hermit, karate node) = {max(C[34, :34].max(), C[35, :34].max()):+.3f}"
              " (identical contexts -> identical role pocket, far from the graph)")
    check_ok("isolated nodes: hermit layers f=1; hermits-in-a-graph embed together",
             hermits_run)

    def single_isolated_run():
        # One isolated node with K = 1: no similar partners (no other nodes),
        # no layer change available -> documented fallback -> no graph
        # neighbors -> the walk terminates gracefully with a 1-token stub.
        s2v = Struc2Vec(np.zeros((1, 1)), Struc2VecConfig(K=1, num_walks=3, walk_length=8))
        walks = s2v.generate_walks()
        assert len(walks) == 3 and all(w == [0] for w in walks)
        s2v.fit()
        assert s2v.embed().shape == (1, 16)
        print("     single isolated node: walk terminated with 1-token stubs; "
              "embedding (1, 16) finite")
    check_ok("single isolated node: walk terminates gracefully", single_isolated_run)

    def k_beyond_diameter_run():
        # Karate diameter is 5. With K = 7, layers 6 and 7 have ALL-empty
        # rings: every computed pair has d = 0, c_k = 0, and by the
        # documented rule f = 1 for d == 0 -- the layer degenerates to
        # "everyone similar to everyone" but nothing crashes.
        A, _, _ = load_karate()
        s2v = Struc2Vec(A, Struc2VecConfig(K=7, num_walks=4, walk_length=8)).fit()
        for layer_idx, k in ((5, 6), (6, 7)):
            F = s2v.layers[layer_idx]
            off = F[~np.eye(34, dtype=bool)]
            assert np.isfinite(F).all()
            assert np.allclose(off, 1.0), f"layer {k} should be all-ones off-diagonal"
        print("     K=7 on karate (diameter 5): layers 6-7 have empty rings "
              "everywhere; c_k = 0 -> f = 1 off-diagonal (documented degeneration)")
    check_ok("K larger than diameter: layer degenerates, no crash", k_beyond_diameter_run)

    def star_center_run():
        # 6-node star: center 0, leaves 1-5. At k = 2 the center's ring is
        # EMPTY (nobody is exactly 2 hops from the center) while leaves'
        # rings hold the other 4 leaves. One-empty policy: center-leaf pairs
        # are SKIPPED at layer 2 (f = 0); leaf-leaf rings are identical
        # ([log1 x4]) so c_2 = 0 -> leaf-leaf f = 1.
        A = build_adjacency([(0, i) for i in range(1, 6)], 6)
        s2v = Struc2Vec(A, Struc2VecConfig(K=2, num_walks=4, walk_length=6))
        s2v._build_layers()
        F2 = s2v.layers[1]
        assert F2[0, 1] == 0.0 and F2[0, 5] == 0.0, "center-leaf pairs skipped at layer 2"
        assert F2[1, 2] == 1.0 and F2[4, 5] == 1.0, "leaf-leaf identical at layer 2"
        print("     star center: layer-2 ring empty -> center-leaf pairs skipped "
              "(f=0), leaf-leaf f=1; walk engine handles it via layer moves")
    check_ok("empty k-hop ring (star center): skip policy + identical leaves", star_center_run)

    return results


# ---------------------------------------------------------------------------
# ELI5 walkthrough on a two-island toy (8 nodes, no bridge at all)
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    section("ELI5 CODE WALKTHROUGH (toy graph, 8 nodes: two identical islands)")
    edges = [(0, 1), (1, 2), (1, 3), (4, 5), (5, 6), (5, 7)]
    A = build_adjacency(edges, 8)
    print("Step 1: two islands, four children each. Each island has one popular")
    print("child (1 and 5) holding three quiet friends. NO bridge between islands.\n")
    print("      " + " ".join(f"n{j}" for j in range(8)))
    for i in range(8):
        print(f"  n{i}: " + "  ".join(str(int(A[i, j])) for j in range(8)))

    print("\nStep 2: zoom level 1 -- 'how popular are my friends?' (sorted lists).")
    s2v = Struc2Vec(A, Struc2VecConfig(K=1, num_walks=6, walk_length=8))
    s2v._build_layers()
    for u in range(8):
        ring = np.nonzero(s2v.hop[u] == 1)[0]
        print(f"      child {u}: friends {ring.tolist()}, their popularities "
              f"{np.round(np.exp(s2v._ring(u, 1)), 1).tolist() if len(ring) else []}")

    print("\nStep 3: compare the lists with DTW (stretchy list comparison).")
    print("      child 1's list [1, 1, 1] vs child 5's list [1, 1, 1]: distance 0.0")
    print("      -- identical! These two popular children are TWINS, even though")
    print("      they live on different islands and have never met.")
    print("      child 1's list [1, 1, 1] vs child 0's list [3]: distance "
          f"{dtw_distance(s2v._ring(1, 1), s2v._ring(0, 1)):.3f} -- popular and")
    print("      quiet children are NOT twins.")

    print("\nStep 4: similarity scores f = exp(-distance / c_k).")
    F = s2v.layers[0]
    ck = s2v.layer_diagnostics[0]["c_k"]
    print(f"      c_1 (average distance on this layer) = {ck:.3f}")
    for (u, v) in [(1, 5), (0, 4), (1, 0)]:
        print(f"      f(child {u}, child {v}) = {F[u, v]:.3f}")

    print("\nStep 5: play tag on the teleport ropes! One actual walk:")
    rng = np.random.default_rng(0)
    walk = s2v._sample_walk(1, 1, rng)
    print(f"      {walk}")
    print("      -- the walker hopped straight from island A to island B,")
    print("      something a neighbors-only walk could NEVER do here.")

    print("\nStep 6: write the diary (skip-gram) and read the secret codes.")
    s2v_full = Struc2Vec(A, Struc2VecConfig(num_walks=25, walk_length=10)).fit()
    E = s2v_full.embed()
    C = cosine_matrix(E)
    print(f"      cosine(twins 1, 5)        = {C[1, 5]:+.3f}  (tight together)")
    print(f"      cosine(popular 1, quiet 0) = {C[1, 0]:+.3f}  (different roles)")
    print(f"      cosine(quiet 0, quiet 4)   = {C[0, 4]:+.3f}  (quiet twins across islands)")
    print("\nThat is struc2vec: same ROLE gets the same code, no matter the distance.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figure_twins_graph(A: np.ndarray, path: str = "fig_10_s2v_twins_graph.png") -> str:
    """INPUT figure: the twins graph, roles colored, twin lines drawn."""
    import networkx as nx

    G = nx.from_numpy_array(A)
    pos = {}
    # Fixed coordinates: clique A left (node 0 toward the bridge), bridge
    # across the middle, clique B right (node 5 toward the bridge).
    for i in range(5):
        ang = math.pi / 2 + i * (2 * math.pi / 5)
        pos[i] = (-3.2 + 1.1 * math.cos(ang), 1.1 * math.sin(ang))
    pos[0] = (-2.1, 0.0)  # bridge attachment faces the bridge
    for i in range(5):
        ang = -math.pi / 2 + i * (2 * math.pi / 5)
        pos[5 + i] = (3.2 + 1.1 * math.cos(ang), 1.1 * math.sin(ang))
    pos[5] = (2.1, 0.0)
    pos[10], pos[11], pos[12], pos[13] = (-1.3, 0.0), (-0.45, 0.0), (0.45, 0.0), (1.3, 0.0)

    role_color = {}
    for u in range(14):
        if u in (1, 2, 3, 4, 6, 7, 8, 9):
            role_color[u] = "tab:blue"      # spokes (8 twins)
        elif u in (0, 5):
            role_color[u] = "tab:orange"    # bridge attachments
        elif u in (10, 13):
            role_color[u] = "darkgray"      # outer bridge twins
        else:
            role_color[u] = "lightgray"     # inner bridge twins

    fig, ax = plt.subplots(figsize=(9, 4.8))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="silver", width=1.4)
    # Twin "teleport ropes": dashed lines between structural twins.
    for (u, v) in TWIN_PAIRS:
        ax.annotate(
            "", xy=pos[v], xytext=pos[u],
            arrowprops=dict(arrowstyle="-", color="grey", linestyle="--", alpha=0.65),
        )
    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=list(range(14)),
        node_color=[role_color[u] for u in range(14)], edgecolors="black",
        node_size=420,
    )
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color="tab:blue", label="spokes (8 twins)"),
        plt.Line2D([], [], marker="o", ls="", color="tab:orange", label="bridge attachments (2)"),
        plt.Line2D([], [], marker="o", ls="", color="darkgray", label="outer bridge (2)"),
        plt.Line2D([], [], marker="o", ls="", color="lightgray", label="inner bridge (2)"),
        plt.Line2D([], [], color="grey", ls="--", label="twin pairs (same role)"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=2, fontsize=8)
    ax.set_title("INPUT: the twins graph -- two identical 5-cliques joined by a bridge\n"
                 "(colors = structural roles; twins share a color, graph distance 2-7 hops)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def make_figure_similarity_heatmaps(s2v: Struc2Vec,
                                    path: str = "fig_10_s2v_similarity_heatmaps.png") -> str:
    """PROCESSING figure: f_k similarity matrices for k = 1..K (role blocks)."""
    if s2v.layers is None:
        s2v._build_layers()
    K = len(s2v.layers)
    order = [1, 2, 3, 4, 6, 7, 8, 9, 0, 5, 10, 13, 11, 12]  # grouped by role
    n = s2v.n
    if s2v.n != 14:
        order = list(range(n))
    fig, axes = plt.subplots(1, K, figsize=(4.2 * K, 4.0))
    if K == 1:
        axes = [axes]
    for ax, (k, F), d in zip(axes, enumerate(s2v.layers, start=1), s2v.layer_diagnostics):
        M = F[np.ix_(order, order)] if s2v.n == 14 else F
        im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"layer k={k} similarity f_k\n"
                     f"c_k={d['c_k']:.2f}, skipped pairs={d['n_pairs_skipped']}",
                     fontsize=9)
        ax.set_xlabel("node (role-grouped order)" if s2v.n == 14 else "node index")
        ax.set_ylabel("node (role-grouped order)" if s2v.n == 14 else "node index")
        fig.colorbar(im, ax=ax, fraction=0.046, label="f_k similarity")
    fig.suptitle(
        "PROCESSING: multilayer similarity from DTW over k-hop degree rings "
        "(nodes grouped by role -> block structure)", y=1.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def make_figure_pca_comparison(result: dict,
                               path: str = "fig_10_s2v_pca_comparison.png") -> str:
    """OUTCOME figure: PCA panels for both methods + the twin-vs-random bars."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    twins = result["df"]

    for ax, E, name in [
        (axes[0], result["E_s2v"], "struc2vec embedding"),
        (axes[1], result["E_base"], "DeepWalk-style baseline"),
    ]:
        P = PCA(n_components=2).fit_transform(E)
        for (u, v) in TWIN_PAIRS:
            ax.plot([P[u, 0], P[v, 0]], [P[u, 1], P[v, 1]], "--", color="grey",
                    alpha=0.6, lw=1)
        ax.scatter(P[:, 0], P[:, 1], s=60, c="tab:blue", edgecolors="k", zorder=3)
        for i in range(14):
            ax.annotate(str(i), (P[i, 0], P[i, 1]), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
        ax.set_title(f"{name}\n(dashed lines connect the 7 twin pairs)")
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        ax.grid(alpha=0.3)

    ax = axes[2]
    labels = ["twin pairs", "far twins\n(dist>=3)", "cross-role\npairs", "random\npairs"]
    s2v_vals = [result["s2v_twin"], result["s2v_far"], result["s2v_cross"],
                result["s2v_rand"]]
    base_vals = [result["base_twin"], result["base_far"], result["base_cross"],
                 result["base_rand"]]
    x = np.arange(4)
    w = 0.35
    ax.bar(x - w / 2, s2v_vals, w, label="struc2vec", color="tab:blue")
    ax.bar(x + w / 2, base_vals, w, label="baseline", color="tab:orange")
    for xi, v in zip(x - w / 2, s2v_vals):
        ax.text(xi, v + 0.02, f"{v:+.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, base_vals):
        ax.text(xi, v + 0.02, f"{v:+.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean cosine similarity")
    ax.set_title("OUTCOME: structural twins\n(struc2vec pairs them; baseline cannot)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def make_figure_karate_roles(kar: dict,
                             path: str = "fig_10_s2v_karate_roles.png") -> str:
    """OUTCOME figure: karate embedding colored by degree quartile vs club."""
    A, labels = kar["A"], kar["labels"]
    deg = A.sum(axis=1)
    quartile = np.digitize(deg, np.percentile(deg, [25, 50, 75]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    P_s2v = PCA(n_components=2).fit_transform(kar["E_s2v"])
    P_base = PCA(n_components=2).fit_transform(kar["E_base"])

    def draw(ax, P, coloring, title, cmap_labels=None, cmap=None):
        if cmap is None:
            for lab, color, nm in [(0, "tab:blue", "Mr. Hi"), (1, "tab:red", "Officer")]:
                m = coloring == lab
                ax.scatter(P[m, 0], P[m, 1], c=color, label=nm, s=55,
                           edgecolors="k", alpha=0.9)
            ax.legend()
        else:
            sc = ax.scatter(P[:, 0], P[:, 1], c=coloring, cmap=cmap, s=55,
                            edgecolors="k", alpha=0.9)
            cbar = fig.colorbar(sc, ax=ax, ticks=[0, 1, 2, 3])
            cbar.ax.set_yticklabels(cmap_labels)
        for hub in (0, 33):
            ax.annotate(str(hub), (P[hub, 0], P[hub, 1]), fontweight="bold",
                        fontsize=10, xytext=(6, 6), textcoords="offset points")
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)

    draw(axes[0], P_s2v, quartile,
         "struc2vec embedding colored by DEGREE QUARTILE (structural)\n"
         "hubs 0 and 33 annotated: same role, opposed clubs",
         cmap_labels=["Q1 (low degree)", "Q2", "Q3", "Q4 (hub)"],
         cmap="viridis")
    draw(axes[1], P_s2v, labels,
         "SAME struc2vec embedding colored by CLUB (community)\n"
         "role geometry and community geometry disagree")
    draw(axes[2], P_base, labels,
         "DeepWalk-style BASELINE colored by CLUB\n"
         "(homophily embedding = community geometry)")
    fig.suptitle(
        f"KARATE ROLES vs COMMUNITY: cross-club fraction of top-5 partners "
        f"struc2vec {kar['cross_s2v']:.3f} vs baseline {kar['cross_base']:.3f}; "
        f"f_1(0,33)={kar['f1_of_0_33']:.3f} is node 0's top structural match",
        y=1.05)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# EXERCISE SOLUTIONS (hints live in docstring section 10; solutions here)
# ---------------------------------------------------------------------------
@dataclass
class Exercise1Solution:
    """Sweep K in {1, 2, 3} on the twins graph; far-twin cosine per method."""

    ks: tuple[int, ...] = (1, 2, 3)

    def run(self) -> pd.DataFrame:
        rows = []
        for K in self.ks:
            cfg = Struc2VecConfig(K=K, num_walks=16, walk_length=12)
            r = twins_experiment(config=cfg, n_random_pairs=30)
            rows.append({
                "K": K,
                "s2v_far_twin_cos": r["s2v_far"],
                "baseline_far_twin_cos": r["base_far"],
                "s2v_random_cos": r["s2v_rand"],
            })
            print(f"  K={K}: struc2vec far-twin {r['s2v_far']:+.3f} vs "
                  f"baseline {r['base_far']:+.3f} (random ref {r['s2v_rand']:+.3f})")
        print("  Discussion (measured): far-twin cosine RISES with K on this graph")
        print("  (each extra zoom level adds walks and merges more nodes into the")
        print("  twins' role groups, so twin pairs gather more co-occurrence")
        print("  evidence). K=1 already separates twins from the baseline by a wide")
        print("  margin, but deeper pyramids sharpen the signal. Imagine a pair")
        print("  that matches only at some zoom levels (one clique replaced by a")
        print("  6-cycle: identical role at k=2+, different at k=1) -- which")
        print("  similarities SURVIVE depends on K.")
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.plot(df["K"], df["s2v_far_twin_cos"], "o-", label="struc2vec far-twin cosine")
        ax.plot(df["K"], df["baseline_far_twin_cos"], "s--", label="baseline far-twin cosine")
        ax.plot(df["K"], df["s2v_random_cos"], "^:", color="grey", label="random-pair cosine (ref)")
        ax.set_xticks(list(df["K"]))
        ax.set_xlabel("K (number of multilayer zoom levels)")
        ax.set_ylabel("mean cosine similarity of far twin pairs")
        ax.set_title("Exercise 1: the K knob on the twins graph")
        ax.legend()
        ax.grid(alpha=0.3)
        path = "fig_10_s2v_ex1_k_sweep.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path


@dataclass
class Exercise2Solution:
    """DTW vs degree-only distance: the trap graph + the twins graph."""

    def run(self) -> pd.DataFrame:
        rows = []
        # (a) trap graph: equal own degrees, different rings.
        A = star_clique_trap_graph()
        X, Y = 0, 5
        for mode in ("dtw", "degree"):
            cfg = Struc2VecConfig(distance_mode=mode, num_walks=12, walk_length=10)
            s2v = Struc2Vec(A, cfg).fit()
            C = cosine_matrix(s2v.embed())
            rows.append({"graph": "trap (star-center vs clique-member)",
                         "distance_mode": mode, "cos_X_Y": float(C[X, Y])})
        # (b) twins graph: both modes should find the twins.
        At = twins_graph()
        for mode in ("dtw", "degree"):
            cfg = Struc2VecConfig(distance_mode=mode, num_walks=16, walk_length=12)
            s2v = Struc2Vec(At, cfg).fit()
            C = cosine_matrix(s2v.embed())
            mean_twin = float(np.mean([C[u, v] for u, v in TWIN_PAIRS]))
            rows.append({"graph": "twins", "distance_mode": mode, "cos_X_Y": mean_twin})
        df = pd.DataFrame(rows)
        for _, r in df.iterrows():
            print(f"  {r['graph']:45s} mode={r['distance_mode']:7s} "
                  f"cos={r['cos_X_Y']:+.3f}")
        print("  Discussion (measured): degree-only distance scores the trap pair")
        print("  nearly as high as it scores TRUE twins -- it cannot tell 'same")
        print("  degree' from 'same role'. Ring DTW keeps the trap pair far below")
        print("  true twins: full-sequence comparison is exactly what buys the")
        print("  distinction. On the twins graph both modes work, because real")
        print("  twins match on every statistic, so the naive mode suffices THERE.")
        return df

    def plot(self, df: pd.DataFrame) -> str:
        piv = df.pivot(index="graph", columns="distance_mode", values="cos_X_Y")
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        x = np.arange(len(piv))
        w = 0.35
        ax.bar(x - w / 2, piv["dtw"], w, label="DTW on full degree rings", color="tab:blue")
        ax.bar(x + w / 2, piv["degree"], w, label="own-degree difference only", color="tab:orange")
        for xi, v in zip(x - w / 2, piv["dtw"]):
            ax.text(xi, v + 0.02, f"{v:+.2f}", ha="center", fontsize=9)
        for xi, v in zip(x + w / 2, piv["degree"]):
            ax.text(xi, v + 0.02, f"{v:+.2f}", ha="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace(" (", "\n(") for s in piv.index], fontsize=9)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_ylabel("cosine similarity (higher = more similar)")
        ax.set_title("Exercise 2: what full-sequence DTW buys")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        path = "fig_10_s2v_ex2_dtw_vs_degree.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path


@dataclass
class Exercise3Solution:
    """Les Miserables: top-5 structural partners of the hub (Valjean)."""

    top_k: int = 5

    def run(self) -> pd.DataFrame:
        A, names, index = load_les_miserables()
        deg = A.sum(axis=1)
        hub_idx = int(np.argmax(deg))
        hub_name = names[hub_idx]
        print(f"  Les Miserables: {A.shape[0]} nodes, {int(A.sum() // 2)} edges; hub = "
              f"{hub_name} (degree {int(deg[hub_idx])})")
        cfg = Struc2VecConfig(K=3, num_walks=6, walk_length=10)  # lean (docstring A14)
        t0 = time.perf_counter()
        s2v = Struc2Vec(A, cfg).fit()
        t_fit = time.perf_counter() - t0
        C = cosine_matrix(s2v.embed())
        base_walks = uniform_walks(A, cfg.num_walks * cfg.K, cfg.walk_length, cfg.seed)
        trainer = SkipGramTrainer(dim=cfg.dim, window=cfg.window, epochs=cfg.epochs,
                                  lr=cfg.lr, batch_size=cfg.batch_size, seed=cfg.seed)
        C_base = cosine_matrix(trainer.fit(base_walks, A.shape[0]))

        def top(C, u, k):
            row = C[u].copy()
            row[u] = -np.inf
            return [int(i) for i in np.argsort(row)[::-1][:k]]

        top_s2v = top(C, hub_idx, self.top_k)
        top_base = top(C_base, hub_idx, self.top_k)
        rows = []
        for method, partners in [("struc2vec", top_s2v), ("baseline", top_base)]:
            for rank, p in enumerate(partners, 1):
                rows.append({
                    "method": method, "rank": rank, "partner": names[p],
                    "degree": int(deg[p]),
                    "cosine": float(C[hub_idx, p]) if method == "struc2vec"
                    else float(C_base[hub_idx, p]),
                })
        df = pd.DataFrame(rows)
        print(f"  top-5 structural partners of {hub_name} (struc2vec, fit {t_fit:.1f}s):")
        for r in rows[: self.top_k]:
            print(f"    {r['rank']}. {r['partner']:12s} degree {r['degree']:2d} "
                  f"cos {r['cosine']:+.3f}")
        print(f"  top-5 for {hub_name} under the homophily baseline: "
              f"{[names[p] for p in top_base]}")
        overlap = len(set(top_s2v) & set(top_base))
        print(f"  methods agree on {overlap}/5 partners -- structural similarity and")
        print("  plot co-membership are genuinely different notions of 'close'.")
        self._extras = {"A": A, "names": names, "hub_idx": hub_idx,
                        "E": s2v.embed(), "top_s2v": top_s2v, "deg": deg}
        return df

    def plot(self, df: pd.DataFrame) -> str:
        A, names, hub_idx, E, top_s2v, deg = (
            self._extras["A"], self._extras["names"], self._extras["hub_idx"],
            self._extras["E"], self._extras["top_s2v"], self._extras["deg"])
        P = PCA(n_components=2).fit_transform(E)
        # Degree quartiles (structural coloring, not community).
        q = np.digitize(deg, np.percentile(deg, [25, 50, 75]))
        fig, ax = plt.subplots(figsize=(8.6, 6.2))
        sc = ax.scatter(P[:, 0], P[:, 1], c=q, cmap="viridis", s=60, edgecolors="k")
        ax.scatter(P[hub_idx, 0], P[hub_idx, 1], s=260, facecolors="none",
                   edgecolors="red", linewidths=2.0, zorder=4)
        ax.annotate(names[hub_idx], (P[hub_idx, 0], P[hub_idx, 1]),
                    fontsize=10, color="red", fontweight="bold",
                    xytext=(8, 8), textcoords="offset points")
        for p in top_s2v:
            ax.scatter(P[p, 0], P[p, 1], s=180, facecolors="none",
                       edgecolors="crimson", linewidths=1.2, linestyle="--", zorder=4)
            ax.annotate(names[p], (P[p, 0], P[p, 1]), fontsize=8,
                        xytext=(6, -10), textcoords="offset points", color="crimson")
        cbar = fig.colorbar(sc, ax=ax, ticks=[0, 1, 2, 3])
        cbar.ax.set_yticklabels(["Q1 (low degree)", "Q2", "Q3", "Q4 (hub)"])
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        ax.set_title(f"Exercise 3: Les Miserables struc2vec embedding, colored by degree "
                     f"quartile\nred = {names[hub_idx]} (hub); dashed circles = its "
                     f"top-5 structural partners")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = "fig_10_s2v_ex3_lesmis.png"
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
        print("torch + torch_geometric importable: you could benchmark against a "
              "torch skip-gram; this module remains pure numpy.")
    except ImportError:
        print("torch / torch_geometric not installed (expected on the teaching machine): "
              "the pure-numpy implementation above is the complete, tested path. PyG "
              "has no stock struc2vec class anyway (card: 'N/A (Custom)').")


# ---------------------------------------------------------------------------
# main driver
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    set_global_seed(42)

    section(MODULE_TITLE)
    print("Structural role embeddings in pure numpy: ring DTW -> multilayer walks "
          "-> skip-gram, with a DeepWalk-style homophily baseline.")
    optional_torch_note()

    section("GLOSSARY")
    GLOSSARY.print_glossary()
    print("\nlookup example -- GLOSSARY.lookup('Structural equivalence').eli5:")
    print(f"  {GLOSSARY.lookup('Structural equivalence').eli5}")

    section("HAPPY PATH 1: THE TWINS EXPERIMENT (the concept, proven)")
    twins = twins_experiment()

    section("HAPPY PATH 2: KARATE -- STRUCTURAL ROLES vs COMMUNITY")
    kar = karate_role_experiment()

    edge_results = demonstrate_edge_cases()

    eli5_walkthrough()

    section("FIGURES")
    fig1 = make_figure_twins_graph(twins["A"])
    print(f"saved {fig1}")
    fig2 = make_figure_similarity_heatmaps(Struc2Vec(twins["A"], twins["config"]))
    print(f"saved {fig2}")
    fig3 = make_figure_pca_comparison(twins)
    print(f"saved {fig3}")
    fig4 = make_figure_karate_roles(kar)
    print(f"saved {fig4}")

    section("EXERCISE SOLUTIONS")
    print("Exercise 1: sweep K in {1, 2, 3} on the twins graph")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    print(df1.to_string(index=False))
    print(f"saved {ex1.plot(df1)}")
    print("\nExercise 2: DTW vs own-degree distance (trap graph + twins)")
    ex2 = Exercise2Solution()
    df2 = ex2.run()
    print(df2.to_string(index=False))
    print(f"saved {ex2.plot(df2)}")
    print("\nExercise 3: Les Miserables -- Valjean's structural partners")
    ex3 = Exercise3Solution()
    df3 = ex3.run()
    print(df3.to_string(index=False))
    print(f"saved {ex3.plot(df3)}")

    # -----------------------------------------------------------------
    section("SELF-CHECK")
    checks = 0

    # 1-4. DTW exact values (deterministic).
    assert dtw_distance([1, 2, 3], [1, 2, 3]) == 0.0
    assert abs(dtw_distance([1, 1], [2, 2]) - 2.0) < 1e-12
    assert abs(dtw_distance([1, 2], [1, 3]) - 1.0) < 1e-12
    assert abs(dtw_distance([5], [1, 2]) - 7.0) < 1e-12
    assert dtw_distance([], []) == 0.0
    checks += 1
    print("PASS 1  DTW exact values: identity=0, [1,1]/[2,2]=2, [1,2]/[1,3]=1, "
          "[5]/[1,2]=7, empty/empty=0")

    # 2. twins graph structure (deterministic).
    A_t = twins["A"]
    hop_t = bfs_distances(A_t)
    assert A_t.shape == (14, 14) and int(A_t.sum() // 2) == 25
    assert [int(hop_t[u, v]) for u, v in TWIN_PAIRS] == [5, 7, 7, 7, 7, 3, 1]
    s2v_check = Struc2Vec(A_t, Struc2VecConfig())
    for k in (1, 2, 3):
        for (u, v) in TWIN_PAIRS:
            assert np.array_equal(s2v_check._ring(u, k), s2v_check._ring(v, k)), \
                f"twin pair ({u},{v}) must have identical rings at k={k}"
    checks += 1
    print("PASS 2  twins graph: 14 nodes, 25 edges, twin distances [5,7,7,7,7,3,1]; "
          "all 7 twin pairs have identical rings at k=1,2,3")

    # 3. THE headline direction: struc2vec twins > baseline twins. At least
    #    6 of 7 pairs individually higher: (11,12) are DIRECT NEIGHBORS on
    #    the bridge, the one pair a homophily method can also pair.
    assert twins["s2v_twin"] > twins["base_twin"]
    assert twins["s2v_far"] > twins["base_far"]
    n_individual = int((twins["df"]["cos_struc2vec"] > twins["df"]["cos_baseline"]).sum())
    assert n_individual >= 6
    checks += 1
    print(f"PASS 3  twin direction: struc2vec {twins['s2v_twin']:+.3f} > baseline "
          f"{twins['base_twin']:+.3f} ({n_individual}/7 pairs individually higher; "
          f"far twins {twins['s2v_far']:+.3f} > {twins['base_far']:+.3f})")

    # 4. Signal vs noise floors. The cross-role mean is the honest noise
    #    floor; the plain random-pair mean is inflated because many non-twin
    #    pairs SHARE a role (all 8 spokes are mutually structurally
    #    identical), which we state rather than hide. The baseline's twin
    #    similarity must sit at-or-below its own random level.
    assert twins["s2v_twin"] > twins["s2v_cross"] + 0.5
    assert twins["s2v_twin"] > twins["s2v_rand"] + 0.3
    assert twins["base_twin"] <= twins["base_rand"] + 0.05, \
        "baseline twin similarity should be at (or below) its random-pair level"
    checks += 1
    print(f"PASS 4  signal vs noise: struc2vec twin {twins['s2v_twin']:+.3f} >> "
          f"cross-role floor {twins['s2v_cross']:+.3f} and random {twins['s2v_rand']:+.3f} "
          f"(random is inflated by same-role pairs); baseline twin "
          f"{twins['base_twin']:+.3f} <= its random {twins['base_rand'] + 0.05:+.3f} "
          "(homophily is blind to twins)")

    # 5. karate: layer-1 similarity makes the OPPOSED hub node 0's #1
    #    structural partner (deterministic), and the embedding's role signal
    #    crosses community lines far more than the baseline's.
    assert kar["f1_top_of_0"] == 33 and kar["f1_of_0_33"] > 0.6
    assert kar["cross_s2v"] > kar["cross_base"] + 0.1
    checks += 1
    print(f"PASS 5  karate roles: f_1(0, 33) = {kar['f1_of_0_33']:.3f} is node 0's "
          f"TOP layer-1 structural partner (the opposed faction leader); "
          f"cross-club fraction struc2vec {kar['cross_s2v']:.3f} > baseline "
          f"{kar['cross_base']:.3f} + 0.1")

    # 6. trap graph sanity (deterministic structure).
    A_trap = star_clique_trap_graph()
    deg_trap = A_trap.sum(axis=1)
    assert deg_trap[0] == 5 and deg_trap[5] == 5
    trap_check = Struc2Vec(A_trap, Struc2VecConfig())
    r0 = np.sort(np.exp(trap_check._ring(0, 1)))
    r5 = np.sort(np.exp(trap_check._ring(5, 1)))
    assert r0.tolist() == [1.0, 1.0, 1.0, 1.0, 2.0]
    assert r5.tolist() == [2.0, 4.0, 4.0, 4.0, 4.0]
    checks += 1
    print("PASS 6  trap graph: deg(0)=deg(5)=5 but ring-1(0)=[1,1,1,1,2] vs "
          "ring-1(5)=[2,4,4,4,4] (equal degrees, different roles)")

    # 7. Exercise 2: degree-only distance scores the trap pair (equal OWN
    #    degrees, different rings) almost like a true twin pair, while
    #    full-ring DTW keeps the trap pair clearly below true twins -- that
    #    gap is exactly what sequence comparison buys.
    trap_dtw = df2[(df2.graph.str.startswith("trap")) & (df2.distance_mode == "dtw")][
        "cos_X_Y"].iloc[0]
    trap_deg = df2[(df2.graph.str.startswith("trap")) & (df2.distance_mode == "degree")][
        "cos_X_Y"].iloc[0]
    twins_dtw = df2[(df2.graph == "twins") & (df2.distance_mode == "dtw")][
        "cos_X_Y"].iloc[0]
    twins_deg = df2[(df2.graph == "twins") & (df2.distance_mode == "degree")][
        "cos_X_Y"].iloc[0]
    assert trap_deg > trap_dtw + 0.3
    assert trap_deg > twins_deg - 0.2, \
        "degree-only mode must mistake the trap pair for (near-)twins"
    assert trap_dtw < twins_dtw - 0.2, \
        "DTW mode must keep the trap pair clearly farther than true twins"
    checks += 1
    print(f"PASS 7  Exercise 2: trap cos(X,Y) degree-only {trap_deg:+.3f} ~= true twins "
          f"under degree mode {twins_deg:+.3f} (mistake made!); DTW keeps the trap pair "
          f"at {trap_dtw:+.3f} << true twins under DTW {twins_dtw:+.3f}")

    # 8. all edge-case demos behaved correctly.
    assert all(edge_results.values()), f"edge-case failures: {edge_results}"
    checks += 1
    print(f"PASS 8  all {len(edge_results)} edge-case demos raised/behaved as documented")

    # 9. determinism: same seed -> identical embeddings.
    A_k, _, _ = load_karate()
    e1 = Struc2Vec(A_k, Struc2VecConfig(num_walks=4, walk_length=8)).fit().embed()
    e2 = Struc2Vec(A_k, Struc2VecConfig(num_walks=4, walk_length=8)).fit().embed()
    assert np.allclose(e1, e2, atol=1e-12)
    checks += 1
    print("PASS 9  reproducibility: same seed -> identical embeddings (atol 1e-12)")

    # 10. embeddings finite, correct shapes.
    assert twins["E_s2v"].shape == (14, 16) and np.isfinite(twins["E_s2v"]).all()
    assert kar["E_s2v"].shape == (34, 16) and np.isfinite(kar["E_s2v"]).all()
    checks += 1
    print("PASS 10 embeddings finite with shapes (14, 16) and (34, 16)")

    # 11. figures exist on disk.
    for p in (fig1, fig2, fig3, fig4, "fig_10_s2v_ex1_k_sweep.png",
              "fig_10_s2v_ex2_dtw_vs_degree.png", "fig_10_s2v_ex3_lesmis.png"):
        assert os.path.exists(p) and os.path.getsize(p) > 5000
    checks += 1
    print("PASS 11 all 7 declared figures saved to the working directory")

    total = time.perf_counter() - t_start
    print()
    print(f"SELF-CHECK PASSED ({checks}/{checks})")
    print(f"total runtime: {total:.1f}s")
    show_figure()


if __name__ == "__main__":
    main()
