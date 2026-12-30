"""
## Author: Awase Khirni Syed
# Copyright 2025 Beta ORI Inc. Canada. All Rights Reserved.
#
# (ELI5)
#
# Three playgrounds for the GNN power-flow lesson. Exercise 1 asks "how
# much food does the model need?" (data budget) and "how far can it
# see?" (depth). Exercise 2 asks "does the street map even matter?" by
# deleting or scrambling the streets. Exercise 3 asks "what happens when
# a street is closed for repairs?" - the model must be re-taught, and
# the numbers show exactly how much that matters.
#
# Purpose:
#     Complete, runnable solutions to Exercises 1-3 of the learning
#     module 005_gnn_power_flow_learning_module.py:
#
#       Exercise 1 - Data budget & depth: sweep dataset size, train
#                   fraction, hidden widths and a 4th GCN layer; measure
#                   test MSE and per-quantity R^2; observe overfitting at
#                   the card's 100-sample budget and the receptive-field
#                   fix for slack-bus power.
#       Exercise 2 - Does the graph matter? GCN vs edge-less MLP vs
#                   randomly-rewired-edges GCN on identical data.
#       Exercise 3 - Contingency (N-1): remove branch 5-7, then
#                   (a) transfer the base-trained model to the damaged
#                   grid without retraining, (b) retrain on it.
#
#     Design principles
#     ----------------
#     - DRY - every experiment funnels through ONE `run_training()`
#       helper (dataset -> split -> normalise -> train -> evaluate);
#       the three solutions only vary its parameters. All heavy
#       machinery (case, solver, GCN, trainer, figures helpers) is
#       imported from the learning module - nothing is duplicated.
#     - Dataclasses - each solution is a `@dataclass` with `run()` and
#       `plot()` methods, trivially instantiable and inspectable.
#     - Reproducibility - the module's seed convention (42) drives every
#       run; identical seeds give bit-identical results.
#
# Source of datasets
# ------------------
#     All data is generated at runtime by the learning module's
#     SyntheticDatasetGenerator (embedded Newton-Raphson solver on the
#     WSCC-style 9-bus grid, seed 42; see Section 5 of the module's
#     docstring). Exercise 3 additionally builds a pydantic variant of
#     the grid with branch 5-7 removed - the classic N-1 contingency.
#     No external files are downloaded; the whole script runs offline.
#
# Usage
# -----
#     Must sit NEXT TO 005_gnn_power_flow_learning_module.py (it imports
#     it through importlib because the module's name starts with a
#     digit - Python cannot `import 005_...` syntactically).
#
#         python3 005_gnn_power_flow_exercises.py
#
#     Saves fig_005_ex1.png, fig_005_ex2.png, fig_005_ex3.png in the
#     current working directory. Runtime ~60-90 s on 2 CPU cores.
#
# Dependencies
# ------------
#     Identical to the learning module: Python 3.10+, numpy, pandas,
#     matplotlib, torch, pydantic (torch-geometric optional).
#
# MEASURED RESULTS (this exact file, seed 42, 2 CPU cores; ±~1% on other
# machines, exact 0 on the same machine)
# ---------------------------------------------------------------------
# Exercise 1 (data budget & depth), test MSE / P R^2 / V R^2:
#     n=100 (the card's budget)   1.563 / -0.39 / 0.66  <- severe overfit
#     n=300 (module default)     0.415 / +0.34 / 0.91
#     n=600                      0.357 / +0.40 / 0.93
#     fraction 0.3 / 0.7         0.466 / 0.340
#     hidden (8,4) / (64,32)     0.526 / 0.386   (starved / marginal)
#     4 layers (32,16,8)         0.210 / +0.77 / 0.96  <- receptive-field
#                                                         fix for slack P
# Exercise 2 (does the graph matter?), test MSE / delta R^2 / V R^2:
#     GCN (true edges)           0.415 / 0.96 / 0.91
#     MLP (no edges)             0.741 / 0.86 / 0.96  (V is local!)
#     GCN (rewired)              0.419 / 0.95 / 0.88  (structure damaged)
# Exercise 3 (contingency N-1, branch 5-7 out), test MSE / V R^2:
#     base -> base               0.415 / 0.91   (reference)
#     base -> N-1, no retrain    30.244 / 0.08  <- 72x worse: topology is
#                                                 part of the hypothesis
#     N-1 -> N-1, retrained       0.463 / 0.96  (recovered)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Third party
# ---------------------------------------------------------------------------
import matplotlib

import os

if os.name == "posix" and not os.environ.get("DISPLAY"):
    import sys as _sys

    if _sys.platform.startswith("linux"):
        matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
import torch                     # noqa: E402

# ---------------------------------------------------------------------------
# Import the learning module (its filename starts with a digit, so a plain
# `import` is impossible; importlib handles it cleanly).
# ---------------------------------------------------------------------------
MODULE_PATH = Path(__file__).with_name("005_gnn_power_flow_learning_module.py")


def _load_learning_module():
    """Load 005_gnn_power_flow_learning_module.py as `pf`."""
    if not MODULE_PATH.exists():
        raise FileNotFoundError(
            f"{MODULE_PATH.name} not found next to this file - the "
            "exercises build on the learning module."
        )
    spec = importlib.util.spec_from_file_location("pf_learning_module", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["pf_learning_module"] = module
    spec.loader.exec_module(module)
    return module


pf = _load_learning_module()


# ===========================================================================
# SHARED TRAINING HELPER - the DRY seam every exercise flows through
# ===========================================================================


@dataclass
class TrainingRun:
    """Everything one `run_training` call produced (for later inspection)."""

    label: str
    case: pf.GridCaseModel
    df: pd.DataFrame
    dataset: pf.GraphDataset
    train_ds: pf.GraphDataset
    test_ds: pf.GraphDataset
    model: pf.GCNRegressor
    trainer: pf.GCNTrainer
    train_report: pf.EvaluationReport
    test_report: pf.EvaluationReport
    x_normalizer: pf.FeatureNormalizer
    y_normalizer: pf.FeatureNormalizer

    def metrics_row(self) -> Dict[str, object]:
        """One flat row: losses + per-quantity RMSE/R^2 of the TEST split."""
        row: Dict[str, object] = dict(
            run=self.label,
            n_train=self.train_ds.n_samples,
            train_mse=self.train_report.normalized_mse,
            test_mse=self.test_report.normalized_mse,
        )
        for m in self.test_report.per_quantity:
            row[f"{m.quantity}_rmse"] = m.rmse
            row[f"{m.quantity}_r2"] = m.r2
        return row


def run_training(
    case: pf.GridCaseModel,
    label: str,
    *,
    n_samples: int = 300,
    seed: int = pf.RANDOM_SEED,
    fraction: float = 0.5,
    hidden_dims: Sequence[int] = (32, 16),
    epochs: int = 3001,
    edge_index: Optional[torch.Tensor] = None,
) -> TrainingRun:
    """Generate data on `case`, train a GCN, evaluate - one DRY function.

    ``edge_index`` defaults to the case's own topology but can be
    overridden (Exercise 2 feeds an empty list = no-graph MLP, and a
    rewired list). Everything else follows the module's protocol:
    per-channel normalisation fit on the TRAIN split, full-batch Adam,
    per-quantity physical evaluation.
    """
    df, _stats = pf.SyntheticDatasetGenerator(case, n_samples=n_samples, seed=seed).generate()
    dataset = pf.GraphDataset.from_dataframe(df, case)
    train_ds, test_ds = dataset.split(fraction)
    x_normalizer = pf.FeatureNormalizer().fit(train_ds.x.numpy())
    y_normalizer = pf.FeatureNormalizer().fit(train_ds.y.numpy())
    x_train, y_train = x_normalizer.transform(train_ds.x), y_normalizer.transform(train_ds.y)
    x_test, y_test = x_normalizer.transform(test_ds.x), y_normalizer.transform(test_ds.y)
    torch.manual_seed(seed)                       # reproducible initialisation
    model = pf.GCNRegressor(
        edge_index if edge_index is not None else case.edge_index(),
        dataset.n_nodes,
        hidden_dims=hidden_dims,
    )
    trainer = pf.GCNTrainer(
        model, pf.TrainingConfig(epochs=epochs, seed=seed, verbose=False)
    ).fit(x_train, y_train, x_test, y_test)
    masks = dataset.target_masks()
    train_report = trainer.evaluate(x_train, y_train, y_normalizer, masks)
    test_report = trainer.evaluate(x_test, y_test, y_normalizer, masks)
    return TrainingRun(
        label=label, case=case, df=df, dataset=dataset, train_ds=train_ds,
        test_ds=test_ds, model=model, trainer=trainer, train_report=train_report,
        test_report=test_report, x_normalizer=x_normalizer, y_normalizer=y_normalizer,
    )


def transfer_weights(source: torch.nn.Module, target: torch.nn.Module) -> None:
    """Copy TRAINABLE parameters between two GCNRegressors, buffers excluded.

    Why not state_dict()? It would also copy ``a_hat`` - the cached
    adjacency - and clobber the target's own topology. Weights are tied
    to features; the graph lives in the buffer (Exercise 3's lesson).
    """
    with torch.no_grad():
        for (_, src), (_, dst) in zip(source.named_parameters(), target.named_parameters()):
            dst.copy_(src)


# ===========================================================================
# EXERCISE 1 - Data budget and depth
# ===========================================================================


@dataclass
class Exercise1Solution:
    """Sweep dataset size / train fraction / width / depth; tabulate test MSE.

    The 100-sample arm reproduces the technical card's exact budget and
    shows the overfitting the card's single-scalar normalisation hid
    (train << test). The 4-layer arm shows the receptive-field fix for
    slack-bus power: the slack sits 4 hops from load bus 8, so a 3-layer
    GCN physically cannot see everything that determines its P.
    """

    case: pf.GridCaseModel = None            # set in __post_init__ (default case)
    epochs: int = 3001
    seed: int = pf.RANDOM_SEED

    def __post_init__(self) -> None:
        if self.case is None:
            self.case = pf.make_wscc9_case()

    def run(self) -> pd.DataFrame:
        """Execute every arm; return one row per run."""
        configs: List[Tuple[str, dict]] = [
            ("A: n=100 (card budget)", dict(n_samples=100)),
            ("A: n=300 (default)", dict(n_samples=300)),
            ("A: n=600 (data-rich)", dict(n_samples=600)),
            ("B: fraction 0.3", dict(fraction=0.3)),
            ("B: fraction 0.7", dict(fraction=0.7)),
            ("C: hidden (8,4)", dict(hidden_dims=(8, 4))),
            ("C: hidden (64,32)", dict(hidden_dims=(64, 32))),
            ("D: 4 layers (32,16,8)", dict(hidden_dims=(32, 16, 8))),
        ]
        rows = []
        for label, kwargs in configs:
            run = run_training(self.case, label, epochs=self.epochs, seed=self.seed, **kwargs)
            rows.append(run.metrics_row())
            print(
                f"  {label:26s} n_train={run.train_ds.n_samples:4d}  "
                f"train MSE {run.train_report.normalized_mse:.3f}  "
                f"test MSE {run.test_report.normalized_mse:.3f}  "
                f"P R^2 {run.test_report.per_quantity[0].r2:+.2f}  "
                f"V R^2 {run.test_report.per_quantity[2].r2:+.2f}"
            )
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame, save_to: str = "fig_005_ex1.png") -> None:
        """Three panels: budget curve, width/depth bars, depth effect on R^2."""
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))
        # (1) data-budget curve -------------------------------------------------
        arms = df[df["run"].str.startswith("A")]
        ax1.plot(arms["n_train"], arms["train_mse"], "o-", color="steelblue", label="train MSE")
        ax1.plot(arms["n_train"], arms["test_mse"], "s-", color="darkorange", label="test MSE")
        for _, r in arms.iterrows():
            ax1.annotate(f"n_train={int(r.n_train)}", (r.n_train, r.test_mse),
                         textcoords="offset points", xytext=(4, 8), fontsize=8)
        ax1.set_xlabel("number of training samples")
        ax1.set_ylabel("normalised MSE")
        ax1.set_title("Arm A - data budget (the card's 100 overfits)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        # (2) width & depth bars ------------------------------------------------
        sub = df[df["run"].str.startswith(("B", "C", "D"))]
        labels = list(sub["run"])
        xpos = np.arange(len(sub))
        ax2.bar(xpos - 0.2, sub["train_mse"], 0.4, label="train MSE", color="steelblue")
        ax2.bar(xpos + 0.2, sub["test_mse"], 0.4, label="test MSE", color="darkorange")
        ax2.set_xticks(xpos)
        ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax2.set_ylabel("normalised MSE")
        ax2.set_title("Arms B-D - fraction, width, depth")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend()
        # (3) the receptive-field fix -------------------------------------------
        base = df[df["run"] == "A: n=300 (default)"].iloc[0]
        deep = df[df["run"] == "D: 4 layers (32,16,8)"].iloc[0]
        quantities = ["P", "Q", "V", "delta"]
        xq = np.arange(len(quantities))
        ax3.bar(xq - 0.2, [base[f"{q}_r2"] for q in quantities], 0.4,
               label="3 layers (card)", color="steelblue")
        ax3.bar(xq + 0.2, [deep[f"{q}_r2"] for q in quantities], 0.4,
               label="4 layers", color="seagreen")
        ax3.axhline(0, color="grey", lw=0.8)
        ax3.set_xticks(xq)
        ax3.set_xticklabels(["P [MW]", "Q [MVAr]", "V [p.u.]", "delta [deg]"])
        ax3.set_ylabel("test R^2")
        ax3.set_title("Depth fixes the 4-hop blind spot (slack-bus P)")
        ax3.grid(True, axis="y", alpha=0.3)
        ax3.legend()
        fig.tight_layout()
        fig.savefig(save_to, dpi=150)
        pf.show_and_close(fig)
        print(f"[Ex1] Figure saved: {Path(save_to).resolve()}")


# ===========================================================================
# EXERCISE 2 - Does the graph matter? (GCN vs MLP vs rewired edges)
# ===========================================================================


@dataclass
class Exercise2Solution:
    """Three architectures, identical data and training protocol.

    GCN (true edges)  : the module's model - messages follow real lines.
    MLP (no edges)    : A_hat = identity - each bus sees only itself.
                        (a GCN on an edge-less graph IS a plain MLP!)
    GCN (rewired)    : same degree budget, random endpoints - the map
                        exists but the streets go to the wrong houses.

    Measured lesson (seed 42, test split): the graph is decisive for the
    SYSTEM-WIDE quantities - overall test MSE 0.41 (GCN) vs 0.74 (MLP),
    voltage-ANGLE R^2 0.96 vs 0.86, reactive Q R^2 0.89 vs 0.85 - because
    angles and reactive power are shaped by power flowing through the
    network. The honest nuance: LOCAL voltage magnitude at a loaded bus
    is dominated by that bus's own injection (electricity is local!), so
    the MLP stays competitive on V (R^2 0.96). Rewiring the edges keeps
    the overall MSE but quietly breaks the angle/reactive structure
    (delta R^2 0.95, P R^2 +0.09 vs +0.34): wrong neighbours = wrong
    messages.
    """

    case: pf.GridCaseModel = None
    epochs: int = 3001
    seed: int = pf.RANDOM_SEED
    n_samples: int = 300

    def __post_init__(self) -> None:
        if self.case is None:
            self.case = pf.make_wscc9_case()

    def _rewired_edges(self) -> torch.Tensor:
        """Same 18 directed edges, destinations shuffled (seeded)."""
        edge = self.case.edge_index()
        generator = torch.Generator().manual_seed(self.seed + 1)
        perm = torch.randperm(edge.shape[1], generator=generator)
        return torch.stack([edge[0], edge[1][perm]])

    def run(self) -> pd.DataFrame:
        rows = []
        specs = [
            ("GCN (true edges)", self.case.edge_index(), (32, 16)),
            ("MLP (no edges)", torch.zeros((2, 0), dtype=torch.long), (32, 16)),
            ("GCN (rewired)", self._rewired_edges(), (32, 16)),
        ]
        for label, edges, hidden in specs:
            run = run_training(
                self.case, label, n_samples=self.n_samples, epochs=self.epochs,
                seed=self.seed, hidden_dims=hidden, edge_index=edges,
            )
            rows.append(run.metrics_row())
            print(
                f"  {label:18s} test MSE {run.test_report.normalized_mse:.3f} | "
                + "  ".join(
                    f"{m.quantity} R^2 {m.r2:+.2f}"
                    for m in run.test_report.per_quantity
                )
            )
        return pd.DataFrame(rows)

    def plot(self, df: pd.DataFrame, save_to: str = "fig_005_ex2.png") -> None:
        """Left: overall test MSE. Right: per-quantity R^2 per architecture."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        xpos = np.arange(len(df))
        colors = ["seagreen", "steelblue", "indianred"]
        ax1.bar(xpos, df["test_mse"], color=colors)
        ax1.set_xticks(xpos)
        ax1.set_xticklabels(df["run"], rotation=15, fontsize=9)
        ax1.set_ylabel("test MSE (normalised, lower is better)")
        ax1.set_title("Exercise 2 - overall accuracy")
        ax1.grid(True, axis="y", alpha=0.3)
        quantities = ["P", "Q", "V", "delta"]
        width = 0.26
        for k, (_, row) in enumerate(df.iterrows()):
            ax2.bar(
                np.arange(len(quantities)) + (k - 1) * width,
                [row[f"{q}_r2"] for q in quantities],
                width, label=row["run"], color=colors[k],
            )
        ax2.axhline(0, color="grey", lw=0.8)
        ax2.set_xticks(range(len(quantities)))
        ax2.set_xticklabels(["P [MW]", "Q [MVAr]", "V [p.u.]", "delta [deg]"])
        ax2.set_ylabel("test R^2 (higher is better)")
        ax2.set_title("Exercise 2 - per-quantity accuracy")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(save_to, dpi=150)
        pf.show_and_close(fig)
        print(f"[Ex2] Figure saved: {Path(save_to).resolve()}")


# ===========================================================================
# EXERCISE 3 - Contingency (N-1): what if branch 5-7 trips?
# ===========================================================================


@dataclass
class Exercise3Solution:
    """Train on the intact grid; test on the damaged grid - and retrain.

    Three evaluations:
      base -> base    : the reference (sanity - the module's own result)
      base -> N-1     : transfer WITHOUT retraining. Weights are copied
                        into a model whose A_hat buffer encodes the
                        damaged topology, then evaluated on N-1 data.
      N-1 -> N-1      : retrained from scratch on the damaged grid.

    Lesson: a GCN's weights are entangled with their graph. Topology
    changes must be represented as INPUT (or retrained on) - they do
    not come for free. This is precisely why control rooms train on
    contingency decks, not just the base case.
    """

    epochs: int = 3001
    seed: int = pf.RANDOM_SEED
    n_samples: int = 300
    out_branch: Tuple[int, int] = (5, 7)   # the line that trips

    def _build_n1_case(self) -> pf.GridCaseModel:
        """Pydantic variant of the grid without branch 5-7 (re-validated)."""
        base = pf.make_wscc9_case()
        keep = [
            b for b in base.branches
            if {b.from_bus, b.to_bus} != set(self.out_branch)
        ]
        return pf.GridCaseModel(
            name=f"WSCC-style 9-bus N-1 (line {self.out_branch[0]}-{self.out_branch[1]} out)",
            buses=base.buses,
            branches=keep,
        )

    def run(self) -> pd.DataFrame:
        base_case = pf.make_wscc9_case()
        n1_case = self._build_n1_case()
        print(f"  base case branches: {len(base_case.branches)} | "
              f"N-1 case branches: {len(n1_case.branches)} "
              f"(removed {self.out_branch[0]}-{self.out_branch[1]})")
        # (1) reference and (3) retrained arms via the shared helper ------
        base_run = run_training(base_case, "base -> base (reference)",
                                 n_samples=self.n_samples, epochs=self.epochs, seed=self.seed)
        n1_run = run_training(n1_case, "N-1 -> N-1 (retrained)",
                              n_samples=self.n_samples, epochs=self.epochs, seed=self.seed)
        # (2) transfer arm: same data as the N-1 run, base model weights --
        # Same seed => identical load draws on both grids => a fair duel.
        torch.manual_seed(self.seed)
        transfer_model = pf.GCNRegressor(n1_run.dataset.edge_index, n1_run.dataset.n_nodes,
                                         hidden_dims=(32, 16))
        transfer_weights(base_run.model, transfer_model)
        x_test = base_run.x_normalizer.transform(n1_run.test_ds.x)
        y_test = base_run.y_normalizer.transform(n1_run.test_ds.y)
        transfer_trainer = pf.GCNTrainer(transfer_model, pf.TrainingConfig(seed=self.seed))
        transfer_report = transfer_trainer.evaluate(
            x_test, y_test, base_run.y_normalizer, n1_run.dataset.target_masks()
        )
        rows = [base_run.metrics_row()]
        row = dict(
            run="base -> N-1 (transfer)",
            n_train=base_run.train_ds.n_samples,
            train_mse=float("nan"),       # not a training run - meaningless
            test_mse=transfer_report.normalized_mse,
        )
        for m in transfer_report.per_quantity:
            row[f"{m.quantity}_rmse"] = m.rmse
            row[f"{m.quantity}_r2"] = m.r2
        rows.append(row)
        rows.append(n1_run.metrics_row())
        df = pd.DataFrame(rows)
        for _, r in df.iterrows():
            print(
                f"  {r['run']:24s} test MSE {r['test_mse']:8.3f} | "
                f"P R^2 {r['P_r2']:+.2f}  Q R^2 {r['Q_r2']:+.2f}  "
                f"V R^2 {r['V_r2']:+.2f}  delta R^2 {r['delta_r2']:+.2f}"
            )
        return df

    def plot(self, df: pd.DataFrame, save_to: str = "fig_005_ex3.png") -> None:
        """Left: test MSE per arm. Right: voltage RMSE per arm."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        xpos = np.arange(len(df))
        colors = ["seagreen", "indianred", "steelblue"]
        ax1.bar(xpos, df["test_mse"], color=colors)
        for i, v in enumerate(df["test_mse"]):
            ax1.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
        ax1.set_xticks(xpos)
        ax1.set_xticklabels(df["run"], rotation=15, fontsize=9)
        ax1.set_ylabel("test MSE (normalised, lower is better)")
        ax1.set_title("Exercise 3 - contingency performance")
        ax1.grid(True, axis="y", alpha=0.3)
        ax2.bar(xpos, df["V_rmse"], color=colors)
        for i, v in enumerate(df["V_rmse"]):
            ax2.text(i, v, f"{v*1000:.1f} mp.u.", ha="center", va="bottom", fontsize=9)
        ax2.set_xticks(xpos)
        ax2.set_xticklabels(df["run"], rotation=15, fontsize=9)
        ax2.set_ylabel("voltage RMSE [p.u.]")
        ax2.set_title("Exercise 3 - voltage accuracy (milli-p.u. labels)")
        ax2.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(save_to, dpi=150)
        pf.show_and_close(fig)
        print(f"[Ex3] Figure saved: {Path(save_to).resolve()}")


# ===========================================================================
# DRIVER
# ===========================================================================


def main() -> None:
    """Run all three exercise solutions with clear headers."""
    pd.set_option("display.width", 200)

    pf.section("EXERCISE 1 - Data budget and depth")
    ex1 = Exercise1Solution()
    df1 = ex1.run()
    print()
    print(df1.to_string(index=False))
    ex1.plot(df1, save_to="fig_005_ex1.png")

    pf.section("EXERCISE 2 - Does the graph matter? (GCN vs MLP vs rewired)")
    ex2 = Exercise2Solution()
    df2 = ex2.run()
    print()
    print(df2.to_string(index=False))
    ex2.plot(df2, save_to="fig_005_ex2.png")

    pf.section("EXERCISE 3 - Contingency (N-1): branch 5-7 out of service")
    ex3 = Exercise3Solution()
    df3 = ex3.run()
    print()
    print(df3.to_string(index=False))
    ex3.plot(df3, save_to="fig_005_ex3.png")

    pf.section("DONE")
    print("Figures: fig_005_ex1.png, fig_005_ex2.png, fig_005_ex3.png")
    print("Interpretation notes are in each solution class's docstring.")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Instructions to execute (linux/mac flavour recommended):
#   python3 -m venv .
#   source bin/activate
#   pip3 install numpy pandas matplotlib torch pydantic
#   python3 005_gnn_power_flow_exercises.py
#
# Requires 005_gnn_power_flow_learning_module.py in the same directory.
# ---------------------------------------------------------------------------
