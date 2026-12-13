"""Create the Task 8 performance report and figures from saved measurements."""

import argparse
import json
from itertools import combinations
from pathlib import Path
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from matplotlib.backends.backend_pdf import PdfPages

from backend.experiments import RUNS, SIZES, paired

NAMES = {
    "gaussian_nb": "Gaussian NB",
    "decision_tree": "Decision Tree",
    "linear_svm": "Linear SVM",
}
GREEN = "#126854"


def table(axis, headers, rows, size=8):
    axis.axis("off")
    rendered = axis.table(
        cellText=rows or [["No measurements available", *([""] * (len(headers) - 1))]],
        colLabels=headers, cellLoc="left", loc="center"
    )
    # Keep text sizes consistent across tables with different row counts.
    rendered.auto_set_font_size(False)
    rendered.set_fontsize(size)
    rendered.scale(1, 1.22)
    for (row, _), cell in rendered.get_celld().items():
        cell.set_edgecolor("#dbe6dd")
        if row == 0:
            cell.set_facecolor("#dcefe4")
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f4f8f4")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric_plot(axis, metrics, key, label):
    for (model, name), color in zip(NAMES.items(), ("#126854", "#ad4f29", "#3a61a7")):
        for mode, style in [("keep", "-"), ("exclude", "--")]:
            rows = metrics.loc[(metrics["model"] == model) & (metrics["mode"] == mode)].sort_values("training_percent")
            if not rows.empty:
                axis.plot(rows.training_percent, rows[key], style, color=color, marker="o", label=f"{name}, {mode}")
    axis.set(xlabel="Training partition used (%)", ylabel=label, xticks=SIZES)
    axis.legend(fontsize=7, ncols=2)
    axis.grid(alpha=.25)


def report(root: Path) -> None:
    keep = pd.DataFrame(read_json(root / "keep.json")["models"])
    excluded_file = root / "exclude.json"
    excluded = (
        pd.DataFrame(read_json(excluded_file)["models"])
        if excluded_file.exists()
        else keep.iloc[:0]
    )
    # Combine benchmark records while preserving the keep and exclude labels.
    metrics = pd.concat([keep, excluded], ignore_index=True)
    tuning = read_json(root / "tuning.json")
    proposal = read_json(root / "proposal.json")
    telemetry = pd.read_csv(root / "agent-telemetry.csv")
    telemetry = telemetry.loc[telemetry["training_percent"].isin(SIZES) & telemetry["outliers_excluded"].eq(0)]
    effects = []
    # Match prediction rows before interpreting paired comparisons.
    model_pairs = []
    for size in SIZES:
        preds = pd.read_csv(root / str(size) / "keep-predictions.csv")
        for left, right in combinations(NAMES, 2):
            model_pairs.append({
                "training_percent": size, "left_model": left, "right_model": right,
                **paired(preds.actual.to_numpy(), preds[left].to_numpy(), preds[right].to_numpy()),
            })
    pd.DataFrame(model_pairs).to_csv(root / "paired-model-tests.csv", index=False)
    for size in SIZES:
        if excluded.empty:
            break
        before = pd.read_csv(root / str(size) / "keep-predictions.csv")
        after = pd.read_csv(root / str(size) / "exclude-predictions.csv")
        if not before[["source_row", "actual"]].equals(after[["source_row", "actual"]]):
            raise ValueError("Outlier comparison holdouts differ.")
        for model in NAMES:
            original = keep.loc[
                (keep["training_percent"] == size) & (keep["model"] == model)
            ].iloc[0]
            changed = excluded.loc[
                (excluded["training_percent"] == size) & (excluded["model"] == model)
            ].iloc[0]
            effects.append(
                {
                    "training_percent": size,
                    "model": model,
                    "f1_delta_pp": 100 * (changed.f1 - original.f1),
                    "recall_delta_pp": 100 * (changed.recall - original.recall),
                    **paired(
                        before.actual.to_numpy(),
                        after[model].to_numpy(),
                        before[model].to_numpy(),
                    ),
                }
            )
    if effects:
        pd.DataFrame(effects).to_csv(root / "outlier-effects.csv", index=False)

    # Generate the report and reusable charts from the saved measurement files.
    with PdfPages(
        root / "performance-report.pdf",
        metadata={"Title": "PhiUSIIL performance analysis"},
    ) as pdf:
        fig = plt.figure(figsize=(8.3, 11.7), layout="constrained")
        axes = fig.subplots(3, 1, gridspec_kw={"height_ratios": [0.72, 2.7, 1.65]})
        fig.suptitle(
            "PhiUSIIL Performance Analysis", fontsize=20, color=GREEN, fontweight="bold"
        )
        axes[0].axis("off")
        axes[0].text(
            0, 0.88, "Data and protocol", fontweight="bold", transform=axes[0].transAxes
        )
        axes[0].text(
            0,
            0.66,
            "235,795 source rows. 188,295 training rows. 47,075 fixed hostname-grouped holdout rows.\n"
            "Phishing is positive (label 0). Seed 42. Imputation and scaling are fitted per\n"
            "training sample. The keep and exclude runs share their samples, preprocessing and holdout.\n"
            "The paired test compares errors on the same holdout. P values are exploratory and unadjusted.",
            va="top",
            fontsize=9,
            transform=axes[0].transAxes,
        )
        table(
            axes[1],
            [
                "Train",
                "Mask",
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "Fit+pred s",
                "RSS MiB",
            ],
            [
                [
                    f"{r.training_percent}%",
                    r.mode,
                    NAMES[r.model],
                    f"{r.accuracy:.4f}",
                    f"{r.precision:.4f}",
                    f"{r.recall:.4f}",
                    f"{r.f1:.4f}",
                    f"{r.runtime_seconds:.3f}",
                    f"{r.peak_rss_mib:.1f}",
                ]
                for r in metrics.itertuples()
            ],
            size=7,
        )
        metric_plot(axes[2], metrics, "runtime_seconds", "Fit and prediction (s)")
        chart, axis = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
        metric_plot(axis, metrics, "runtime_seconds", "Fit and prediction (s)")
        chart.savefig(root / "runtime-chart.png", dpi=180)
        plt.close(chart)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(
            3,
            1,
            figsize=(8.3, 11.7),
            layout="constrained",
            gridspec_kw={"height_ratios": [1.8, 1, 1.6]},
        )
        fig.suptitle(
            "Parameter and Outlier Effects", fontsize=18, color=GREEN, fontweight="bold"
        )
        axes[0].set_title(
            f"Training-only parameter validation ({tuning['validation_rows']:,} rows)",
            loc="left",
        )
        table(
            axes[0],
            ["Classifier", "Parameter", "Value", "Validation F1", "Runtime (s)"],
            [
                [
                    NAMES[r["model"]],
                    r["parameter"],
                    str(r["value"]),
                    f"{r['f1']:.5f}",
                    f"{r['runtime_seconds']:.3f}",
                ]
                for r in tuning["validation"]
            ],
        )
        axes[1].set_title("Selected settings on the fixed holdout", loc="left")
        table(
            axes[1],
            ["Classifier", "Selected setting", "Holdout F1", "Paired p vs default"],
            [
                [
                    NAMES[r["model"]],
                    str(r["selected"]),
                    f"{r['f1']:.5f}",
                    f"{r['paired_vs_default']['mcnemar_exact_p']:.3g}",
                ]
                for r in tuning["final_holdout"]
            ],
        )
        axes[2].set_title(
            "Outlier exclusions compared with keeping all training rows", loc="left"
        )
        table(
            axes[2],
            [
                "Training",
                "Classifier",
                "F1 change (pp)",
                "Recall change (pp)",
                "Paired p",
            ],
            [
                [
                    f"{r['training_percent']}%",
                    NAMES[r["model"]],
                    f"{r['f1_delta_pp']:+.3f}",
                    f"{r['recall_delta_pp']:+.3f}",
                    f"{r['mcnemar_exact_p']:.3g}",
                ]
                for r in effects
            ]
            or [["Pending", "", "", "", ""]],
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(8.3, 11.7),
            layout="constrained",
            gridspec_kw={"height_ratios": [4, 1]},
        )
        fig.suptitle(
            "Agent Runtime and Gemini Overhead",
            fontsize=18,
            color=GREEN,
            fontweight="bold",
        )
        table(
            axes[0],
            ["Training", "Agent", "Stage wall (s)", "Gemini calls", "LLM wall (s)"],
            [
                [
                    f"{r.training_percent}%",
                    r.agent.removesuffix("_agent"),
                    "—" if r.agent == "main_agent" else f"{r.stage_wall_seconds:.2f}",
                    r.llm_calls,
                    f"{r.llm_wall_seconds:.2f}",
                ]
                for r in telemetry.sort_values(
                    ["training_percent", "agent"]
                ).itertuples()
            ],
        )
        axes[1].axis("off")
        best = keep.loc[keep.groupby("training_percent")["f1"].idxmax()].sort_values(
            "training_percent"
        )
        conclusion = ", ".join(
            f"{int(r.training_percent)}% {NAMES[r.model]} ({r.f1:.4f})"
            for r in best.itertuples()
        )
        axes[1].text(
            0, 0.96, "Interpretation", fontweight="bold", transform=axes[1].transAxes
        )
        axes[1].text(
            0,
            0.84,
            f"Best keep-all holdout F1 by size: {conclusion}.\n"
            "Agent timings use recorded live Gemini runs. LLM wall time includes provider pacing.\n"
            "Peak RSS covers Python, loaded arrays and the classifier in a fresh worker.\n"
            "The benchmark measures exclusion, with detection measured separately in proposal.json.\n"
            "UCI data source: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
            va="top",
            fontsize=8,
            transform=axes[1].transAxes,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(8.3, 11.7), layout="constrained")
        fig.suptitle("Quality and Memory Across Training Sizes", fontsize=18, color=GREEN, fontweight="bold")
        metric_plot(axes[0], metrics, "f1", "Phishing F1")
        metric_plot(axes[1], metrics, "peak_rss_mib", "Peak worker RSS (MiB)")
        fig.savefig(root / "quality-memory.png", dpi=180)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "task8")
    report(parser.parse_args().output)
