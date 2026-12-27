"""Stage 5: Aggregate evaluation, plots, word clouds, error analysis, and quality gate."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import hydra
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import plot_learning_curves
from src.utils.config import CONFIG_DIR, resolve_path, save_resolved_config
from src.utils.tracking import configure_mlflow, get_dvc_data_metadata, get_git_metadata

MODEL_ORDER = ["logreg", "naive_bayes", "lstm"]


def generate_model_comparison_plot(
    summary_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Create a grouped bar chart comparing Test Accuracy and Macro F1 across models."""
    df_plot = pd.DataFrame(summary_rows)
    melted = df_plot.melt(
        id_vars=["model"],
        value_vars=["test_accuracy", "test_macro_f1"],
        var_name="metric",
        value_name="score",
    )
    melted["metric"] = melted["metric"].replace(
        {"test_accuracy": "Accuracy", "test_macro_f1": "Macro F1"}
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax, palette="viridis")
    ax.set_ylim(0.80, 1.01)
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_title("Model Comparison on Held-Out BBC Test Set")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=9, padding=2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_combined_confusion_matrices(
    predictions: dict[str, dict[str, np.ndarray]],
    metrics_by_model: dict[str, dict[str, float]],
    class_names: list[str],
    out_path: Path,
) -> None:
    """Render side-by-side confusion matrices for all evaluated models."""
    names = [m for m in MODEL_ORDER if m in predictions]
    fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4.6))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        cm = confusion_matrix(predictions[name]["y_true"], predictions[name]["y_pred"])
        acc = metrics_by_model[name]["test_accuracy"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(f"{name} (acc={acc:.4f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_wordclouds(
    train_df: pd.DataFrame,
    class_names: list[str],
    cfg_eval: DictConfig,
    seed: int,
    out_path: Path,
) -> None:
    """Generate a 5-panel word cloud visualization for each BBC news topic."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    flat_axes = axes.flatten()

    for idx, cat in enumerate(class_names):
        corpus = " ".join(
            train_df.loc[train_df["category"] == cat, "cleaned_text"].astype(str).tolist()
        )
        wc = WordCloud(
            width=int(cfg_eval.wordcloud_width),
            height=int(cfg_eval.wordcloud_height),
            max_words=int(cfg_eval.wordcloud_max_words),
            background_color=str(cfg_eval.wordcloud_background_color),
            random_state=seed,
        ).generate(corpus if corpus.strip() else cat)
        flat_axes[idx].imshow(wc, interpolation="bilinear")
        flat_axes[idx].set_title(f"Category: {cat}", fontsize=13, fontweight="bold")
        flat_axes[idx].axis("off")

    for j in range(len(class_names), len(flat_axes)):
        flat_axes[j].axis("off")

    fig.suptitle("Top Terms per BBC News Category (Training Split)", fontsize=15)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_error_analysis(
    test_df: pd.DataFrame,
    predictions: dict[str, dict[str, np.ndarray]],
    class_names: list[str],
    out_csv: Path,
) -> int:
    """Save a CSV of test samples misclassified by at least one model."""
    records: list[dict[str, Any]] = []
    n_samples = len(test_df)

    for idx in range(n_samples):
        true_id = int(test_df.loc[idx, "label"])
        true_cat = class_names[true_id]
        row: dict[str, Any] = {
            "test_index": idx,
            "true_category": true_cat,
            "any_error": False,
        }
        any_err = False
        for name in MODEL_ORDER:
            if name not in predictions:
                continue
            pred_id = int(predictions[name]["y_pred"][idx])
            pred_prob = float(np.max(predictions[name]["y_prob"][idx]))
            row[f"{name}_pred"] = class_names[pred_id]
            row[f"{name}_conf"] = round(pred_prob, 4)
            if pred_id != true_id:
                any_err = True
        if any_err:
            row["any_error"] = True
            snippet = str(test_df.loc[idx, "text"]).replace("\n", " ")[:220]
            row["text_snippet"] = snippet
            records.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_csv, index=False, encoding="utf-8")
    return len(records)


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Evaluate all trained models, generate plots, enforce quality gate, and log to MLflow."""
    class_names = sorted(list(cfg.data.categories))
    prepared_dir = resolve_path(cfg.paths.prepared_dir)
    models_dir = resolve_path(cfg.paths.models_dir)
    metrics_dir = resolve_path(cfg.paths.metrics_dir)
    plots_dir = resolve_path(cfg.paths.plots_dir)
    reports_dir = resolve_path(cfg.paths.reports_dir)

    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(prepared_dir / "train.parquet")
    test_df = pd.read_parquet(prepared_dir / "test.parquet")

    metrics_by_model: dict[str, dict[str, float]] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    summary_rows: list[dict[str, Any]] = []

    for name in MODEL_ORDER:
        m_file = metrics_dir / f"{name}_metrics.json"
        p_file = models_dir / name / "predictions.npz"
        if not m_file.exists() or not p_file.exists():
            raise FileNotFoundError(f"Missing outputs for model '{name}': {m_file} / {p_file}")

        m_data = json.loads(m_file.read_text(encoding="utf-8"))
        p_data = np.load(p_file)
        metrics_by_model[name] = m_data
        predictions[name] = {"y_true": p_data["y_true"], "y_pred": p_data["y_pred"], "y_prob": p_data["y_prob"]}
        summary_rows.append(
            {
                "model": name,
                "test_accuracy": m_data["test_accuracy"],
                "test_macro_f1": m_data["test_macro_f1"],
                "test_weighted_f1": m_data["test_weighted_f1"],
            }
        )

    best_row = max(summary_rows, key=lambda r: r["test_accuracy"])
    min_acc = float(cfg.evaluate.quality_gate_min_accuracy)
    quality_gate_passed = bool(best_row["test_accuracy"] >= min_acc)

    comparison = {
        "best_model": best_row["model"],
        "best_accuracy": float(best_row["test_accuracy"]),
        "best_macro_f1": float(best_row["test_macro_f1"]),
        "quality_gate_min_accuracy": min_acc,
        "quality_gate_passed": quality_gate_passed,
        "models": metrics_by_model,
    }
    comparison_path = metrics_dir / "comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    comp_plot = plots_dir / "model_comparison.png"
    cm_plot = plots_dir / "confusion_matrices.png"
    wc_plot = plots_dir / "wordclouds.png"
    lstm_plot = plots_dir / "lstm_learning_curves.png"
    err_csv = reports_dir / "error_analysis.csv"

    generate_model_comparison_plot(summary_rows, comp_plot)
    generate_combined_confusion_matrices(predictions, metrics_by_model, class_names, cm_plot)
    generate_wordclouds(train_df, class_names, cfg.evaluate, int(cfg.seed), wc_plot)

    lstm_hist_path = models_dir / "lstm" / "history.json"
    if lstm_hist_path.exists():
        lstm_hist = json.loads(lstm_hist_path.read_text(encoding="utf-8"))
        plot_learning_curves(lstm_hist, lstm_plot)

    n_errors = build_error_analysis(test_df, predictions, class_names, err_csv)
    save_resolved_config(cfg, reports_dir / "evaluate_resolved_config.yaml")

    active_uri, used_fallback = configure_mlflow(cfg)
    git_meta = get_git_metadata()
    dvc_meta = get_dvc_data_metadata(cfg.data.raw_path)

    with mlflow.start_run(run_name="evaluate-summary"):
        mlflow.set_tags(
            {
                **git_meta,
                **dvc_meta,
                "stage": "evaluate",
                "best_model": best_row["model"],
                "quality_gate_passed": str(quality_gate_passed).lower(),
                "mlflow_fallback_used": str(used_fallback).lower(),
            }
        )
        mlflow.log_metrics(
            {
                "best_accuracy": float(best_row["test_accuracy"]),
                "best_macro_f1": float(best_row["test_macro_f1"]),
                "misclassified_any_model_count": float(n_errors),
            }
        )
        mlflow.log_artifact(str(comparison_path), artifact_path="metrics")
        mlflow.log_artifact(str(err_csv), artifact_path="error_analysis")
        for p in (comp_plot, cm_plot, wc_plot, lstm_plot):
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path="plots")

    print(
        f"[EVALUATE] best_model={best_row['model']} | best_acc={best_row['test_accuracy']:.4f} | "
        f"errors_any_model={n_errors} | quality_gate={quality_gate_passed}"
    )

    if not quality_gate_passed:
        print(
            f"[EVALUATE] QUALITY GATE FAILED: best_accuracy={best_row['test_accuracy']:.4f} "
            f"< threshold={min_acc:.4f}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
