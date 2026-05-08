"""
visualize_outputs.py - Generate visualizations for the pipeline outputs.

Outputs plots to the `outputs/plots/` directory:
1. Feature Importances (Top 20 overall features)
2. Uncertainty Distribution (Density plot across all predictions)
3. Prediction Heatmap (Sample of predictions for top columns)
4. Regularized Regression Benchmark Comparison
5. Ridge Alpha Selection Distribution
6. Ridge Coefficient Importance Summary

Usage:
    python scripts/visualize_outputs.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
PLOT_DIR = OUT_DIR / "plots"
PLOT_DIR.mkdir(exist_ok=True, parents=True)

# Set visual style
plt.style.use('default')
sns.set_theme(style="whitegrid", palette="muted")


def plot_feature_importances(imp_df: pd.DataFrame):
    """Plot the top 20 most important features averaged across all target models."""
    print("Generating Feature Importances plot...")
    
    # Calculate mean importance for each feature across all target models
    mean_imp = imp_df.mean(axis=0).sort_values(ascending=False)
    top_features = mean_imp.head(20)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=top_features.values, y=top_features.index, palette="viridis")
    
    plt.title("Top 20 Features by Average Importance (Stage 1 ML)", fontsize=14, pad=15)
    plt.xlabel("Mean RF Feature Importance", fontsize=12)
    plt.ylabel("Feature Name", fontsize=12)
    plt.tight_layout()
    
    out_path = PLOT_DIR / "feature_importances_top20.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def plot_uncertainty_distribution(uncert_df: pd.DataFrame):
    """Plot the distribution of RF tree standard deviations (uncertainty)."""
    print("Generating Uncertainty Distribution plot...")
    
    # Flatten the matrix (ignoring person_id)
    uncert_mat = uncert_df.drop(columns=["person_id"]).values.flatten()
    uncert_mat = uncert_mat[~np.isnan(uncert_mat)]
    
    plt.figure(figsize=(10, 6))
    
    # Plot histogram with KDE
    sns.histplot(uncert_mat, bins=50, kde=True, color="coral", stat="density", alpha=0.6)
    
    # Mark the 70th percentile (default threshold for LLM fallback)
    p70 = np.percentile(uncert_mat, 70)
    plt.axvline(x=p70, color='red', linestyle='--', linewidth=2, 
                label=f'Top 30% Threshold (>{p70:.3f})')
    
    plt.title("Distribution of ML Prediction Uncertainty (RF Tree Std Dev)", fontsize=14, pad=15)
    plt.xlabel("Standard Deviation across RF Trees", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend()
    plt.tight_layout()
    
    out_path = PLOT_DIR / "uncertainty_distribution.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def plot_prediction_heatmap(preds_df: pd.DataFrame, title: str, out_name: str):
    """Plot a heatmap of the 30 target parameters with the highest variance."""
    print(f"Generating {title}...")
    
    p_df = preds_df.drop(columns=["person_id"])
    
    # Find columns with the highest variance in predictions (most distinguishing)
    col_vars = p_df.var().sort_values(ascending=False)
    top_cols = col_vars.head(30).index
    
    plot_data = p_df[top_cols]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(plot_data.T, cmap="coolwarm", center=plot_data.values.mean(), 
                xticklabels=False, yticklabels=True, cbar_kws={'label': 'Predicted Value'})
    
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("People (n=233)", fontsize=12)
    plt.ylabel("Target Question", fontsize=12)
    plt.tight_layout()
    
    out_path = PLOT_DIR / out_name
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path


def plot_regularized_benchmark(benchmark_df: pd.DataFrame):
    """Plot model comparison for the regularized regression benchmark."""
    print("Generating Regularized Regression Benchmark plot...")

    plot_df = benchmark_df.sort_values("final_score", ascending=False).copy()
    metric_cols = ["accuracy", "pearson_r", "final_score"]
    melted = plot_df.melt(id_vars=["model"], value_vars=metric_cols, var_name="metric", value_name="score")

    plt.figure(figsize=(10, 6))
    sns.barplot(data=melted, x="model", y="score", hue="metric", palette="Set2")
    plt.title("Regularized Regression Benchmark", fontsize=14, pad=15)
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.ylim(0, max(1.05, float(melted["score"].max()) * 1.1))
    plt.xticks(rotation=15)
    plt.tight_layout()

    out_path = PLOT_DIR / "regularized_regression_benchmark.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_ridge_alpha_distribution(alpha_df: pd.DataFrame):
    """Plot the distribution of selected Ridge alphas across targets."""
    print("Generating Ridge Alpha Distribution plot...")

    plot_df = alpha_df.dropna(subset=["alpha"]).copy()
    if plot_df.empty:
        return None

    alpha_counts = plot_df["alpha"].value_counts().sort_index()

    plt.figure(figsize=(10, 6))
    sns.barplot(x=alpha_counts.index.astype(str), y=alpha_counts.values, color="steelblue")
    plt.title("RidgeCV Selected Alpha by Target", fontsize=14, pad=15)
    plt.xlabel("Selected Alpha", fontsize=12)
    plt.ylabel("Number of Targets", fontsize=12)
    plt.xticks(rotation=30)
    plt.tight_layout()

    out_path = PLOT_DIR / "ridge_alpha_distribution.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_ridge_coefficient_importance(coef_df: pd.DataFrame):
    """Plot the strongest Ridge features by average absolute coefficient magnitude."""
    print("Generating Ridge Coefficient Importance plot...")

    mean_abs_coef = coef_df.abs().mean(axis=0).sort_values(ascending=False)
    top_features = mean_abs_coef.head(20)

    plt.figure(figsize=(10, 8))
    sns.barplot(x=top_features.values, y=top_features.index, palette="mako")
    plt.title("Top 20 Ridge Features by Mean Absolute Coefficient", fontsize=14, pad=15)
    plt.xlabel("Mean |Coefficient|", fontsize=12)
    plt.ylabel("Feature Name", fontsize=12)
    plt.tight_layout()

    out_path = PLOT_DIR / "ridge_coefficients_top20.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def main():
    print(f"Loading CSVs from {OUT_DIR}...")

    generated_paths = []

    stage1_pred_path = OUT_DIR / "stage1_predictions.csv"
    stage1_uncert_path = OUT_DIR / "stage1_uncertainty.csv"
    stage1_importance_path = OUT_DIR / "stage1_feature_importance.csv"
    ridge_pred_path = OUT_DIR / "ridge_predictions.csv"
    ridge_coef_path = OUT_DIR / "ridge_coefficients.csv"
    ridge_alpha_path = OUT_DIR / "ridge_alpha_by_target.csv"
    benchmark_path = OUT_DIR / "regularized_regression_benchmark.csv"

    if stage1_pred_path.exists() and stage1_uncert_path.exists() and stage1_importance_path.exists():
        preds = pd.read_csv(stage1_pred_path)
        uncert = pd.read_csv(stage1_uncert_path)
        importances = pd.read_csv(stage1_importance_path, index_col=0)

        print(f"Loaded Stage 1 outputs for {len(preds)} people and {len(preds.columns)-1} targets.")
        generated_paths.append(plot_feature_importances(importances))
        generated_paths.append(plot_uncertainty_distribution(uncert))
        generated_paths.append(
            plot_prediction_heatmap(
                preds,
                "Stage 1 Prediction Heatmap (Top 30 Targets by Variance)",
                "prediction_heatmap_top30.png",
            )
        )
    else:
        print("Stage 1 output files not found; skipping tree-model plots.")

    if ridge_pred_path.exists():
        ridge_preds = pd.read_csv(ridge_pred_path)
        print(f"Loaded Ridge predictions for {len(ridge_preds)} people and {len(ridge_preds.columns)-1} targets.")
        generated_paths.append(
            plot_prediction_heatmap(
                ridge_preds,
                "Ridge Prediction Heatmap (Top 30 Targets by Variance)",
                "ridge_prediction_heatmap_top30.png",
            )
        )
    else:
        print("Ridge prediction file not found; skipping Ridge heatmap.")

    if ridge_coef_path.exists():
        ridge_coef = pd.read_csv(ridge_coef_path, index_col=0)
        generated_paths.append(plot_ridge_coefficient_importance(ridge_coef))
    else:
        print("Ridge coefficient file not found; skipping Ridge coefficient plot.")

    if ridge_alpha_path.exists():
        ridge_alpha = pd.read_csv(ridge_alpha_path)
        alpha_plot = plot_ridge_alpha_distribution(ridge_alpha)
        if alpha_plot is not None:
            generated_paths.append(alpha_plot)
    else:
        print("Ridge alpha file not found; skipping Ridge alpha plot.")

    if benchmark_path.exists():
        benchmark_df = pd.read_csv(benchmark_path)
        generated_paths.append(plot_regularized_benchmark(benchmark_df))
    else:
        print("Regularized benchmark file not found; skipping benchmark comparison plot.")

    print("\n✅ Visualizations complete! Saved to:")
    for path in generated_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
