import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline

def get_top_features_per_class(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame:
    """
    Extracts top N positively weighted feature terms per class from a fitted TF-IDF + Logistic Regression pipeline.

    Parameters:
        pipeline (Pipeline): Fitted pipeline containing 'tfidf' and 'clf'.
        top_n (int): Number of top terms to return per class.

    Returns:
        pd.DataFrame: Columns ['class', 'rank', 'feature', 'weight']
    """
    # 1. Extract vectorizer and classifier
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    feature_names = np.array(tfidf.get_feature_names_out())
    classes = clf.classes_
    coefs = clf.coef_  # Shape: (n_classes, n_features)

    records = []

    for class_idx, class_name in enumerate(classes):
        class_coefs = coefs[class_idx]
        # Get indices of top_n largest positive weights
        top_indices = np.argsort(class_coefs)[::-1][:top_n]

        for rank, idx in enumerate(top_indices, 1):
            records.append({
                "class": str(class_name),
                "rank": rank,
                "feature": feature_names[idx],
                "weight": float(class_coefs[idx])
            })

    return pd.DataFrame(records)

def plot_top_features_per_class(
    df_top_terms: pd.DataFrame, 
    title: str = "Top Weighted Features per Class (Logistic Regression)",
    save_path=None
):
    """
    Generates a multi-panel subplot grid of horizontal bar charts showing top terms per class.
    """
    classes = df_top_terms["class"].unique()
    n_classes = len(classes)

    # Calculate grid dimensions (e.g. 2x3 for 6 classes, 4x5 for 20 classes)
    if n_classes == 6:
        nrows, ncols = 2, 3
        fig_size = (16, 9)
    else:
        nrows, ncols = 5, 4
        fig_size = (20, 18)

    sns.set_theme(style="whitegrid", palette="colorblind")
    fig, axes = plt.subplots(nrows, ncols, figsize=fig_size, sharex=False)
    axes = np.array(axes).flatten()

    for idx, class_name in enumerate(classes):
        ax = axes[idx]
        sub_df = df_top_terms[df_top_terms["class"] == class_name].sort_values("weight", ascending=True)

        ax.barh(sub_df["feature"], sub_df["weight"], color="#0072b2", alpha=0.85)
        ax.set_title(f"Class: {class_name}", fontweight="bold", fontsize=11)
        ax.set_xlabel("Logistic Regression Weight", fontsize=9)
        ax.tick_params(axis="both", which="major", labelsize=9)

    # Hide extra unused subplots if any
    for i in range(n_classes, len(axes)):
        fig.delaxes(axes[i])

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"✅ Saved figure to: {save_path}")
    
    return fig, axes
