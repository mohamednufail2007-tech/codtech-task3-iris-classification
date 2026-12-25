"""
CODTECH IT SOLUTIONS - Data Science Internship
Task 3: Iris Species Classification

Classifies Iris flowers (Setosa, Versicolor, Virginica) using 4 ML models implemented cleanly in NumPy:
- Loads real Iris dataset (via seaborn) with local CSV export
- Generates EDA visualizations (pairplot, correlation heatmap)
- Compares Softmax Logistic Regression, K-Nearest Neighbors (k=5),
  Gaussian Naive Bayes, and Nearest Centroid with 5-fold cross-validation
- Reports test accuracy, confusion matrix, and feature discriminability scores
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


def load_iris_df(csv_path: str) -> pd.DataFrame:
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    df = sns.load_dataset("iris")
    df.to_csv(csv_path, index=False)
    return df


def standardize(X_train: np.ndarray, X_test: np.ndarray):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


def stratified_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.25, seed: int = 42):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = int(round(len(idx) * test_size))
        te.extend(idx[:n_te])
        tr.extend(idx[n_te:])
    return X[tr], X[te], y[tr], y[te]


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_predict_softmax(X_tr, y_tr, X_te, lr=0.2, epochs=1000, l2=0.01):
    n_cls = len(np.unique(y_tr))
    W = np.zeros((X_tr.shape[1], n_cls))
    b = np.zeros(n_cls)
    Y = np.eye(n_cls)[y_tr]
    n = len(y_tr)
    for _ in range(epochs):
        P = softmax(X_tr @ W + b)
        W -= lr * ((X_tr.T @ (P - Y)) / n + l2 * W)
        b -= lr * np.mean(P - Y, axis=0)
    return np.argmax(softmax(X_te @ W + b), axis=1)


def fit_predict_knn(X_tr, y_tr, X_te, k=5):
    preds = []
    for x in X_te:
        dists = np.linalg.norm(X_tr - x, axis=1)
        nn = y_tr[np.argsort(dists)[:k]]
        vals, cnts = np.unique(nn, return_counts=True)
        preds.append(vals[np.argmax(cnts)])
    return np.array(preds)


def fit_predict_gnb(X_tr, y_tr, X_te):
    classes = np.unique(y_tr)
    scores = []
    for c in classes:
        Xc = X_tr[y_tr == c]
        prior = np.log(len(Xc) / len(X_tr))
        mu = Xc.mean(axis=0)
        var = Xc.var(axis=0) + 1e-6
        ll = -0.5 * np.sum(np.log(2 * np.pi * var) + ((X_te - mu) ** 2) / var, axis=1)
        scores.append(prior + ll)
    return classes[np.argmax(np.vstack(scores), axis=0)]


def fit_predict_centroid(X_tr, y_tr, X_te):
    classes = np.unique(y_tr)
    centroids = np.vstack([X_tr[y_tr == c].mean(axis=0) for c in classes])
    preds = [classes[np.argmin(np.linalg.norm(centroids - x, axis=1))] for x in X_te]
    return np.array(preds)


def cross_val_accuracy(fn, X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    parts = np.array_split(idx, folds)
    scores = []
    for i in range(folds):
        val_idx = parts[i]
        tr_idx = np.concatenate([parts[j] for j in range(folds) if j != i])
        X_tr_s, X_va_s = standardize(X[tr_idx], X[val_idx])
        pred = fn(X_tr_s, y[tr_idx], X_va_s)
        scores.append((pred == y[val_idx]).mean())
    return float(np.mean(scores)), float(np.std(scores))


def main() -> None:
    df = load_iris_df(os.path.join(DATA_DIR, "iris.csv"))
    feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    species_names = sorted(df["species"].unique())
    species_to_idx = {s: i for i, s in enumerate(species_names)}

    X = df[feature_cols].to_numpy(dtype=float)
    y = df["species"].map(species_to_idx).to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.25, seed=42)
    X_train_s, X_test_s = standardize(X_train, X_test)

    models = {
        "Logistic Regression": fit_predict_softmax,
        "K-Nearest Neighbors (k=5)": fit_predict_knn,
        "Gaussian Naive Bayes": fit_predict_gnb,
        "Nearest Centroid": fit_predict_centroid,
    }

    rows = []
    best_name, best_acc, best_pred = "", -1.0, None
    for name, fn in models.items():
        cv_mean, cv_std = cross_val_accuracy(fn, X_train, y_train, folds=5)
        pred = fn(X_train_s, y_train, X_test_s)
        acc = float((pred == y_test).mean())
        rows.append({
            "Model": name,
            "CV Mean Accuracy (%)": round(cv_mean * 100, 2),
            "CV Std (%)": round(cv_std * 100, 2),
            "Test Accuracy (%)": round(acc * 100, 2),
        })
        if acc > best_acc:
            best_name, best_acc, best_pred = name, acc, pred

    comp_df = pd.DataFrame(rows).sort_values("Test Accuracy (%)", ascending=False)
    comp_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_test, best_pred):
        cm[t, p] += 1

    # ANOVA F-score style feature discriminability
    overall_mean = X.mean(axis=0)
    between_var = sum(len(X[y == c]) * ((X[y == c].mean(axis=0) - overall_mean) ** 2) for c in range(3)) / 2
    within_var = sum(((X[y == c] - X[y == c].mean(axis=0)) ** 2).sum(axis=0) for c in range(3)) / (len(X) - 3)
    f_scores = pd.Series(between_var / within_var, index=feature_cols).sort_values()

    summary_lines = [
        "=== IRIS SPECIES CLASSIFICATION SUMMARY ===",
        f"Dataset Shape: {df.shape}",
        f"Class Distribution:\n{df['species'].value_counts().to_string()}",
        "",
        "--- Model Comparison ---",
        comp_df.to_string(index=False),
        "",
        f"Best Model: {best_name} ({best_acc * 100:.2f}% Test Accuracy)",
        f"Confusion Matrix:\n{cm}",
    ]
    with open(os.path.join(OUT_DIR, "classification_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    # Plot 1: Pairplot
    pair = sns.pairplot(df[feature_cols + ["species"]], hue="species", height=2.2)
    pair.fig.suptitle("Iris Feature Pairplot by Species", y=1.02, fontsize=13, fontweight="bold")
    pair.savefig(os.path.join(OUT_DIR, "01_iris_pairplot.png"), dpi=140)
    plt.close("all")

    # Plot 2: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(df[feature_cols].corr(), annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("Iris Feature Correlation Heatmap", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    # Plot 3: Model Accuracy Comparison
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=comp_df, x="Model", y="Test Accuracy (%)", hue="Model", legend=False, ax=ax)
    ax.set_ylim(80, 104)
    ax.set_title("Classifier Test Accuracy Comparison", fontsize=13, fontweight="bold")
    plt.xticks(rotation=15)
    for patch, val in zip(ax.patches, comp_df["Test Accuracy (%)"]):
        ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height() + 0.5, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "03_model_comparison.png"), dpi=150)
    plt.close(fig)

    # Plot 4: Confusion Matrix & Feature Discriminability
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=species_names, yticklabels=species_names, ax=axes[0])
    axes[0].set_title(f"Confusion Matrix — {best_name}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    f_scores.plot(kind="barh", ax=axes[1], color="#2a9d8f")
    axes[1].set_title("Feature Discriminability (ANOVA F-Score)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("F-Score")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_confusion_and_importance.png"), dpi=150)
    plt.close(fig)

    print("Iris classification complete! Best model:", best_name, f"{best_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
