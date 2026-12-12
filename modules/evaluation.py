"""Membre 5 : métriques, matrice de confusion, ROC/AUC, courbes (k, profondeur), arbre."""
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, f1_score,
                             precision_score, recall_score, roc_curve)
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier, plot_tree


def compute_metrics(y_true, y_pred):
    kw = dict(average="weighted", zero_division=0)
    return {"Accuracy": accuracy_score(y_true, y_pred), "Precision": precision_score(y_true, y_pred, **kw),
            "Recall": recall_score(y_true, y_pred, **kw), "F1-score": f1_score(y_true, y_pred, **kw)}


def plot_confusion(y_true, y_pred, class_names, normalize=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=list(range(len(class_names))),
                                            display_labels=class_names, normalize=normalize, cmap="Blues", ax=ax)
    ax.set_title("Matrice de confusion")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def plot_roc(model, X_test, y_test, class_names):
    """ROC binaire (proba de la classe 1) ou multi-classes (One-vs-Rest)."""
    if not hasattr(model, "predict_proba"):
        return None
    proba = model.predict_proba(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    if len(class_names) == 2:
        fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
        ax.plot(fpr, tpr, label=f"ROC (AUC = {auc(fpr, tpr):.2f})")
    else:
        y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
        for i, name in enumerate(class_names):
            if y_bin[:, i].sum() == 0 or i >= proba.shape[1]:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
            ax.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="Taux de faux positifs (FPR)", ylabel="Taux de vrais positifs (TPR)", title="Courbe ROC")
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(True)
    return fig


def plot_k_curve(ks, scores, best):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ks, scores, marker="o")
    ax.axvline(best, color="red", linestyle="--", label=f"meilleur k = {best}")
    ax.set(xlabel="Nombre de voisins (k)", ylabel="Accuracy (validation croisée)", title="Précision en fonction de k")
    ax.set_xticks(ks)
    ax.legend()
    ax.grid(True)
    return fig


def plot_depth_curve(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, mk in zip(["Precision", "Accuracy", "Recall", "F1-score"], ["o", "v", "<", ">"]):
        ax.plot(df["Profondeur"], df[col], marker=mk, label=col)
    ax.set(xlabel="Profondeur de l'arbre", ylabel="Score", title="Métriques en fonction de la profondeur")
    ax.legend()
    ax.grid(True)
    return fig


def plot_decision_tree(model, feature_names, class_names):
    if not isinstance(model, DecisionTreeClassifier):
        return None
    d = model.get_depth()
    fig, ax = plt.subplots(figsize=(min(60, max(12, 4 * 2 ** d)), 3 + 2.5 * d))
    plot_tree(model, feature_names=list(feature_names), class_names=class_names,
              filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title(f"Arbre de décision - profondeur {d}")
    return fig
