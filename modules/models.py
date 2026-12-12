"""Membre 4 : KNN (courbe des k), Naïve Bayes (choix de la bibliothèque), C4.5 et CART (profondeur)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from modules.evaluation import compute_metrics

MODEL_NAMES = ["KNN", "Naïve Bayes", "C4.5", "CART"]
NB_LIBS = {"GaussianNB": "attributs numériques", "CategoricalNB": "attributs catégoriels",
           "BernoulliNB": "attributs binaires 0/1", "MultinomialNB": "valeurs positives (comptages)"}


def get_model(name, **p):
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=p.get("k", 5))
    if name == "C4.5":   # approximation de C4.5 : gain d'information (entropie)
        return DecisionTreeClassifier(criterion="entropy", max_depth=p.get("max_depth"), random_state=42)
    if name == "CART":
        return DecisionTreeClassifier(criterion="gini", max_depth=p.get("max_depth"), random_state=42)
    raise ValueError(f"Modèle inconnu : {name}")


def knn_curve(X, y, kmax=20):
    """Accuracy (validation croisée sur le train) pour k = 1..kmax. Renvoie (ks, scores, meilleur k)."""
    counts = np.bincount(y)
    cv = max(2, min(5, int(counts[counts > 0].min())))
    kmax = max(1, min(kmax, int(len(X) * (1 - 1 / cv)) - 1))
    ks = list(range(1, kmax + 1))
    scores = [cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=cv, scoring="accuracy").mean() for k in ks]
    return ks, scores, ks[int(np.argmax(scores))]


def depth_curve(name, A, ytr, B, yte, cap=30):
    """Métriques sur le test pour chaque profondeur (comme le TP3). Renvoie (DataFrame, profondeur max)."""
    full = get_model(name).fit(A, ytr).get_depth()
    rows = []
    for d in range(1, min(full, cap) + 1):
        pred = get_model(name, max_depth=d).fit(A, ytr).predict(B)
        rows.append({"Profondeur": d, **compute_metrics(yte, pred)})
    return pd.DataFrame(rows), full


def train_bundle(name, pre, Xtr, ytr, Xte, **p):
    """Entraîne un modèle et renvoie un dict : model, label, Xte (entrée du modèle sur le test),
    features, transform (prétraitement, réutilisé pour la prédiction)."""
    label = name
    if name == "Naïve Bayes":
        lib = p.get("lib", "GaussianNB")
        label = f"Naïve Bayes ({lib})"
        if lib == "GaussianNB":
            cols = pre.num_cols
            if not cols:
                raise ValueError("Aucun attribut numérique : choisis CategoricalNB.")
            tf, model = (lambda X: pre.transform(X)[cols]), GaussianNB()
        elif lib == "CategoricalNB":
            cols = pre.cat_cols
            if not cols:
                raise ValueError("Aucun attribut catégoriel : choisis GaussianNB.")
            cats = {c: {v: i for i, v in enumerate(sorted(pre.cleaned(Xtr)[c].unique()))} for c in cols}

            def tf(X):
                Z = pre.cleaned(X)[cols]
                return pd.DataFrame({c: Z[c].map(cats[c]).fillna(len(cats[c])).astype(int) for c in cols})
            model = CategoricalNB(min_categories=[len(cats[c]) + 1 for c in cols])
        elif lib == "BernoulliNB":
            tf, model = pre.transform, BernoulliNB()
        else:
            tf, model = (lambda X: pre.transform(X).clip(lower=0)), MultinomialNB()
    else:
        tf, model = pre.transform, get_model(name, **p)
        if name == "KNN":
            label = f"KNN (k={p.get('k', 5)})"
        elif name in ("C4.5", "CART"):
            label = f"{name} (profondeur {p.get('max_depth')})"
    A, B = tf(Xtr), tf(Xte)
    model.fit(A, ytr)
    return {"model": model, "label": label, "Xte": B, "features": list(A.columns), "transform": tf}
