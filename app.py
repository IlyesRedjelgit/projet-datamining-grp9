"""Projet final Data Mining : IHM de prétraitement et classification (Streamlit).
Lancer avec :  streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split

from modules.evaluation import (compute_metrics, plot_confusion, plot_decision_tree, plot_depth_curve,
                                plot_k_curve, plot_roc)
from modules.explore import dataset_info, split_columns
from modules.loader import load_data
from modules.models import NB_LIBS, depth_curve, knn_curve, train_bundle
from modules.prediction import input_form, predict_one
from modules.preprocessing import Preprocessor, count_outliers, prepare_target

st.set_page_config(page_title="Data Mining IHM", layout="wide")
S = st.session_state
S.setdefault("models", {})
S.setdefault("curves", {})
PAGES = ["1. Import", "2. Visualisation", "3. Prétraitement", "4. Classification", "5. Évaluation", "6. Prédiction"]
page = st.sidebar.radio("Étapes", PAGES)
DOWNSTREAM = ["pre", "Xtr", "Xte", "ytr", "yte", "Xtr_p", "Xte_p", "classes", "target"]


def reset_downstream():
    for k in DOWNSTREAM:
        S.pop(k, None)
    S["models"], S["curves"] = {}, {}


def commit(d, msg):
    S["df"], S["msg"] = d.reset_index(drop=True), msg
    reset_downstream()
    st.rerun()


def to_num(s):
    """Convertit du texte en nombre (guillemets, espaces, virgule décimale)."""
    return pd.to_numeric(s.astype(str).str.replace(r"[\"'\s]", "", regex=True).str.replace(",", ".", regex=False), errors="coerce")


def box(ax, s, title=None):
    """Box plot, même si la colonne est vide."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        ax.text(0.5, 0.5, "aucune valeur", ha="center")
        ax.set_axis_off()
    else:
        sns.boxplot(y=s, ax=ax)
    if title:
        ax.set_title(title, fontsize=8)


def need(*keys):
    if any(k not in S for k in keys):
        st.warning("Termine d'abord les étapes précédentes.")
        st.stop()


def need_models():
    need("Xtr_p")
    if not S["models"]:
        st.warning("Entraîne d'abord au moins un modèle (étape 4).")
        st.stop()


# 1. Import
if page == PAGES[0]:
    st.title("Import des données")
    f = st.file_uploader("Fichier CSV, Excel (une feuille) ou ARFF", type=["csv", "xlsx", "xls", "arff"])
    if f is not None and S.get("fname") != (f.name, f.size):
        try:
            S["df"] = load_data(f)
            S["df_raw"], S["fname"] = S["df"].copy(), (f.name, f.size)
            S.pop("target_sel", None)
            reset_downstream()
        except Exception as e:
            st.error(f"Erreur de lecture : {e}")
    if "df" in S:
        st.success(f"{S['df'].shape[0]} lignes, {S['df'].shape[1]} colonnes")
        st.dataframe(S["df"].head(20))

# 2. Visualisation
elif page == PAGES[1]:
    need("df")
    df = S["df"]
    st.title("Visualisation des données")
    st.subheader(f"{df.shape[0]} lignes × {df.shape[1]} colonnes")
    st.dataframe(df.head(50))
    st.write("**Informations par attribut**")
    st.dataframe(dataset_info(df))
    st.write(f"**Lignes dupliquées :** {int(df.duplicated().sum())}")
    num, cat = split_columns(df)
    if num:
        st.write("**Statistiques (describe)**")
        st.dataframe(df[num].describe().T)
        col = st.selectbox("Attribut numérique", num)
        a, b = st.columns(2)
        fig, ax = plt.subplots()
        if df[col].notna().any():
            sns.histplot(df[col].dropna(), kde=True, ax=ax)
        a.pyplot(fig)
        fig, ax = plt.subplots()
        box(ax, df[col])
        b.pyplot(fig)
        if len(num) > 1:
            st.write("**Matrice de corrélation**")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(df[num].corr(), annot=len(num) <= 12, cmap="coolwarm", ax=ax)
            st.pyplot(fig)
    if cat:
        c = st.selectbox("Attribut catégoriel", cat)
        st.dataframe(df[c].value_counts(dropna=False))

# 3. Prétraitement
elif page == PAGES[2]:
    need("df")
    df = S["df"]
    st.title("Prétraitement des données")
    if "msg" in S:
        st.success(S.pop("msg"))
    c1, c2 = st.columns([4, 1])
    target = c1.selectbox("Colonne cible (classe à prédire)", df.columns.tolist(), index=len(df.columns) - 1, key="target_sel")
    if c2.button("↺ Réinitialiser le dataset"):
        S["df"] = S["df_raw"].copy()
        S.pop("target_sel", None)
        reset_downstream()
        st.rerun()
    others = [c for c in df.columns if c != target]
    cat_cols = [c for c in others if not pd.api.types.is_numeric_dtype(df[c])]

    # 1. Types
    st.subheader("1. Traitement des types de données")
    st.dataframe(dataset_info(df)[["type", "uniques", "manquants"]])
    cols1 = st.multiselect("Colonnes à convertir", others)
    kind = st.radio("Convertir en", ["Numérique", "Catégoriel (texte)"], horizontal=True)
    st.caption("En numérique : guillemets et espaces retirés, virgule décimale acceptée ; les valeurs non convertibles deviennent manquantes.")
    if st.button("Appliquer la conversion") and cols1:
        d = df.copy()
        for c in cols1:
            d[c] = to_num(d[c]) if kind == "Numérique" else d[c].map(lambda v: v if pd.isna(v) else str(v))
        commit(d, "Types convertis.")

    # 2. Attributs non significatifs
    st.subheader("2. Suppression des attributs non significatifs")
    cands = [c for c in others if c.lower().startswith("unnamed") or c.lower() in ("id", "index")
             or (df[c].nunique() == len(df) and not pd.api.types.is_float_dtype(df[c]))]
    st.caption(f"Suggestions (index, identifiants) : {cands or 'aucune'}")
    drop = st.multiselect("Attributs à supprimer", others)
    if st.button("Supprimer ces attributs") and drop:
        commit(df.drop(columns=drop), f"Supprimés : {drop}")

    # 3. Doublons
    st.subheader("3. Suppression des lignes dupliquées")
    st.write(f"Lignes dupliquées : **{int(df.duplicated().sum())}**")
    if st.button("Supprimer les doublons"):
        commit(df.drop_duplicates(), f"{int(df.duplicated().sum())} doublon(s) supprimé(s).")

    # 4. Standardisation des catégorielles
    st.subheader("4. Standardisation des valeurs catégorielles")
    if cat_cols:
        sel = st.multiselect("Attributs à standardiser", cat_cols, default=cat_cols)
        ops = st.multiselect("Opérations", ["Supprimer les espaces en trop", "Mettre en minuscules"],
                             default=["Supprimer les espaces en trop", "Mettre en minuscules"])
        if st.button("Standardiser") and sel:
            d = df.copy()
            for c in sel:
                if "Supprimer les espaces en trop" in ops:
                    d[c] = d[c].map(lambda v: " ".join(v.split()) if isinstance(v, str) else v)
                if "Mettre en minuscules" in ops:
                    d[c] = d[c].map(lambda v: v.lower() if isinstance(v, str) else v)
            commit(d, "Valeurs catégorielles standardisées.")
        col = st.selectbox("Corriger / fusionner des valeurs dans l'attribut", cat_cols)
        st.dataframe(df[col].value_counts(dropna=False).rename("effectif"))
        vals = st.multiselect("Valeurs à remplacer", df[col].dropna().unique().tolist())
        new = st.text_input("Par la valeur")
        if st.button("Remplacer") and vals and new:
            d = df.copy()
            d[col] = d[col].replace(vals, new)
            commit(d, f"{vals} remplacé(es) par « {new} ».")
    else:
        st.info("Aucun attribut catégoriel.")

    # 5. Valeurs manquantes
    st.subheader("5. Traitement des valeurs manquantes")
    miss = df.isna().sum()
    st.dataframe(miss[miss > 0].rename("manquants").to_frame().T if (miss > 0).any() else pd.DataFrame({"info": ["aucune valeur manquante"]}))
    num_impute = st.selectbox("Attributs numériques", ["median", "mean", "mode"],
                              format_func={"median": "Médiane", "mean": "Moyenne", "mode": "Mode"}.get)
    st.caption("Attributs catégoriels : remplacés par le mode.")

    # 6. Outliers
    st.subheader("6. Traitement des outliers (box plots + règle IQR)")
    numo = [c for c in split_columns(df)[0] if c != target]
    outliers = st.selectbox("Traitement", ["clip", "median", "none"],
                            format_func={"clip": "Plafonnement aux bornes IQR", "median": "Remplacement par la médiane", "none": "Aucun"}.get)
    if numo:
        st.dataframe(count_outliers(df[numo]).rename("outliers").to_frame().T)
        shown = numo[:10]
        fig, axes = plt.subplots(1, len(shown), figsize=(2.6 * len(shown), 3.5))
        for ax, c in zip(np.atleast_1d(axes), shown):
            box(ax, df[c], c)
        fig.tight_layout()
        st.pyplot(fig)

    # 7. Séparation
    st.subheader("7. Séparation en jeu d'entraînement et jeu de test")
    test_size = st.slider("Taille du jeu de test", 0.1, 0.5, 0.2, 0.05)
    bins = None
    if pd.api.types.is_numeric_dtype(df[target]) and df[target].nunique() > 15:
        st.info("La cible est continue : elle est discrétisée en classes (quantiles).")
        bins = st.slider("Nombre de classes", 2, 10, 3)
    st.subheader("8. Suppression des attributs constants")
    st.caption("Détectés sur le train, après imputation, puis supprimés du train et du test.")
    st.subheader("9. Encodage des valeurs catégorielles")
    encoding = st.selectbox("Méthode", ["onehot", "label"], format_func={"onehot": "One-Hot (attributs nominaux)", "label": "Label / ordinal"}.get)
    st.subheader("10. Mise à l'échelle et normalisation")
    scaling = st.selectbox("Méthode", ["standard", "minmax", "none"],
                           format_func={"standard": "StandardScaler (Z-score)", "minmax": "Min-Max", "none": "Aucune"}.get)
    big = [c for c in cat_cols if df[c].nunique() > 30]
    if big:
        st.warning(f"Attributs catégoriels avec beaucoup de valeurs (identifiants ?) : {big}")

    st.caption("Les choix 5 à 10 sont appliqués après la séparation : paramètres appris sur le train, réutilisés sur le test (pas de data leakage).")
    if st.button("Appliquer les étapes 5 à 10", type="primary"):
        data = df.dropna(subset=[target]).reset_index(drop=True)
        X = data.drop(columns=[target])
        y, classes = prepare_target(data[target], bins)
        if X.shape[1] == 0 or len(classes) < 2:
            st.error("Il faut au moins un attribut et deux classes.")
            st.stop()
        try:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
        except ValueError:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42)
        pre = Preprocessor(num_impute, outliers, encoding, scaling).fit(Xtr)
        Xtr_p, Xte_p = pre.transform(Xtr), pre.transform(Xte)
        if Xtr_p.shape[1] == 0:
            st.error("Plus aucun attribut après la suppression des constants.")
            st.stop()
        reset_downstream()
        S.update(pre=pre, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, classes=classes, target=target, Xtr_p=Xtr_p, Xte_p=Xte_p)

    if "Xtr_p" in S:
        pre, Xtr, Xp = S["pre"], S["Xtr"], S["Xtr_p"]
        st.success(f"Prétraitement appliqué. Train : {Xtr.shape} → {Xp.shape} | Test : {S['Xte'].shape} → {S['Xte_p'].shape} | Classes : {S['classes']}")
        a, b = st.columns(2)
        a.write(f"Manquants (train) : {int(Xtr.isna().sum().sum())} → {int(Xp.isna().sum().sum())}")
        b.write("Attributs constants supprimés : " + (", ".join(pre.const) or "aucun"))
        if pre.num_cols:
            col = st.selectbox("Box plot avant / après traitement des outliers", pre.num_cols)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3))
            box(a1, Xtr[col], "Avant")
            box(a2, pre.cleaned(Xtr)[col], "Après")
            st.pyplot(fig)
            x1, x2 = st.columns(2)
            x1.write("Échelles AVANT normalisation")
            x1.dataframe(pre.cleaned(Xtr)[pre.num_cols].describe().T[["mean", "std", "min", "max"]])
            x2.write("Échelles APRÈS normalisation")
            x2.dataframe(Xp[pre.num_cols].describe().T[["mean", "std", "min", "max"]])
        st.dataframe(Xp.head())

# 4. Classification
elif page == PAGES[3]:
    need("Xtr_p")
    st.title("Classification")
    pre, Xtr, Xte, ytr, yte = S["pre"], S["Xtr"], S["Xte"], S["ytr"], S["yte"]
    name = st.selectbox("Algorithme", ["KNN", "Naïve Bayes", "C4.5", "CART"])
    try:
        if name == "KNN":
            if st.button("Courbe des k + entraînement avec le meilleur k", type="primary"):
                ks, sc, best = knn_curve(S["Xtr_p"], ytr)
                S["curves"]["KNN"] = (ks, sc, best)
                S["models"]["KNN"] = train_bundle("KNN", pre, Xtr, ytr, Xte, k=best)
            if "KNN" in S["curves"]:
                ks, sc, best = S["curves"]["KNN"]
                st.pyplot(plot_k_curve(ks, sc, best))
                st.success(f"Meilleur k = {best} (accuracy CV = {max(sc):.4f}). Les métriques sont calculées avec ce k.")
        elif name == "Naïve Bayes":
            lib = st.radio("Bibliothèque (selon le type des attributs)", list(NB_LIBS),
                           format_func=lambda l: f"{l} : {NB_LIBS[l]}", horizontal=True)
            if st.button("Entraîner Naïve Bayes", type="primary"):
                S["models"]["Naïve Bayes"] = train_bundle("Naïve Bayes", pre, Xtr, ytr, Xte, lib=lib)
            if "Naïve Bayes" in S["models"]:
                st.success(f"Modèle entraîné : {S['models']['Naïve Bayes']['label']}")
        else:
            if st.button("Courbe des métriques selon la profondeur"):
                S["curves"][name] = depth_curve(name, S["Xtr_p"], ytr, S["Xte_p"], yte)
            if name in S["curves"]:
                dfc, full = S["curves"][name]
                st.pyplot(plot_depth_curve(dfc))
                st.caption(f"Profondeur maximale possible : {full}")
            depth = st.number_input("Profondeur de l'arbre", min_value=1, max_value=50, value=3, step=1)
            if st.button("Construire l'arbre", type="primary"):
                S["models"][name] = train_bundle(name, pre, Xtr, ytr, Xte, max_depth=int(depth))
            if name in S["models"]:
                bd = S["models"][name]
                st.success(f"Modèle entraîné : {bd['label']}")
                st.pyplot(plot_decision_tree(bd["model"], bd["features"], S["classes"]))
    except Exception as e:
        st.error(f"Erreur : {e}")
    st.write("Modèles entraînés :", [b["label"] for b in S["models"].values()] or "aucun")

# 5. Évaluation
elif page == PAGES[4]:
    need_models()
    st.title("Évaluation sur le jeu de test")
    yte = S["yte"]
    st.dataframe(pd.DataFrame({b["label"]: compute_metrics(yte, b["model"].predict(b["Xte"])) for b in S["models"].values()}).T.style.format("{:.4f}"))
    labels = {b["label"]: k for k, b in S["models"].items()}
    key = labels[st.selectbox("Détails du modèle", list(labels))]
    bd = S["models"][key]
    y_pred = bd["model"].predict(bd["Xte"])
    norm = st.radio("Matrice de confusion", [None, "true"], format_func=lambda x: "Nombres bruts" if x is None else "Normalisée par ligne", horizontal=True)
    a, b = st.columns(2)
    a.pyplot(plot_confusion(yte, y_pred, S["classes"], norm))
    fig = plot_roc(bd["model"], bd["Xte"], yte, S["classes"])
    if fig is not None:
        b.pyplot(fig)
    if key == "KNN" and "KNN" in S["curves"]:
        st.pyplot(plot_k_curve(*S["curves"]["KNN"]))
    tree = plot_decision_tree(bd["model"], bd["features"], S["classes"])
    if tree is not None:
        st.pyplot(tree)

# 6. Prédiction
elif page == PAGES[5]:
    need_models()
    st.title("Prédiction sur de nouvelles données")
    labels = {b["label"]: k for k, b in S["models"].items()}
    key = labels[st.selectbox("Modèle", list(labels))]
    row = input_form(S["Xtr"])
    if st.button("Prédire", type="primary"):
        try:
            pred, probas = predict_one(S["models"][key], row, S["classes"])
            st.success(f"Classe prédite pour « {S['target']} » : **{pred}**")
            if probas:
                st.bar_chart(pd.Series(probas))
        except Exception as e:
            st.error(f"Erreur de prédiction : {e}")
