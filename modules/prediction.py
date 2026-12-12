"""Membre 6 : formulaire de saisie dynamique + prédiction."""
import pandas as pd


def input_form(X_ref):
    """Crée un champ par attribut (nombre ou liste déroulante) selon X_ref (train brut)."""
    import streamlit as st
    values, cols = {}, st.columns(3)
    for i, c in enumerate(X_ref.columns):
        with cols[i % 3]:
            if pd.api.types.is_numeric_dtype(X_ref[c]):
                s = X_ref[c].dropna()
                values[c] = st.number_input(str(c), value=float(s.median()) if len(s) else 0.0, key=f"in_{c}")
            else:
                opts = sorted(X_ref[c].dropna().astype(str).unique().tolist())
                values[c] = st.selectbox(str(c), opts, key=f"in_{c}")
    return pd.DataFrame([values])


def predict_one(bundle, row, class_names):
    """Prétraite la saisie comme le train, puis prédit."""
    model = bundle["model"]
    Xp = bundle["transform"](row)
    pred = class_names[int(model.predict(Xp)[0])]
    probas = None
    if hasattr(model, "predict_proba"):
        probas = {class_names[int(c)]: float(p) for c, p in zip(model.classes_, model.predict_proba(Xp)[0])}
    return pred, probas
