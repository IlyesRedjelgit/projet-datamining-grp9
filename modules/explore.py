"""Membre 1 : informations générales sur le dataset."""
import pandas as pd


def dataset_info(df):
    """Tableau : type, non-nuls, manquants et valeurs uniques par attribut."""
    return pd.DataFrame({
        "type": df.dtypes.astype(str),
        "non_nuls": df.notna().sum(),
        "manquants": df.isna().sum(),
        "uniques": df.nunique(),
    })


def split_columns(df):
    """Renvoie (colonnes numériques, colonnes catégorielles)."""
    num = df.select_dtypes(include="number").columns.tolist()
    cat = [c for c in df.columns if c not in num]
    return num, cat
