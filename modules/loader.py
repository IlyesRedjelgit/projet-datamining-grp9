"""Membre 1 : import de fichiers CSV, Excel (une feuille) et ARFF."""
import io
import numpy as np
import pandas as pd
from scipy.io import arff


def load_data(file):
    """Prend un fichier uploadé (Streamlit) et renvoie un DataFrame."""
    name = file.name.lower()
    raw = file.getvalue()

    if name.endswith(".csv"):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        # sep=None : détecte automatiquement , ; ou tabulation
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))  # première feuille

    if name.endswith(".arff"):
        text = raw.decode("utf-8", errors="ignore")
        data, _ = arff.loadarff(io.StringIO(text))
        df = pd.DataFrame(data)
        # ARFF renvoie les chaînes en bytes : on les décode
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
        return df.replace("?", np.nan)   # ? : valeur manquante en ARFF

    raise ValueError("Format non supporté (CSV, XLSX ou ARFF uniquement).")
