"""Membres 2 et 3 : prétraitement.

Les étapes 5 à 10 sont apprises sur le train (fit), puis appliquées au test
et aux saisies (transform).
"""
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def prepare_target(y, bins=None):
    """Encode la cible en entiers (discrétisation en `bins` classes si cible continue)."""
    y = pd.Series(y)
    if bins and pd.api.types.is_numeric_dtype(y):
        y = pd.qcut(y, q=bins, duplicates="drop").astype(str)
    le = LabelEncoder()
    return le.fit_transform(y.astype(str)), [str(c) for c in le.classes_]


def count_outliers(df):
    """Nombre d'outliers (règle IQR 1.5) par attribut numérique."""
    q1, q3 = df.quantile(0.25), df.quantile(0.75)
    iqr = q3 - q1
    return ((df < q1 - 1.5 * iqr) | (df > q3 + 1.5 * iqr)).sum()


class Preprocessor:
    def __init__(self, num_impute="median", outliers="clip", encoding="onehot", scaling="standard"):
        self.num_impute = num_impute   # "mean" | "median" | "mode"  (catégoriels : toujours le mode)
        self.outliers = outliers       # "clip" | "median" | "none"
        self.encoding = encoding       # "onehot" | "label"
        self.scaling = scaling         # "standard" | "minmax" | "none"
        self.scaler, self.const = None, []

    def cleaned(self, X):
        """Étapes 5, 6 et 8 : manquants, outliers (IQR), attributs constants."""
        X = X[self.cols].copy()
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(self.fill[c])
            lo, hi = self.bounds[c]
            if self.outliers == "clip":
                X[c] = X[c].clip(lo, hi)
            elif self.outliers == "median":
                X[c] = X[c].where((X[c] >= lo) & (X[c] <= hi), self.med[c])
        for c in self.cat_cols:
            X[c] = X[c].fillna(self.fill[c]).astype(str)
        return X.drop(columns=self.const)

    def fit(self, X):
        self.cols, self.const = list(X.columns), []
        self.num_cols = X.select_dtypes(include="number").columns.tolist()
        self.cat_cols = [c for c in self.cols if c not in self.num_cols]
        self.fill, self.bounds, self.med = {}, {}, {}
        for c in self.num_cols:
            s = X[c]
            m = s.mode()
            v = {"mean": s.mean(), "median": s.median(), "mode": m.iloc[0] if len(m) else 0.0}[self.num_impute]
            self.fill[c] = 0.0 if pd.isna(v) else float(v)
            self.med[c] = 0.0 if pd.isna(s.median()) else float(s.median())
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            self.bounds[c] = (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
        for c in self.cat_cols:
            m = X[c].mode()
            self.fill[c] = str(m.iloc[0]) if len(m) else "inconnu"

        Xb = self.cleaned(X)
        self.const = [c for c in Xb.columns if Xb[c].nunique(dropna=False) <= 1]   # étape 8
        self.num_cols = [c for c in self.num_cols if c not in self.const]
        self.cat_cols = [c for c in self.cat_cols if c not in self.const]
        Xb = Xb.drop(columns=self.const)

        if self.encoding == "label":                                              # étape 9
            self.maps = {c: {v: i for i, v in enumerate(sorted(Xb[c].unique()))} for c in self.cat_cols}
        else:
            self.columns = pd.get_dummies(Xb, columns=self.cat_cols, dtype=float).columns.tolist()
        if self.scaling != "none" and self.num_cols:                              # étape 10
            sc = StandardScaler() if self.scaling == "standard" else MinMaxScaler()
            self.scaler = sc.fit(Xb[self.num_cols])
        return self

    def transform(self, X):
        Xb = self.cleaned(X)
        if self.encoding == "label":
            for c in self.cat_cols:
                Xb[c] = Xb[c].map(self.maps[c]).fillna(-1)       # -1 si catégorie inconnue
        else:
            Xb = pd.get_dummies(Xb, columns=self.cat_cols, dtype=float)
            Xb = Xb.reindex(columns=self.columns, fill_value=0.0)
        if self.scaler is not None:
            Xb[self.num_cols] = self.scaler.transform(Xb[self.num_cols])
        return Xb
