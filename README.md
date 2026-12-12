# Projet final Data Mining : IHM de prétraitement et classification

Application Streamlit qui marche avec différents datasets.

## Lancer
```
pip install -r requirements.txt
streamlit run app.py
```

## Fonctionnalités
1. Import CSV / Excel (1 feuille) / ARFF
2. Visualisation : head, types, manquants, doublons, describe, histogrammes, box plots, corrélation
3. Prétraitement, dans l'ordre : types, attributs non significatifs, doublons, standardisation des catégorielles, manquants (moyenne/médiane/mode), outliers (box plot + IQR), split 80/20, attributs constants, encodage, normalisation
4. KNN : courbe des k, meilleur k utilisé pour les métriques | Naïve Bayes : choix de la bibliothèque (Gaussian / Categorical / Bernoulli / Multinomial) | C4.5 et CART : courbe des métriques selon la profondeur, profondeur saisie, affichage de l'arbre
5. Évaluation : accuracy, precision, recall, F1, matrice de confusion, ROC/AUC
6. Prédiction : formulaire dynamique, même prétraitement que le train

## Structure
| Fichier | Rôle | Membre |
|---|---|---|
| `modules/loader.py`, `explore.py` | import, infos | 1 |
| `modules/preprocessing.py` | manquants, doublons, outliers | 2 |
| `modules/preprocessing.py` | encodage, normalisation, split | 3 |
| `modules/models.py` | 4 algorithmes | 4 |
| `modules/evaluation.py` | métriques, graphiques | 5 |
| `modules/prediction.py`, README, rapport | prédiction, doc | 6 |

## Choix techniques
- Pour éviter la fuite de données : split d'abord, `fit` du prétraitement sur le train, `transform` sur le test et sur les saisies.
- Cible continue : discrétisée en classes (quantiles).
- C4.5 : scikit-learn n'implémente que CART ; `criterion="entropy"` approche C4.5 (sans ratio de gain).
