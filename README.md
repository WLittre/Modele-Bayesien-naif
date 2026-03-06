# Classification d'émotions dans la parole — Modèle Bayésien Naïf

**Auteur :** William Littre

## Description

Ce projet implémente un classifieur Bayésien naïf gaussien pour la détection d'émotions dans la parole, à partir du corpus **AIBO**. Le corpus contient des enregistrements d'enfants interagissant avec un robot chien (Aibo) dans deux écoles allemandes. Les émotions sont réduites à une classification binaire selon la valence :

- **NEG** : colère, empathie
- **IDL** : neutre, positive, reste

## Structure du projet

| Fichier | Description |
|---|---|
| `WilliamLittreDM.ipynb` | Notebook complet avec consignes et réponses |
| `WilliamLittreDM.py` | Script Python autonome (code uniquement) |
| `aibo_train.csv` | Données d'apprentissage (descripteurs audio + labels) |
| `aibo_test.csv` | Données de test (descripteurs audio + labels) |

## Pipeline

1. **Analyse des données** — Nettoyage des descripteurs (suppression des colonnes constantes), visualisation des distributions et matrice de corrélation.
2. **Modèle Bayésien naïf (implémentation manuelle)** — Calcul des probabilités a priori, estimation des paramètres gaussiens par classe (moyenne, écart-type), calcul de la log-vraisemblance, classification par maximum a posteriori (MAP).
3. **Évaluation** — Calcul de l'accuracy sur le jeu de test.
4. **Comparaison avec scikit-learn** — Entraînement d'un `GaussianNB` et affichage de la matrice de confusion.

## Descripteurs

Les descripteurs audio sont extraits via **OpenSMILE** (configuration eGeMAPSv02), produisant un vecteur de 88 valeurs continues par segment de parole.

## Prérequis

```
pip install pandas numpy matplotlib scikit-learn
```

## Exécution

```
python WilliamLittreDM.py
```

Les fichiers `aibo_train.csv` et `aibo_test.csv` doivent être présents dans le même répertoire.
