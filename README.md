# Tourist Profile Segmentation with Clustering

> 🇪🇸 [Versión en español](README.es.md)

Unsupervised learning project — Data Science MSc, University of Granada.

This project applies clustering techniques to segment travellers into distinct behavioural profiles based on how they rate different categories of tourist attractions. The goal is to uncover latent market segments that could support personalized recommendation systems and targeted marketing, without using any prior labels.

## Overview

The analysis works on the **Travel Review Ratings** dataset (~5,450 users, 24 numeric features), where each feature is a user's average rating (0–5) for a category of place — churches, beaches, museums, restaurants, malls, gyms, and so on.

Three clustering families are applied and compared to test whether the discovered structure is stable across methods:

- **K-Means** (centroid-based)
- **Gaussian Mixture Models** (distribution-based, with PCA preprocessing)
- **Agglomerative hierarchical clustering** (connectivity-based, Ward linkage)

The optimal number of clusters is chosen using several internal validity metrics (silhouette, Davies–Bouldin, Calinski–Harabasz, plus AIC/BIC for GMM), combined with interpretability of the resulting profiles.

## Key results

All three algorithms independently converge on **k = 4** as the optimal number of clusters, which is a strong sign that the segmentation reflects real structure in the data rather than an artefact of one method. The four tourist profiles identified are:

| Profile | Characterised by |
|---------|------------------|
| **Urban & artistic** | Hotels, juice bars, fast food, art galleries |
| **Leisure & consumption** | Restaurants, malls, pubs/bars, zoos |
| **Non-urban** | Resorts, beaches, viewpoints, monuments, gardens |
| **Culture & nature** | Theatres, museums, parks, beaches |

GMM and hierarchical clustering both recover essentially the same four profiles found by K-Means, confirming the stability of the solution. A sub-clustering analysis of the largest group revealed two finer behavioural sub-segments (social leisure vs. cultural/healthy consumption).

## Workflow

The analysis follows a full unsupervised-learning pipeline:

1. **EDA & cleaning** — handling missing values, duplicates, outliers, and a mis-recorded column.
2. **Transformation** — log transform on highly skewed variables, followed by Min-Max scaling so distances aren't dominated by scale.
3. **Dimensionality reduction** — PCA applied only where needed (GMM), preserving interpretability elsewhere.
4. **Modeling** — the three clustering families above, each tuned over a range of k.
5. **Profiling** — heatmaps of per-cluster feature means to translate clusters into business-readable personas.

## Repository structure

```
.
├── README.md          # This file (English)
├── README.es.md       # Spanish version
├── Trabajo.ipynb      # Main notebook (full analysis and results)
├── eda.ipynb          # Extended exploratory data analysis
└── experimentos.py    # Helper functions (metrics, plots, PCA biplot)
```

## Tech stack

Python, with `scikit-learn`, `pandas`, `numpy`, `matplotlib` and `seaborn`.

## Data source

[Travel Review Ratings](https://archive.ics.uci.edu/dataset/485/tarvel+review+ratings) — UCI Machine Learning Repository (also available on [Kaggle](https://www.kaggle.com/datasets/ishbhms/travel-review-ratings)).

## Limitations & future work

The dataset contains only behavioural ratings, with no demographic information (age, origin, etc.), which limits how far each profile can be characterised. Adding demographic data would be a natural next step to enrich the segmentation.

## Author

Pablo González Gómez — [LinkedIn](https://www.linkedin.com/in/pablo-gonzalez-gomez)
