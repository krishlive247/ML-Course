"""
Part 4: Clustering on a real dataset (wine, labels hidden).

Question: in Part 3 we TOLD the classifiers which cultivar each wine came from.
If we hide that column, can clustering rediscover the three cultivars from
the 13 chemical measurements alone?

Steps:
  1. Load data, set the cultivar column aside (we only use it to grade at the end)
  2. Scale the features (distances!)       <- and show what happens if you don't
  3. Choose k: elbow (WCSS) and silhouette score
  4. Run several clustering methods with k = 3:
       K-Means, hierarchical (ward / complete / average / single), Gaussian mixture, DBSCAN
  5. Grade them against the hidden labels: adjusted Rand index (ARI), and silhouette
  6. Cross-tab the best clustering against the true cultivars
  7. Profile the clusters: what makes each one different?
  8. Plot everything in 2D with PCA (a preview of Part 9)

Run:  python clustering_models.py
Data: data/wine.csv (178 rows) - the UCI Wine dataset, as shipped with
      scikit-learn (sklearn.datasets.load_wine). Same file as Part 3.
Makes: wine_clusters.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
section("1. Load the data and hide the labels")
wine = pd.read_csv(HERE / "data" / "wine.csv")
truth = wine["cultivar"]          # kept ONLY for grading at the end
X = wine.drop(columns="cultivar")
print(f"Shape: {X.shape}  (13 measurements, no label used for clustering)")
print("Hidden truth:", truth.value_counts().sort_index().to_dict())

# ---------------------------------------------------------------------------
# 2. Scaling matters
# ---------------------------------------------------------------------------
section("2. Why scale? K-Means on raw vs scaled features")
print("Feature ranges (std):")
print(X.std().round(2).sort_values(ascending=False).head(4).to_string())
raw_labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
X_s = StandardScaler().fit_transform(X)
scaled_labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_s)
print(f"\nK-Means on RAW features:    ARI vs truth = {adjusted_rand_score(truth, raw_labels):.3f}")
print(f"K-Means on SCALED features: ARI vs truth = {adjusted_rand_score(truth, scaled_labels):.3f}")
print("Proline (std ~315) dominates the raw distances, so raw K-Means mostly clusters by proline alone.")

# ---------------------------------------------------------------------------
# 3. Choose k
# ---------------------------------------------------------------------------
section("3. Choose k: elbow and silhouette (scaled data)")
print(" k      WCSS   silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_s)
    print(f"{k:2d}  {km.inertia_:8.1f}   {silhouette_score(X_s, km.labels_):.3f}")
print("Silhouette peaks at k = 3, and WCSS drops much less after 3: both point to 3 groups.")

# ---------------------------------------------------------------------------
# 4 + 5. Several methods, graded against the hidden truth
# ---------------------------------------------------------------------------
section("4-5. Seven clusterings, graded with ARI (vs truth) and silhouette")
methods = {
    "K-Means": KMeans(n_clusters=3, n_init=10, random_state=0),
    "Hierarchical (ward)": AgglomerativeClustering(n_clusters=3, linkage="ward"),
    "Hierarchical (complete)": AgglomerativeClustering(n_clusters=3, linkage="complete"),
    "Hierarchical (average)": AgglomerativeClustering(n_clusters=3, linkage="average"),
    "Hierarchical (single)": AgglomerativeClustering(n_clusters=3, linkage="single"),
    "Gaussian mixture": GaussianMixture(n_components=3, n_init=5, random_state=0),
    "DBSCAN (eps=2.3)": DBSCAN(eps=2.3, min_samples=5),
}
labels_by_method = {}
rows = []
for name, model in methods.items():
    labels = model.fit_predict(X_s)
    labels_by_method[name] = labels
    found = len(set(labels) - {-1})
    sil = silhouette_score(X_s, labels) if found > 1 else float("nan")
    rows.append({
        "method": name,
        "clusters": found,
        "noise": int((labels == -1).sum()),
        "sizes": sorted(np.bincount(labels[labels >= 0]).tolist(), reverse=True),
        "ARI vs truth": adjusted_rand_score(truth, labels),
        "silhouette": sil,
    })
results = pd.DataFrame(rows).sort_values("ARI vs truth", ascending=False)
print(results.to_string(index=False, float_format="%.3f"))
print("\nARI: 1 = same grouping as the real cultivars, 0 = no better than random labels.")
print("DBSCAN struggles in 13 dimensions: one eps cannot fit clusters of different density.")
print("Single linkage 'chains' points together: one giant cluster plus two tiny ones.")

# ---------------------------------------------------------------------------
# 6. Cross-tab the best one
# ---------------------------------------------------------------------------
section("6. K-Means clusters vs the real cultivars")
km_labels = labels_by_method["K-Means"]
ct = pd.crosstab(truth, km_labels, rownames=["cultivar"], colnames=["cluster"])
print(ct)
matched = ct.max(axis=1).sum()
print(f"\nIf each cluster is named after its majority cultivar, {matched} of {len(X)} wines "
      f"({matched / len(X):.1%}) land in the right group, without ever seeing a label.")

# ---------------------------------------------------------------------------
# 7. Profile the clusters
# ---------------------------------------------------------------------------
section("7. Profile: mean of each measurement per K-Means cluster (original units)")
profile = X.groupby(km_labels).mean().T
profile.columns = [f"cluster {c}" for c in profile.columns]
# rank features by how much the cluster means differ (in standard deviations)
spread = (X.groupby(km_labels).mean().max() - X.groupby(km_labels).mean().min()) / X.std()
profile["spread (sd)"] = spread
print(profile.sort_values("spread (sd)", ascending=False).round(2).to_string())
print("\nThe features that separate the clusters most are the ones to look at first.")

# ---------------------------------------------------------------------------
# 8. Picture in 2D with PCA
# ---------------------------------------------------------------------------
section("8. Plot in 2D with PCA")
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_s)
print(f"Two PCA components keep {pca.explained_variance_ratio_.sum():.1%} of the variance.")
panels = [("True cultivars (hidden)", pd.factorize(truth, sort=True)[0]),
          ("K-Means", km_labels),
          ("Hierarchical (ward)", labels_by_method["Hierarchical (ward)"]),
          ("Gaussian mixture", labels_by_method["Gaussian mixture"]),
          ("Hierarchical (single)", labels_by_method["Hierarchical (single)"]),
          ("DBSCAN (eps=2.3)", labels_by_method["DBSCAN (eps=2.3)"])]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
cmap = np.array(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
for ax, (name, labels) in zip(axes.ravel(), panels):
    colours = np.where(labels == -1, "lightgrey", cmap[np.clip(labels, 0, 4)])
    ax.scatter(X_2d[:, 0], X_2d[:, 1], c=colours, s=20, edgecolor="k", linewidth=0.3)
    sub = "" if name.startswith("True") else f"  ARI {adjusted_rand_score(truth, labels):.2f}"
    ax.set_title(name + sub, fontsize=10)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
fig.suptitle("Wine clustering seen through PCA (grey = DBSCAN noise). Colours are arbitrary per panel.")
fig.tight_layout()
fig.savefig(HERE / "wine_clusters.png", dpi=90)
print("saved wine_clusters.png")
