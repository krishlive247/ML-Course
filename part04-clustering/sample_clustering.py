"""
Part 4: Clustering, follow-along answer (matches the step-by-step guide in README.md).

Data: data/mall_customers.csv (200 made-up mall customers)
      CustomerID, Gender, Age, AnnualIncome_k (k$), SpendingScore (1-100)
      There is NO label column: nobody told us which "type" each customer is.
      Clustering has to discover the groups on its own.

Part A: K-Means (elbow method, fit, centroids, predict a new customer, silhouette)
Part B: Hierarchical clustering (dendrogram, agglomerative, compare with K-Means)
Part C: Profile the segments and give them business names
Part D: Where K-Means fails (moon shapes) and DBSCAN fixes it

Run:  python sample_clustering.py
Makes: raw_customers.png, elbow.png, kmeans_clusters.png, dendrogram.png,
       hierarchical_clusters.png, kmeans_vs_dbscan.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
np.set_printoptions(precision=2, suppress=True)
pd.set_option("display.width", 120)
COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def scatter_clusters(ax, X, labels, title, centers=None):
    for k in np.unique(labels):
        pts = X[labels == k]
        name = "noise" if k == -1 else f"cluster {k}"
        colour = "lightgrey" if k == -1 else COLOURS[k % len(COLOURS)]
        ax.scatter(pts[:, 0], pts[:, 1], s=22, c=colour, label=name, edgecolor="k", linewidth=0.3)
    if centers is not None:
        ax.scatter(centers[:, 0], centers[:, 1], s=250, c="yellow", marker="*",
                   edgecolor="k", label="centroids")
    ax.set_title(title, fontsize=10)


# ===========================================================================
# Part A: K-Means
# ===========================================================================
section("Step 2: Load mall_customers.csv")
dataset = pd.read_csv(HERE / "data" / "mall_customers.csv")
print(dataset.head())
print(dataset.describe().round(1))
X = dataset[["AnnualIncome_k", "SpendingScore"]].to_numpy()
print(f"X shape {X.shape}  (no y: this is unsupervised learning)")

section("Step 3: Look at the raw data")
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(X[:, 0], X[:, 1], s=22, c="grey", edgecolor="k", linewidth=0.3)
ax.set_xlabel("Annual income (k$)")
ax.set_ylabel("Spending score (1-100)")
ax.set_title("200 customers, no labels. How many groups do you see?")
fig.tight_layout()
fig.savefig(HERE / "raw_customers.png", dpi=100)
print("saved raw_customers.png  (your eye probably sees 5 blobs)")

section("Step 4: Elbow method: WCSS for k = 1..10")
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)  # inertia_ = WCSS = sum of squared distances to own centroid
for k, w in zip(range(1, 11), wcss):
    print(f"k={k:2d}  WCSS={w:10.0f}")
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(range(1, 11), wcss, marker="o")
ax.axvline(5, ls="--", c="grey")
ax.set_xlabel("Number of clusters k")
ax.set_ylabel("WCSS (inertia)")
ax.set_title("Elbow method: the curve bends at k = 5")
fig.tight_layout()
fig.savefig(HERE / "elbow.png", dpi=100)
print("saved elbow.png")

section("Step 5: Fit K-Means with k = 5")
kmeans = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)
y_kmeans = kmeans.fit_predict(X)
print("first 10 cluster labels:", y_kmeans[:10])
print("customers per cluster:", np.bincount(y_kmeans))
print("centroids (income k$, spending score):")
print(kmeans.cluster_centers_)
print(f"WCSS = {kmeans.inertia_:.0f}, iterations = {kmeans.n_iter_}")

section("Step 6: Plot the clusters and centroids")
fig, ax = plt.subplots(figsize=(7, 5))
scatter_clusters(ax, X, y_kmeans, "K-Means, k = 5", kmeans.cluster_centers_)
ax.set_xlabel("Annual income (k$)")
ax.set_ylabel("Spending score (1-100)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "kmeans_clusters.png", dpi=100)
print("saved kmeans_clusters.png")

section("Step 7: Which cluster does a new customer join?")
new_customers = np.array([[30, 85], [100, 10], [60, 50]])
for c, k in zip(new_customers, kmeans.predict(new_customers)):
    print(f"income {c[0]:3d}k, score {c[1]:2d}  ->  cluster {k}")

section("Step 8: Silhouette score for k = 2..10 (higher is better, max 1)")
for k in range(2, 11):
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    print(f"k={k:2d}  silhouette={silhouette_score(X, labels):.3f}")

# ===========================================================================
# Part B: Hierarchical clustering
# ===========================================================================
section("Step 9: Dendrogram (Ward linkage)")
fig, ax = plt.subplots(figsize=(11, 5))
link = sch.linkage(X, method="ward")
sch.dendrogram(link, ax=ax, no_labels=True, color_threshold=180)
ax.axhline(180, ls="--", c="grey")
ax.set_title("Dendrogram: cut at the dashed line -> 5 clusters")
ax.set_xlabel("Customers")
ax.set_ylabel("Ward distance")
fig.tight_layout()
fig.savefig(HERE / "dendrogram.png", dpi=90)
print("last 6 merge heights (biggest jumps = natural cut):")
print(link[-6:, 2].round(0))
print("saved dendrogram.png")

section("Step 10: Agglomerative clustering with 5 clusters")
hc = AgglomerativeClustering(n_clusters=5, linkage="ward")
y_hc = hc.fit_predict(X)
print("customers per cluster:", np.bincount(y_hc))
print("cross-tab K-Means (rows) vs hierarchical (columns):")
print(pd.crosstab(y_kmeans, y_hc, rownames=["kmeans"], colnames=["hc"]))
print(f"adjusted Rand index (1 = identical groupings): {adjusted_rand_score(y_kmeans, y_hc):.3f}")

section("Step 11: Plot the hierarchical clusters")
fig, ax = plt.subplots(figsize=(7, 5))
scatter_clusters(ax, X, y_hc, "Hierarchical (Ward), 5 clusters")
ax.set_xlabel("Annual income (k$)")
ax.set_ylabel("Spending score (1-100)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "hierarchical_clusters.png", dpi=100)
print("saved hierarchical_clusters.png")

# ===========================================================================
# Part C: Profile the segments
# ===========================================================================
section("Step 12: Profile each K-Means segment")
dataset["Cluster"] = y_kmeans
profile = dataset.groupby("Cluster").agg(
    customers=("CustomerID", "count"),
    income_k=("AnnualIncome_k", "mean"),
    score=("SpendingScore", "mean"),
    age=("Age", "mean"),
    share_female=("Gender", lambda g: (g == "Female").mean()),
).round({"income_k": 1, "score": 1, "age": 1, "share_female": 2})


def name_segment(row):
    rich = row.income_k > 70
    poor = row.income_k < 40
    spends = row.score > 60
    saves = row.score < 40
    if rich and spends:
        return "Target: rich spenders"
    if rich and saves:
        return "Careful: rich savers"
    if poor and spends:
        return "Careless: low income, big spenders"
    if poor and saves:
        return "Sensible: low income, low spend"
    return "Standard: average everything"


profile["segment"] = profile.apply(name_segment, axis=1)
print(profile.to_string())

# ===========================================================================
# Part D: Where K-Means fails
# ===========================================================================
section("Step 13: Two moons: K-Means vs hierarchical vs DBSCAN")
Xm, ym = make_moons(n_samples=300, noise=0.06, random_state=0)
Xm_s = StandardScaler().fit_transform(Xm)
km_m = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xm_s)
single_m = AgglomerativeClustering(n_clusters=2, linkage="single").fit_predict(Xm_s)
db_m = DBSCAN(eps=0.3, min_samples=5).fit_predict(Xm_s)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, labels, name in zip(
    axes, [km_m, single_m, db_m],
    ["K-Means (k=2)", "Hierarchical, single linkage", "DBSCAN (eps=0.3, min_samples=5)"],
):
    ari = adjusted_rand_score(ym, labels)
    scatter_clusters(ax, Xm_s, labels, f"{name}\nARI vs true moons = {ari:.2f}")
    print(f"{name:35s} ARI = {ari:.3f}, clusters found = {len(set(labels) - {-1})}, "
          f"noise points = {(labels == -1).sum()}")
fig.tight_layout()
fig.savefig(HERE / "kmeans_vs_dbscan.png", dpi=90)
print("saved kmeans_vs_dbscan.png")
print("K-Means cuts straight through both moons: it can only make round, convex blobs.")
