# Part 04: Clustering

Finding **groups in data that has no labels**. In Parts 2 and 3 every row came with the answer (salary, bought / didn't buy). Here nobody tells us the answer: the algorithm has to discover the groups on its own. This is **unsupervised learning**.

| File | What it is |
|---|---|
| [data/mall_customers.csv](data/mall_customers.csv) | 200 rows: CustomerID, Gender, Age, AnnualIncome_k (k$), SpendingScore (1-100). Made-up practice data: which kinds of customers shop at this mall? No label column |
| [sample_clustering.py](sample_clustering.py) | Finished answer for the follow-along |
| [sample_output.txt](sample_output.txt) | What the follow-along prints |
| [raw_customers.png](raw_customers.png), [elbow.png](elbow.png), [kmeans_clusters.png](kmeans_clusters.png), [dendrogram.png](dendrogram.png), [hierarchical_clusters.png](hierarchical_clusters.png), [kmeans_vs_dbscan.png](kmeans_vs_dbscan.png) | Plots the follow-along makes |
| [clustering_models.py](clustering_models.py) | Bigger example: hide the cultivar column of the wine data and see if seven clustering methods can rediscover it |
| [output.txt](output.txt), [wine_clusters.png](wine_clusters.png) | What the wine script prints and draws |
| [data/wine.csv](data/wine.csv) | 178 wines, 13 chemical measurements + cultivar. The [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine) dataset, as shipped with scikit-learn (same file as Part 3) |

## Supervised vs unsupervised

|  | Classification (Part 3) | Clustering (Part 4) |
|---|---|---|
| Training data | X **and** y (the right answers) | X only |
| Goal | Predict the known label for new rows | Discover groups nobody has named yet |
| "Correct" answer? | Yes, you can measure accuracy | No single right answer; you judge usefulness |
| Example | Will this customer buy? | What kinds of customers do we have? |

Typical uses: customer segmentation, grouping news articles or products, finding unusual transactions (points that fit no group), compressing colours in an image, and as a first look at any new dataset.

## The methods in one table

| Method | How it groups | You choose | Cluster shapes | Watch out for |
|---|---|---|---|---|
| **K-Means** | Each point joins its nearest centroid; centroids move to the mean of their points; repeat | k (number of clusters) | Round, similar-sized blobs | Must pick k; sensitive to scaling, outliers and starting positions (use k-means++) |
| **Hierarchical (agglomerative)** | Start with every point alone, keep merging the two closest groups | Linkage + where to cut the dendrogram | Ward: round blobs. Single: any shape (chains) | Slow on big data (memory ~ n²); merges can't be undone |
| DBSCAN (bonus) | Dense regions become clusters; points in sparse areas are noise | eps (radius) and min_samples | Any shape | One eps for all clusters; struggles in many dimensions |
| Gaussian mixture (bonus) | Each cluster is a bell curve; soft membership (probabilities) | k | Ellipses of any tilt | Can overfit; needs k |

All of them use **distances**, so scale features first (unless they are already in the same units, like the two features in the mall data).

## Build it yourself, step by step

One small dataset with two features you can **draw**: annual income and spending score. Same workflow as Parts 1 to 3: one step at a time, check, continue.

### Step 0: Set up

```bash
git clone https://github.com/krishlive247/ML-Course.git
cd ML-Course/part04-clustering
pip install -r requirements.txt
```

Create `my_clustering.ipynb` (one cell per step) or `my_clustering.py` in this folder.

### Step 1: Import the libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)
```

✅ Check: no error.

### Step 2: Load the data

```python
dataset = pd.read_csv("data/mall_customers.csv")
print(dataset.head())
print(dataset.describe())

X = dataset[["AnnualIncome_k", "SpendingScore"]].to_numpy()   # 2D: (200, 2)
print(X.shape)
```

✅ Check: `(200, 2)`. Notice there is **no y**. No train/test split either: there is nothing to predict and grade, so we cluster all 200 customers.

### Step 3: Look at the raw data

```python
plt.scatter(X[:, 0], X[:, 1], s=20, c="grey")
plt.xlabel("Annual income (k$)"); plt.ylabel("Spending score (1-100)")
plt.show()
```

✅ Check: compare with [raw_customers.png](raw_customers.png). Your eye probably sees **5 blobs**: four corners and one in the middle. Can the computer find them without being told?

### Step 4: Choose k with the elbow method

K-Means needs you to say how many clusters (k). Try k = 1 to 10 and record the **WCSS** (within-cluster sum of squares: for every point, the squared distance to its own centroid, all added up). scikit-learn calls it `inertia_`.

```python
from sklearn.cluster import KMeans

wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker="o")
plt.xlabel("Number of clusters k"); plt.ylabel("WCSS")
plt.show()
```

✅ Check: WCSS falls 258,174 → 167,924 → 92,807 → 59,973 → **32,735** (k = 5) → 26,488 → 21,105 … Big drops up to k = 5, small drops after. The bend (the "elbow") is at **k = 5**. Compare with [elbow.png](elbow.png).

Why not just pick the k with the lowest WCSS? Because WCSS always falls as k grows. At k = 200 every customer is its own cluster and WCSS = 0, which tells you nothing.

### Step 5: Fit K-Means with k = 5

```python
kmeans = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)
y_kmeans = kmeans.fit_predict(X)     # fit, then return each customer's cluster number
print(y_kmeans[:10])
print(np.bincount(y_kmeans))         # customers per cluster
print(kmeans.cluster_centers_)
```

✅ Check: cluster sizes **[83 36 24 33 24]** and centroids about

| cluster | income (k$) | score |
|---|---|---|
| 0 | 55.2 | 49.8 |
| 1 | 86.2 | 82.9 |
| 2 | 26.6 | 75.8 |
| 3 | 90.2 | 15.2 |
| 4 | 26.8 | 20.8 |

The cluster **numbers** are arbitrary (another seed may call the same group "3" instead of "1"). Only the grouping matters.

How it works:
1. Place k centroids (k-means++ spreads them out instead of choosing at random).
2. **Assign**: every point joins its nearest centroid.
3. **Update**: move every centroid to the mean of its points.
4. Repeat 2 and 3 until nothing changes. Here it needed only 3 rounds (`kmeans.n_iter_`).

### Step 6: Plot the clusters and the centroids

```python
for k in range(5):
    plt.scatter(X[y_kmeans == k, 0], X[y_kmeans == k, 1], s=20, label=f"cluster {k}")
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=250, c="yellow", marker="*", edgecolor="k", label="centroids")
plt.xlabel("Annual income (k$)"); plt.ylabel("Spending score (1-100)")
plt.legend(); plt.show()
```

✅ Check: five colours, one per blob, each star in the middle of its blob. Compare with [kmeans_clusters.png](kmeans_clusters.png).

### Step 7: Put a new customer in a cluster

```python
print(kmeans.predict([[30, 85], [100, 10], [60, 50]]))
```

✅ Check: `[2 3 0]`. A low-income big spender, a rich saver and an average customer each join the nearest centroid.

### Step 8: Check k with the silhouette score

The elbow is a judgement call. The **silhouette score** is a number: for each point, compare *a* = average distance to its own cluster with *b* = average distance to the nearest other cluster, `s = (b − a) / max(a, b)`. Close to 1 = well inside its cluster, 0 = on a border, negative = probably in the wrong cluster. Average it over all points.

```python
from sklearn.metrics import silhouette_score

for k in range(2, 11):
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    print(k, round(silhouette_score(X, labels), 3))
```

✅ Check: it rises to **0.609 at k = 5** (k = 4: 0.530, k = 6: 0.589), then falls. Elbow and silhouette agree.

### Step 9: Hierarchical clustering: draw the dendrogram

A different idea: start with 200 clusters of one customer each and keep **merging the two closest clusters** until only one is left. The **dendrogram** records every merge and how far apart the two groups were.

```python
import scipy.cluster.hierarchy as sch

link = sch.linkage(X, method="ward")     # ward = merge the pair that adds the least WCSS
sch.dendrogram(link, no_labels=True)
plt.axhline(180, ls="--", c="grey")
plt.ylabel("Ward distance"); plt.show()
print(link[-6:, 2].round(0))             # heights of the last 6 merges
```

✅ Check: the last merges happen at heights **102, 121, 234, 248, 401, 411**. The biggest gap without a merge is between 121 and 234. Cutting anywhere in that gap (the dashed line at 180) crosses **5** vertical lines → 5 clusters. Compare with [dendrogram.png](dendrogram.png).

How to read it: the taller a vertical line, the more different the two groups it joins. Cut where the lines are tallest.

### Step 10: Fit agglomerative clustering and compare

```python
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

hc = AgglomerativeClustering(n_clusters=5, linkage="ward")
y_hc = hc.fit_predict(X)
print(np.bincount(y_hc))
print(pd.crosstab(y_kmeans, y_hc, rownames=["kmeans"], colnames=["hc"]))
print(adjusted_rand_score(y_kmeans, y_hc))
```

✅ Check: sizes **[35 82 39 22 22]**, adjusted Rand index about **0.933**. The crosstab shows each K-Means cluster maps almost entirely onto one hierarchical cluster; only about 6 border customers swap. Two different algorithms, nearly the same 5 segments: a good sign the groups are real.

**Adjusted Rand index (ARI)** compares two groupings, ignoring what the clusters are called: 1 = identical, 0 = no better than random.

### Step 11: Plot the hierarchical clusters

Reuse the Step 6 loop with `y_hc` instead of `y_kmeans` (there are no centroids). Compare with [hierarchical_clusters.png](hierarchical_clusters.png).

### Step 12: Give the segments business names

Clustering finds groups; **you** decide what they mean. Look at averages per cluster, including columns we did not cluster on:

```python
dataset["Cluster"] = y_kmeans
print(dataset.groupby("Cluster")[["AnnualIncome_k", "SpendingScore", "Age"]].mean().round(1))
```

✅ Check:

| Cluster | Customers | Income (k$) | Score | Age | Share female | Name |
|---|---|---|---|---|---|---|
| 1 | 36 | 86.2 | 82.9 | 33.2 | 0.44 | **Target**: rich spenders. Main focus for new offers |
| 3 | 33 | 90.2 | 15.2 | 38.8 | 0.61 | **Careful**: rich savers. Could spend more; find out why they don't |
| 0 | 83 | 55.2 | 49.8 | 45.2 | 0.54 | **Standard**: average everything. Biggest group |
| 2 | 24 | 26.6 | 75.8 | 25.4 | 0.58 | **Careless**: low income, big spenders. Young |
| 4 | 24 | 26.8 | 20.8 | 45.7 | 0.71 | **Sensible**: low income, low spend |

Age wasn't used for clustering, but the segments still differ by age: the big spenders are younger.

### Step 13: Where K-Means fails, and DBSCAN

K-Means can only draw **round blobs** (each point goes to the nearest centre). Try two interlocking half-moons:

```python
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

Xm, ym = make_moons(n_samples=300, noise=0.06, random_state=0)   # ym = true moon, for grading only
Xm = StandardScaler().fit_transform(Xm)
for name, model in {
    "K-Means":        KMeans(n_clusters=2, n_init=10, random_state=0),
    "Single linkage": AgglomerativeClustering(n_clusters=2, linkage="single"),
    "DBSCAN":         DBSCAN(eps=0.3, min_samples=5),
}.items():
    labels = model.fit_predict(Xm)
    print(name, round(adjusted_rand_score(ym, labels), 3))
```

✅ Check: K-Means **0.470** (cuts both moons in half), single linkage **1.000**, DBSCAN **0.993** (one point labelled noise, `-1`). Compare with [kmeans_vs_dbscan.png](kmeans_vs_dbscan.png).

DBSCAN: a point with at least `min_samples` neighbours within radius `eps` is a **core** point. Core points that reach each other form one cluster, which can snake around any shape. Points reachable from no core point are **noise**. You never choose k.

### Try this: the random initialisation trap

```python
for seed in range(5):
    km = KMeans(n_clusters=5, init="random", n_init=1, random_state=seed).fit(X)
    print(seed, round(km.inertia_))
```

Seeds 0, 1 and 2 reach WCSS ≈ 32,735, but seeds 3 and 4 get stuck at **53,329** and **56,876**: two centroids start in the same blob and never escape, so two real blobs get merged. Two fixes, both on by default: `init="k-means++"` (spread the starting centroids out) and `n_init=10` (run 10 times, keep the lowest WCSS).

## Bigger example: can clustering rediscover the wine cultivars?

In Part 3 we gave the classifiers the cultivar column. [clustering_models.py](clustering_models.py) **hides** it, clusters the 13 chemical measurements, and only at the end checks the groups against the truth. Full output: [output.txt](output.txt).

**Scaling is not optional.** Proline has a standard deviation of about 315; most other features are below 3. K-Means on raw features scores ARI **0.371** (it basically sorts by proline). After `StandardScaler`: **0.897**.

**Choosing k.** Silhouette on scaled data: k = 2: 0.268, **k = 3: 0.285**, k = 4: 0.246. The data itself points to 3 groups, which matches the 3 cultivars.

| Method (k = 3, scaled) | Clusters | Sizes | ARI vs truth | Silhouette |
|---|---|---|---|---|
| **K-Means** | 3 | 65, 62, 51 | **0.897** | **0.285** |
| Gaussian mixture | 3 | 64, 63, 51 | 0.880 | 0.284 |
| Hierarchical (ward) | 3 | 64, 58, 56 | 0.790 | 0.277 |
| Hierarchical (complete) | 3 | 69, 58, 51 | 0.577 | 0.204 |
| DBSCAN (eps = 2.3) | 2 + 42 noise | 94, 42 | 0.384 | 0.174 |
| Hierarchical (average) | 3 | 174, 3, 1 | −0.005 | 0.158 |
| Hierarchical (single) | 3 | 174, 3, 1 | −0.007 | 0.183 |

K-Means clusters vs the real cultivars:

| | cluster 0 | cluster 1 | cluster 2 |
|---|---|---|---|
| cultivar_1 | 0 | 0 | **59** |
| cultivar_2 | **65** | 3 | 3 |
| cultivar_3 | 0 | **48** | 0 |

Naming each cluster after its majority cultivar, **172 of 178 wines (96.6%)** land in the right group, without ever seeing a label. The classifiers in Part 3 reached 93-100% *with* labels.

What to notice:

- The features that separate the clusters most (difference in cluster means, in standard deviations): flavanoids (2.2), OD280/OD315 (2.1), proline (1.9), total phenols (1.9), colour intensity (1.8). The same chemistry the Part 3 classifiers relied on.
- **Average and single linkage fail** here: they chain everything into one cluster of 174 plus two tiny outlier clusters. Ward linkage is the safe default.
- **DBSCAN struggles in 13 dimensions**: one radius can't fit clusters of different density, and distances become less meaningful as dimensions grow. It shines on low-dimensional data with odd shapes (Step 13).
- In real projects you have no truth column. Then silhouette, the elbow, the dendrogram and whether the segments **make business sense** are all you have.
- [wine_clusters.png](wine_clusters.png) shows the result squeezed into 2D with PCA (Part 9 explains PCA).

## Evaluating clusters

| Measure | Needs true labels? | Range | Question it answers |
|---|---|---|---|
| WCSS / inertia | No | 0 and up, lower is tighter | How compact are the clusters? Always falls as k grows, so use it for the elbow, not alone |
| Silhouette score | No | −1 to 1, higher is better | Are points closer to their own cluster than to the next one? |
| Dendrogram gap | No | visual | Where is the biggest jump in merge distance? |
| Adjusted Rand index | Yes (or a second clustering) | about 0 (random) to 1 (identical) | Do two groupings agree, ignoring cluster names? |
| Business sense | No | your judgement | Can you name each segment and act on it? |

## Method diagrams

GitHub draws these automatically.

### Which clustering method should I try?

```mermaid
flowchart TD
    A["Unlabelled data: want groups"] --> S["Scale the features first"]
    S --> B{"Know roughly how many groups?"}
    B -- "Yes, or can test k" --> C{"Clusters roughly round and similar size?"}
    C -- Yes --> D["K-Means (k-means++, n_init=10)"]
    C -- "No, elliptical / overlapping" --> G["Gaussian mixture"]
    B -- "No, want to see the structure" --> E{"Fewer than ~10,000 rows?"}
    E -- Yes --> F["Hierarchical (ward): read the dendrogram"]
    E -- No --> D
    A --> H{"Odd shapes or lots of noise / outliers?"}
    H -- Yes --> I["DBSCAN: choose eps and min_samples"]
    D --> J["Check: elbow, silhouette, profile each cluster, name it"]
    F --> J
    G --> J
    I --> J
```

### 1. K-Means

```mermaid
flowchart TD
    A["Choose k = 5"] --> B["Place 5 starting centroids<br/>(k-means++: spread them out)"]
    B --> C["Assign: every customer joins<br/>its nearest centroid"]
    C --> D["Update: move each centroid to the<br/>mean income and score of its customers"]
    D --> E{"Did any customer<br/>change cluster?"}
    E -- Yes --> C
    E -- No --> F["Done: 5 clusters + 5 centroids<br/>WCSS = 32,735 after 3 rounds"]
    F --> G["Repeat from B with n_init = 10 different starts,<br/>keep the run with the lowest WCSS"]
```

### 2. Elbow method

```mermaid
flowchart LR
    A["For k = 1 .. 10"] --> B["Fit K-Means"]
    B --> C["WCSS = sum of squared distances<br/>from each point to its centroid"]
    C --> D["Plot WCSS against k"]
    D --> E["Big drops up to k = 5,<br/>small drops after"]
    E --> F["Pick the bend: k = 5"]
    F --> G["Confirm with silhouette:<br/>0.609 at k = 5 is the highest"]
```

### 3. Hierarchical (agglomerative) clustering

```mermaid
flowchart TD
    A["Start: 200 clusters of 1 customer each"] --> B["Find the two closest clusters<br/>(closeness set by the linkage)"]
    B --> C["Merge them; record the merge height in the dendrogram"]
    C --> D{"Only one cluster left?"}
    D -- No --> B
    D -- Yes --> E["Dendrogram complete"]
    E --> F["Cut across the tallest vertical lines<br/>(between heights 121 and 234)"]
    F --> G["5 clusters"]
```

### 4. Linkage: how is "distance between two clusters" measured?

```mermaid
flowchart TD
    L{"Linkage"} --> W["Ward (default): merge the pair that<br/>increases total WCSS the least<br/>→ compact, round, similar-sized clusters"]
    L --> CO["Complete: distance between the two<br/>FARTHEST points → compact clusters"]
    L --> AV["Average: mean distance over all pairs<br/>→ in between"]
    L --> SI["Single: distance between the two<br/>CLOSEST points → follows chains and odd shapes,<br/>but one bridge point can glue clusters together"]
```

### 5. DBSCAN

```mermaid
flowchart TD
    A["Choose eps (radius) and min_samples"] --> B["For each point: count neighbours within eps"]
    B --> C{"At least min_samples?"}
    C -- Yes --> D["Core point"]
    C -- No --> E{"Within eps of a core point?"}
    E -- Yes --> F["Border point: joins that core point's cluster"]
    E -- No --> G["Noise: label -1"]
    D --> H["Core points within eps of each other<br/>chain into one cluster, any shape"]
    F --> H
    H --> I["Number of clusters comes out of the data:<br/>no k needed"]
```

### 6. Silhouette score for one point

```mermaid
flowchart LR
    P["Point i"] --> A["a = mean distance to the<br/>other points in its own cluster"]
    P --> B["b = mean distance to the points<br/>of the nearest OTHER cluster"]
    A --> S["s = (b − a) / max(a, b)"]
    B --> S
    S --> R["≈ 1: well placed<br/>≈ 0: on a border<br/>< 0: probably in the wrong cluster"]
    R --> M["Average over all points = silhouette score"]
```

## Quiz

1. What is the difference between clustering and classification? Why is there no train/test split in the follow-along?
2. WCSS always gets smaller as k grows. So why not just choose the k with the smallest WCSS?
3. In the mall data the elbow is at k = 5. What other evidence from this part supports 5?
4. Describe the two steps that K-Means repeats. When does it stop?
5. What problem do `init="k-means++"` and `n_init=10` solve? What happened with `init="random", n_init=1` and seed 3?
6. Why did K-Means on the raw wine data score ARI 0.37, but 0.90 after scaling?
7. In a dendrogram, how do you decide how many clusters to keep?
8. What is the difference between single linkage and ward linkage? Why did single linkage fail on the wine data but succeed on the two moons?
9. K-Means calls the rich spenders "cluster 1". After rerunning with a different seed they are "cluster 3". Is something wrong?
10. Why does K-Means cut the two moons in half, and how does DBSCAN avoid that?
11. A point has a silhouette value of −0.2. What does that tell you?
12. The "Careless" segment (low income, big spenders) has an average age of 25. Age was not used for clustering. Why is this still a useful finding?
13. A new customer has income 30k and score 85. How does a fitted K-Means model assign them? Can `AgglomerativeClustering` or `DBSCAN` in scikit-learn do the same?

<details>
<summary>Answers</summary>

1. Classification learns from labelled examples (X and y) to predict a known label. Clustering gets only X and discovers groups. With no y there is nothing to predict and score on a held-out set, so we cluster all the data. (You still split when you later train a model on the clusters, or to check that clusters are stable.)
2. Because more clusters always fit tighter. At k = n every point is alone and WCSS = 0, which is useless. You want the point where adding a cluster stops helping much: the elbow.
3. The silhouette score peaks at k = 5 (0.609); the dendrogram's biggest gap (121 → 234) gives 5 clusters; K-Means and hierarchical agree (ARI 0.933); and the 5 segments each have a clear business meaning. Also, you can see 5 blobs in the scatter plot.
4. Assign: each point joins its nearest centroid. Update: each centroid moves to the mean of its points. It stops when no point changes cluster (or after `max_iter` rounds). Here it took 3 rounds.
5. Bad starting positions. With random starts two centroids can land in the same blob and the algorithm settles in a poor solution (a local minimum). Seed 3 got stuck at WCSS 53,329 instead of 32,735. k-means++ spreads the starts out, and n_init=10 runs ten times and keeps the best.
6. K-Means uses Euclidean distance. Proline varies by hundreds, most other features by less than 3, so on raw data distance is almost entirely proline. Scaling gives every feature the same weight.
7. Look for the tallest vertical lines (the biggest jump in merge height) and draw a horizontal cut through them. The number of vertical lines the cut crosses is the number of clusters. In the mall data the gap between 121 and 234 gives 5.
8. Single linkage measures the distance between the two closest points of two clusters; ward merges the pair that adds the least WCSS. Single follows chains, so it can trace a moon shape point by point, but on the overlapping wine data one chain of in-between points glued nearly everything into one cluster (174 of 178). Ward prefers compact, balanced groups.
9. No. Cluster numbers are just names and are arbitrary. Only which customers end up together matters. This is why ARI ignores names.
10. K-Means puts every point with its nearest centroid, so the border between two clusters is always a straight line halfway between centroids: it can only make round, convex groups. DBSCAN grows clusters through dense neighbourhoods, so a cluster can bend around any shape, and it doesn't need k.
11. The point is on average closer to another cluster than to its own: it is probably in the wrong cluster, or sits between groups.
12. It describes the segment better and helps act on it: young people with low income who spend a lot might respond to different offers (and are a group to treat responsibly). Profiling on extra columns turns clusters into personas.
13. `kmeans.predict([[30, 85]])` measures the distance to each of the 5 centroids and picks the nearest (cluster 2, "Careless"). `AgglomerativeClustering` and `DBSCAN` have no `predict`: they only label the data they were fitted on. To place new points you would refit, or train a classifier (e.g. KNN from Part 3) on the cluster labels.

</details>
