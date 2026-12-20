"""
Part 5 follow-along: association rules on a small shop's baskets.

This is the finished answer for the step-by-step guide in README.md.
Every "Step N" comment matches a step in the README.

Run:  python sample_association_rules.py
Data: data/store_baskets.csv - 500 made-up baskets, one basket per line,
      items separated by commas (no header, rows have different lengths).
Makes: item_counts.png, rules_scatter.png
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

HERE = Path(__file__).parent
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def names(itemset):
    """frozenset({'pasta', 'tomato sauce'}) -> 'pasta + tomato sauce' (easier to read)."""
    return " + ".join(sorted(itemset))


def show(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------- Step 2
show("Step 2: Load the baskets")
with open(HERE / "data" / "store_baskets.csv") as f:
    transactions = [[item.strip() for item in line.split(",")] for line in f if line.strip()]

print("Number of baskets:", len(transactions))
for basket in transactions[:5]:
    print("  ", basket)
sizes = pd.Series([len(b) for b in transactions])
print(f"Items per basket: min {sizes.min()}, mean {sizes.mean():.1f}, max {sizes.max()}")

# ---------------------------------------------------------------- Step 3
show("Step 3: One-hot encode (one row per basket, one column per item)")
te = TransactionEncoder()
onehot = te.fit(transactions).transform(transactions)
df = pd.DataFrame(onehot, columns=te.columns_)
print("Shape:", df.shape, "(baskets x distinct items)")
print(df.iloc[:5, :8])

# ---------------------------------------------------------------- Step 4
show("Step 4: How often is each item bought? (support of single items)")
item_support = df.mean().sort_values(ascending=False)
print(item_support.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 6))
item_support.sort_values().plot.barh(ax=ax, color="tab:blue")
ax.axvline(0.05, color="red", ls="--", label="min_support = 0.05")
ax.set_xlabel("Support (share of baskets containing the item)")
ax.set_title("How often each item is bought (500 baskets)")
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "item_counts.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- Step 5
show("Step 5: Support, confidence and lift by hand for  pasta -> tomato sauce")
n = len(df)
n_pasta = df["pasta"].sum()
n_sauce = df["tomato sauce"].sum()
n_both = (df["pasta"] & df["tomato sauce"]).sum()
support = n_both / n
confidence = n_both / n_pasta
lift = confidence / (n_sauce / n)
print(f"Baskets with pasta: {n_pasta}, with tomato sauce: {n_sauce}, with both: {n_both}")
print(f"support(pasta, tomato sauce) = {n_both}/{n} = {support:.3f}")
print(f"confidence(pasta -> sauce)   = {n_both}/{n_pasta} = {confidence:.3f}")
print(f"support(sauce) alone         = {n_sauce}/{n} = {n_sauce / n:.3f}")
print(f"lift = confidence / support(sauce) = {lift:.2f}")

# ---------------------------------------------------------------- Step 6
show("Step 6: Apriori written by hand (min_support = 0.05)")
MIN_SUPPORT = 0.05


def support_of(itemset):
    return df[list(itemset)].all(axis=1).mean()


frequent = {}
level = [frozenset([item]) for item in df.columns]
k = 1
while level:
    survivors = [s for s in level if support_of(s) >= MIN_SUPPORT]
    print(f"Size {k}: {len(level):4d} candidates -> {len(survivors):3d} frequent")
    for s in survivors:
        frequent[s] = support_of(s)
    # Join: glue frequent k-sets into (k+1)-sets.
    # Prune: keep a candidate only if ALL its k-subsets are frequent (the Apriori property).
    k += 1
    joined = {a | b for a in survivors for b in survivors if len(a | b) == k}
    level = [c for c in joined
             if all(frozenset(sub) in frequent for sub in combinations(c, k - 1))]
print("Total frequent itemsets:", len(frequent))

# ---------------------------------------------------------------- Step 7
show("Step 7: Apriori with mlxtend")
itemsets = apriori(df, min_support=MIN_SUPPORT, use_colnames=True)
itemsets["length"] = itemsets["itemsets"].apply(len)
print("Frequent itemsets:", len(itemsets), "(hand-written version found", len(frequent), ")")
bigger = itemsets[itemsets["length"] >= 2].sort_values("support", ascending=False)
print(bigger.assign(itemsets=bigger["itemsets"].apply(names)).to_string(index=False))

# ---------------------------------------------------------------- Step 8
show("Step 8: Turn itemsets into rules (min_confidence = 0.3), sort by lift")
rules = association_rules(itemsets, metric="confidence", min_threshold=0.3)
rules = rules.sort_values("lift", ascending=False)
rules["rule"] = rules["antecedents"].apply(names) + "  ->  " + rules["consequents"].apply(names)
cols = ["rule", "support", "confidence", "lift"]
print(f"{len(rules)} rules")
print(rules[cols].round(3).to_string(index=False))

# ---------------------------------------------------------------- Step 9
show("Step 9: Keep the strong, simple rules (lift > 1.5, one item on the right)")
strong = rules[(rules["lift"] > 1.5) & (rules["consequents"].apply(len) == 1)]
print(strong[cols].round(3).to_string(index=False))

# ---------------------------------------------------------------- Step 10
show("Step 10: The popular-item trap: high confidence, lift about 1")
milk_rules = rules[rules["consequents"] == frozenset({"milk"})]
print(milk_rules[cols].round(3).to_string(index=False))
print(f"support(milk) = {df['milk'].mean():.3f}  <- milk is in that share of ALL baskets anyway")

# ---------------------------------------------------------------- Step 11
show("Step 11: Eclat: same itemsets, counted with basket-ID sets")
tidsets = {item: set(df.index[df[item]]) for item in df.columns}   # item -> baskets that contain it
min_count = MIN_SUPPORT * n


def eclat(prefix, candidates, out):
    # candidates: list of (item, tidset) that are already frequent together with prefix
    for i, (item, tids) in enumerate(candidates):
        itemset = prefix | {item}
        out[frozenset(itemset)] = len(tids) / n
        extensions = []
        for other, other_tids in candidates[i + 1:]:
            both = tids & other_tids                 # intersection = baskets with both
            if len(both) >= min_count:
                extensions.append((other, both))
        eclat(itemset, extensions, out)


eclat_sets = {}
start = sorted((it, t) for it, t in tidsets.items() if len(t) >= min_count)
eclat(set(), start, eclat_sets)
print("Eclat frequent itemsets:", len(eclat_sets))
pairs = {s: v for s, v in eclat_sets.items() if len(s) == 2}
for s, v in sorted(pairs.items(), key=lambda kv: -kv[1])[:8]:
    print(f"  {sorted(s)}  support {v:.3f}")
same = all(abs(eclat_sets[s] - frequent[s]) < 1e-12 for s in frequent) and len(eclat_sets) == len(frequent)
print("Same itemsets and supports as Apriori:", same)

# ---------------------------------------------------------------- Step 12
show("Step 12: FP-Growth gives the same answer")
fp = fpgrowth(df, min_support=MIN_SUPPORT, use_colnames=True)
print("FP-Growth frequent itemsets:", len(fp))
print("Same set of itemsets as Apriori:", set(fp["itemsets"]) == set(itemsets["itemsets"]))

# ---------------------------------------------------------------- Step 13
show("Step 13: Plot support vs confidence, coloured by lift")
fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis",
                s=60, edgecolor="k")
for _, r in strong.head(6).iterrows():
    ax.annotate(r["rule"], (r["support"], r["confidence"]), fontsize=7,
                xytext=(4, 4), textcoords="offset points")
fig.colorbar(sc, label="lift")
ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
ax.set_title("Rules found in 500 baskets")
fig.tight_layout()
fig.savefig(HERE / "rules_scatter.png", dpi=110)
plt.close(fig)
print("Saved rules_scatter.png")

# ---------------------------------------------------------------- Step 14
show("Step 14: Recommend: what should we suggest for this basket?")


def recommend(basket, rules, top=3):
    """Rules whose left side is inside the basket and whose single right-side item is not."""
    basket = set(basket)
    hits = rules[rules["antecedents"].apply(lambda a: a <= basket)
                 & rules["consequents"].apply(lambda c: len(c) == 1 and not (c & basket))
                 & (rules["lift"] > 1.2)]
    hits = hits.sort_values(["lift", "confidence"], ascending=False)
    recs = {}
    for _, r in hits.iterrows():
        item = next(iter(r["consequents"]))
        recs.setdefault(item, (round(r["confidence"], 2), round(r["lift"], 2)))
    return list(recs.items())[:top]


for basket in [["pasta"], ["pasta", "tomato sauce"], ["burgers", "milk"], ["tea"], ["apples"]]:
    print(f"  {basket}  ->  {recommend(basket, rules)}")
