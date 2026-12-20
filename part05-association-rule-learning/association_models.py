"""
Part 5: Association rules on a real dataset (Groceries, 9,835 baskets).

Question: one month of till receipts from a real grocery store. Which products
are bought together more often than chance, and which "rules" are actually
useful for shelf layout or "you might also like" suggestions?

Steps:
  1. Load the baskets, look at basket sizes and the most popular items
  2. One-hot encode (9,835 baskets x 169 items)
  3. How min_support changes the number of itemsets, and how fast
     Apriori, FP-Growth and Eclat are at each setting
  4. Mine rules (min_support = 1%, min_confidence = 30%)
  5. Rank them three ways: by confidence, by lift, by leverage
  6. The whole-milk trap: confidence without lift
  7. A targeted question: what leads to buying yogurt?
  8. Drop redundant rules (a longer rule that is no better than its shorter version)
  9. Plot support vs confidence coloured by lift

Run:  python association_models.py
Data: data/groceries.csv - the "Groceries" dataset (Hahsler, Hornik & Reutterer, 2006,
      shipped with the R package arules), one basket per line, items separated by commas.
      Copy taken from github.com/stedy/Machine-Learning-with-R-datasets.
Makes: groceries_rules.png
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

HERE = Path(__file__).parent
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def show(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def names(itemset):
    return " + ".join(sorted(itemset))


def eclat(df, min_support):
    """Eclat: depth-first search using basket-ID sets (tidsets) and set intersection."""
    n = len(df)
    min_count = min_support * n
    out = {}

    def grow(prefix, candidates):
        for i, (item, tids) in enumerate(candidates):
            itemset = prefix | {item}
            out[frozenset(itemset)] = len(tids) / n
            ext = [(o, tids & ot) for o, ot in candidates[i + 1:]]
            grow(itemset, [(o, t) for o, t in ext if len(t) >= min_count])

    start = [(c, set(df.index[df[c]])) for c in df.columns]
    grow(set(), sorted([(c, t) for c, t in start if len(t) >= min_count]))
    return out


# ---------------------------------------------------------------- 1. Load
show("1. Load the baskets")
with open(HERE / "data" / "groceries.csv") as f:
    # .strip() each item: a few items have a stray trailing space ("cream cheese ")
    transactions = [[item.strip() for item in line.split(",")] for line in f if line.strip()]
sizes = pd.Series([len(b) for b in transactions])
print(f"Baskets: {len(transactions)}")
print(f"Items per basket: median {sizes.median():.0f}, mean {sizes.mean():.2f}, max {sizes.max()}")
print(f"Baskets with only 1 item: {(sizes == 1).sum()} ({(sizes == 1).mean():.1%})")

# ---------------------------------------------------------------- 2. One-hot
show("2. One-hot encode")
te = TransactionEncoder()
df = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)
print("Shape:", df.shape)
print(f"Share of cells that are True: {df.values.mean():.2%}  (very sparse)")
item_support = df.mean().sort_values(ascending=False)
print("\nTop 15 items by support:")
print(item_support.head(15).round(3).to_string())
print(f"\nItems bought in fewer than 1% of baskets: {(item_support < 0.01).sum()} of {len(item_support)}")

# ---------------------------------------------------------------- 3. min_support
show("3. How min_support changes the result (and the speed of each algorithm)")
rows = []
for ms in [0.05, 0.03, 0.02, 0.01, 0.005]:
    t0 = time.perf_counter(); a = apriori(df, min_support=ms, use_colnames=True); ta = time.perf_counter() - t0
    t0 = time.perf_counter(); fp = fpgrowth(df, min_support=ms, use_colnames=True); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); ec = eclat(df, ms); te_ = time.perf_counter() - t0
    assert set(a["itemsets"]) == set(fp["itemsets"]) == set(ec)
    longest = a["itemsets"].apply(len).max()
    rows.append({"min_support": ms, "baskets needed": int(round(ms * len(df))), "itemsets": len(a),
                 "longest": longest, "apriori s": round(ta, 2), "fpgrowth s": round(tf, 2),
                 "eclat s": round(te_, 2)})
print(pd.DataFrame(rows).to_string(index=False))
print("All three algorithms found exactly the same itemsets at every setting.")
print("(Times depend on your computer; what matters is how they grow as min_support drops.)")

# ---------------------------------------------------------------- 4. Rules
show("4. Mine rules: min_support = 0.01, min_confidence = 0.3")
itemsets = fpgrowth(df, min_support=0.01, use_colnames=True)
rules = association_rules(itemsets, metric="confidence", min_threshold=0.3)
rules["rule"] = rules["antecedents"].apply(names) + "  ->  " + rules["consequents"].apply(names)
print(f"{len(itemsets)} frequent itemsets -> {len(rules)} rules")
cols = ["rule", "support", "confidence", "lift", "leverage", "conviction"]

# ---------------------------------------------------------------- 5. Rank
show("5a. Top 10 rules by CONFIDENCE")
print(rules.sort_values("confidence", ascending=False)[cols].head(10).round(3).to_string(index=False))
show("5b. Top 10 rules by LIFT")
print(rules.sort_values("lift", ascending=False)[cols].head(10).round(3).to_string(index=False))
show("5c. Top 10 rules by LEVERAGE (extra baskets explained, weighs in how common the pair is)")
print(rules.sort_values("leverage", ascending=False)[cols].head(10).round(4).to_string(index=False))

# ---------------------------------------------------------------- 6. Whole milk
show("6. The whole-milk trap")
to_milk = rules[rules["consequents"] == frozenset({"whole milk"})]
print(f"support(whole milk) = {df['whole milk'].mean():.3f}")
print(f"Rules ending in whole milk: {len(to_milk)} of {len(rules)} "
      f"({len(to_milk) / len(rules):.0%})")
print(f"Their confidence: mean {to_milk['confidence'].mean():.2f};  lift: mean {to_milk['lift'].mean():.2f}")
weakest = to_milk.sort_values("lift").head(5)
print("Weakest ones (confidence looks fine, lift is close to 1):")
print(weakest[cols].round(3).to_string(index=False))

# ---------------------------------------------------------------- 7. Targeted
show("7. What leads to yogurt? (rules with yogurt on the right, lift > 1.5)")
low = association_rules(fpgrowth(df, min_support=0.005, use_colnames=True),
                        metric="lift", min_threshold=1.5)
low["rule"] = low["antecedents"].apply(names) + "  ->  " + low["consequents"].apply(names)
to_yog = low[low["consequents"] == frozenset({"yogurt"})].sort_values("confidence", ascending=False)
print(f"support(yogurt) = {df['yogurt'].mean():.3f}   (using min_support 0.005 here to see more)")
print(to_yog[cols].head(10).round(3).to_string(index=False))

# ---------------------------------------------------------------- 8. Redundant
show("8. Drop redundant rules")
# A rule A + B -> C is redundant if A -> C (or B -> C) already has at least the same confidence.
conf = {(r.antecedents, r.consequents): r.confidence for r in rules.itertuples()}


def redundant(r):
    if len(r.antecedents) == 1:
        return False
    for item in r.antecedents:
        shorter = r.antecedents - {item}
        if conf.get((shorter, r.consequents), 0) >= r.confidence:
            return True
    return False


rules["redundant"] = [redundant(r) for r in rules.itertuples()]
print(f"Redundant: {rules['redundant'].sum()} of {len(rules)} rules")
for r in rules[rules["redundant"]].itertuples():
    print(f"  {r.rule}  (confidence {r.confidence:.3f})")
lean = rules[~rules["redundant"]].sort_values("lift", ascending=False)
print("Top 10 non-redundant rules with 2+ items on the left, by lift:")
print(lean[lean["antecedents"].apply(len) >= 2][cols].head(10).round(3).to_string(index=False))

# ---------------------------------------------------------------- 9. Plot
show("9. Plot")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
item_support.head(20).sort_values().plot.barh(ax=axes[0], color="tab:blue")
axes[0].axvline(0.01, color="red", ls="--", label="min_support = 0.01")
axes[0].set_xlabel("Support"); axes[0].set_title("20 most common items (9,835 baskets)")
axes[0].legend()
sc = axes[1].scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis",
                     s=40, edgecolor="k", linewidth=0.4)
for r in rules.sort_values("lift", ascending=False).head(4).itertuples():
    axes[1].annotate(r.rule, (r.support, r.confidence), fontsize=7, xytext=(4, 4),
                     textcoords="offset points")
fig.colorbar(sc, ax=axes[1], label="lift")
axes[1].set_xlabel("Support"); axes[1].set_ylabel("Confidence")
axes[1].set_title(f"{len(rules)} rules (min_support 0.01, min_confidence 0.3)")
fig.tight_layout()
fig.savefig(HERE / "groceries_rules.png", dpi=110)
plt.close(fig)
print("Saved groceries_rules.png")
