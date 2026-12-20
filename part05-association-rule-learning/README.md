# Part 05: Association Rule Learning

Finding **things that happen together**. "People who buy pasta also buy tomato sauce." Like clustering (Part 4) there is no label column: nobody tells the algorithm what to look for. But instead of grouping *rows*, it looks for *items* that turn up in the same row (basket) more often than chance would explain.

| File | What it is |
|---|---|
| [data/store_baskets.csv](data/store_baskets.csv) | 500 made-up baskets from a small shop, one basket per line, items separated by commas (no header, lines have different lengths). Practice data with a few patterns planted in it |
| [sample_association_rules.py](sample_association_rules.py) | Finished answer for the follow-along |
| [sample_output.txt](sample_output.txt) | What the follow-along prints |
| [item_counts.png](item_counts.png), [rules_scatter.png](rules_scatter.png) | Plots the follow-along makes |
| [association_models.py](association_models.py) | Bigger example: a month of real grocery receipts |
| [output.txt](output.txt), [groceries_rules.png](groceries_rules.png) | What the groceries script prints and draws |
| [data/groceries.csv](data/groceries.csv) | 9,835 real baskets, 169 products. The "Groceries" dataset (Hahsler, Hornik & Reutterer 2006, from the R package `arules`), copy from [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets) |

## What is an association rule?

A rule looks like **{A} → {B}**: "if a basket contains A, it probably also contains B". A is the **antecedent** (left side, "if"), B the **consequent** (right side, "then"). Both sides can hold several items: {pasta, tomato sauce} → {parmesan}.

Typical uses: which products to place near each other, "frequently bought together" suggestions, bundles and promotions, which symptoms or diagnoses appear together, which web pages are visited in the same session.

### The three numbers, worked by hand

Five tiny baskets:

| Basket | Items |
|---|---|
| 1 | bread, milk |
| 2 | bread, nappies, beer, eggs |
| 3 | milk, nappies, beer, cola |
| 4 | bread, milk, nappies, beer |
| 5 | bread, milk, nappies, cola |

Rule: **{nappies} → {beer}**

| Measure | Question it answers | Formula | Here |
|---|---|---|---|
| **Support** | How common is the pair? | baskets with A **and** B / all baskets | 3 / 5 = **0.60** |
| **Confidence** | When A is in the basket, how often is B too? | baskets with A and B / baskets with A | 3 / 4 = **0.75** |
| **Lift** | How much more likely is B *because of* A, compared with B on its own? | confidence / support(B) | 0.75 / 0.60 = **1.25** |

**Lift is the one to trust.** Lift = 1: A tells you nothing about B (independent). Lift > 1: they go together. Lift < 1: buying A makes B *less* likely. Confidence alone can fool you: if 90% of all baskets contain milk, *every* rule "X → milk" has about 90% confidence, even when X has nothing to do with milk.

Two more you'll see in the output:

| Measure | Meaning |
|---|---|
| **Leverage** | support(A and B) − support(A) × support(B). How many *extra* baskets (as a share) contain the pair compared with chance. Favours rules that are both strong and common |
| **Conviction** | (1 − support(B)) / (1 − confidence). How often the rule would be wrong if A and B were independent, compared with how often it really is wrong. 1 = independent, bigger = stronger, ∞ = never wrong |

### Support is symmetric, confidence is not

support({pasta, sauce}) is the same number whichever side each item is on, and so is lift. Confidence is not: pasta → sauce = 0.75 but sauce → pasta = 0.88 in our shop, because there are more pasta baskets than sauce baskets.

## The methods in one table

All three find the same thing: every **frequent itemset** (set of items whose support ≥ `min_support`). Rules are then made from those itemsets. They only differ in how they count.

| Method | How it counts | Speed | Notes |
|---|---|---|---|
| **Apriori** | Level by level: frequent 1-item sets → build 2-item candidates → count → 3-item candidates → ... Uses the *Apriori property* to throw away candidates early | Slowest on big data: rescans the data at each level, can make many candidates | The classic. Easy to understand. `mlxtend.frequent_patterns.apriori` (the course uses the `apyori` package, same idea) |
| **Eclat** | Flip the table: for each item store the **set of basket IDs** that contain it. Support of {A, B} = size of (baskets of A ∩ baskets of B). Goes depth-first | Fast, no rescanning; memory for the ID sets | Gives support only, so in the course it is used to rank *pairs* by support. We write it ourselves (20 lines) |
| **FP-Growth** (bonus) | Squeeze all baskets into one prefix tree (FP-tree), then mine the tree without making candidates | Usually fastest on big, dense data | `mlxtend.frequent_patterns.fpgrowth`. Same results as Apriori |

**The Apriori property:** if an itemset is rare, every bigger set that contains it is rare too. (A basket can't contain {pasta, sauce, parmesan} without containing {pasta, sauce}.) So once {baby wipes} fails the support test, no candidate containing baby wipes is ever counted.

## Build it yourself, step by step

Same workflow as Parts 1 to 4: one step at a time, check, continue.

### Step 0: Set up

```bash
git clone https://github.com/krishlive247/ML-Course.git
cd ML-Course/part05-association-rule-learning
pip install -r requirements.txt
```

`requirements.txt` adds **mlxtend** (a small library with Apriori, FP-Growth and rule mining on pandas). Create `my_association_rules.ipynb` (one cell per step) or `my_association_rules.py` in this folder.

### Step 1: Import the libraries

```python
from itertools import combinations

import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

pd.set_option("display.width", 140)
```

✅ Check: no error. If `mlxtend` is missing: `pip install mlxtend`.

### Step 2: Load the baskets

The file has no header and each line has a different number of items, so `pd.read_csv` is the wrong tool (it expects a table). Read it as plain text:

```python
with open("data/store_baskets.csv") as f:
    transactions = [[item.strip() for item in line.split(",")] for line in f if line.strip()]

print(len(transactions))
print(transactions[:5])
```

✅ Check: `500`, and the first basket is `['bread', 'eggs', 'burgers', 'burger buns', 'ketchup']`. `transactions` is a **list of lists**: that is the natural shape of basket data.

### Step 3: One-hot encode

Most tools want a table: one row per basket, one True/False column per item.

```python
te = TransactionEncoder()
onehot = te.fit(transactions).transform(transactions)
df = pd.DataFrame(onehot, columns=te.columns_)
print(df.shape)
print(df.iloc[:5, :8])
```

✅ Check: `(500, 36)`: 500 baskets, 36 different products. Row 0 has True under bread, burger buns and burgers.

### Step 4: How often is each item bought?

The mean of a True/False column is the share of True, which is exactly the **support** of that item.

```python
item_support = df.mean().sort_values(ascending=False)
print(item_support.round(3))

item_support.sort_values().plot.barh(figsize=(9, 6))
plt.axvline(0.05, color="red", ls="--", label="min_support = 0.05")
plt.xlabel("Support"); plt.legend(); plt.show()
```

✅ Check: milk is top at 0.424 (in 42% of baskets), baby wipes is last at 0.034 (under the red line).

### Step 5: Support, confidence and lift by hand

Before using a library, compute the three numbers for one rule yourself.

```python
n = len(df)
n_pasta = df["pasta"].sum()
n_sauce = df["tomato sauce"].sum()
n_both = (df["pasta"] & df["tomato sauce"]).sum()

support = n_both / n
confidence = n_both / n_pasta
lift = confidence / (n_sauce / n)
print(n_pasta, n_sauce, n_both)
print(round(support, 3), round(confidence, 3), round(lift, 2))
```

✅ Check: `111 94 83` and `0.166 0.748 3.98`. Three out of four pasta buyers take sauce, and a pasta buyer is about **4 times** as likely to buy sauce as a random shopper.

### Step 6: Write Apriori yourself

This is the whole algorithm. Read the comments, then run it.

```python
MIN_SUPPORT = 0.05

def support_of(itemset):
    return df[list(itemset)].all(axis=1).mean()      # share of baskets with ALL these items

frequent = {}
level = [frozenset([item]) for item in df.columns]  # size-1 candidates
k = 1
while level:
    survivors = [s for s in level if support_of(s) >= MIN_SUPPORT]
    print(f"Size {k}: {len(level)} candidates -> {len(survivors)} frequent")
    for s in survivors:
        frequent[s] = support_of(s)
    k += 1
    # Join: glue two frequent sets into a set one item bigger
    joined = {a | b for a in survivors for b in survivors if len(a | b) == k}
    # Prune: keep it only if every smaller subset was frequent (the Apriori property)
    level = [c for c in joined
             if all(frozenset(sub) in frequent for sub in combinations(c, k - 1))]

print(len(frequent))
```

✅ Check:

```
Size 1: 36 candidates -> 35 frequent
Size 2: 595 candidates -> 35 frequent
Size 3: 37 candidates -> 3 frequent
73
```

Notice the pruning: 35 frequent pairs could be glued into hundreds of triples, but only 37 have *all three* of their pairs frequent, so only those are counted. A `frozenset` is a set that can't change, so it can be a dictionary key.

### Step 7: Apriori with mlxtend

```python
itemsets = apriori(df, min_support=0.05, use_colnames=True)
itemsets["length"] = itemsets["itemsets"].apply(len)
print(len(itemsets))
print(itemsets[itemsets["length"] >= 2].sort_values("support", ascending=False).head(10))
```

✅ Check: 73 itemsets, same as yours. Top pair: {pasta, tomato sauce} with support 0.166. Without `use_colnames=True` you'd see column numbers instead of item names.

### Step 8: Turn itemsets into rules

Every frequent itemset can be split into "left side → right side" in several ways. Keep the splits with enough confidence, then sort by lift.

```python
rules = association_rules(itemsets, metric="confidence", min_threshold=0.3)

def names(s):
    return " + ".join(sorted(s))

rules["rule"] = rules["antecedents"].apply(names) + "  ->  " + rules["consequents"].apply(names)
rules = rules.sort_values("lift", ascending=False)
print(len(rules))
print(rules[["rule", "support", "confidence", "lift"]].round(3).to_string(index=False))
```

✅ Check: 44 rules. Top: `burgers -> burger buns` (lift 6.46) and its mirror `burger buns -> burgers`. Same support and lift, different confidence (0.79 vs 0.85).

### Step 9: Keep the strong, simple rules

```python
strong = rules[(rules["lift"] > 1.5) & (rules["consequents"].apply(len) == 1)]
print(strong[["rule", "support", "confidence", "lift"]].round(3).to_string(index=False))
```

✅ Check: 24 rules. You should find every pattern that was planted in the data: burgers + buns (+ ketchup), pasta + sauce (+ parmesan), tea + biscuits, chips + salsa, coffee + sugar. Also look at `parmesan + tomato sauce -> pasta`: confidence **1.000**, every single one of those baskets had pasta.

Nappies + baby wipes are planted too, but baby wipes (support 0.034) fell below `min_support` in step 4, so no rule can contain them. Try `min_support=0.03` and the rule `nappies -> baby wipes` appears with lift 17.9.

### Step 10: The popular-item trap

```python
milk_rules = rules[rules["consequents"] == frozenset({"milk"})]
print(milk_rules[["rule", "support", "confidence", "lift"]].round(3).to_string(index=False))
print(df["milk"].mean())
```

✅ Check: 11 rules end in milk with confidence 0.40 to 0.49, which sounds decent. But milk is in 42% of *all* baskets, so the lifts are all between 0.94 and 1.16: knowing the left side tells you almost nothing. `pasta -> milk` has lift 0.94, slightly *below* chance. Always read lift next to confidence.

### Step 11: Eclat, written yourself

Flip the data around: for each item, store the set of basket numbers that contain it. Then support of a pair = size of the intersection.

```python
n = len(df)
tidsets = {item: set(df.index[df[item]]) for item in df.columns}
print(len(tidsets["pasta"]), len(tidsets["tomato sauce"]),
      len(tidsets["pasta"] & tidsets["tomato sauce"]))       # 111 94 83, same as step 5

min_count = 0.05 * n

def eclat(prefix, candidates, out):
    for i, (item, tids) in enumerate(candidates):
        itemset = prefix | {item}
        out[frozenset(itemset)] = len(tids) / n
        extensions = []
        for other, other_tids in candidates[i + 1:]:
            both = tids & other_tids          # baskets that contain the itemset AND other
            if len(both) >= min_count:
                extensions.append((other, both))
        eclat(itemset, extensions, out)       # go deeper (depth-first)

eclat_sets = {}
start = sorted((it, t) for it, t in tidsets.items() if len(t) >= min_count)
eclat(set(), start, eclat_sets)
print(len(eclat_sets))

pairs = sorted(((s, v) for s, v in eclat_sets.items() if len(s) == 2), key=lambda kv: -kv[1])
for s, v in pairs[:8]:
    print(sorted(s), round(v, 3))
```

✅ Check: 73 itemsets again, and the top pairs by support are pasta + tomato sauce (0.166), bread + milk (0.116), bananas + milk (0.114). Eclat never rescans the baskets: once the ID sets are built, everything is set intersection.

Notice the Eclat ranking is by **support** only. bread + milk is second, but step 10 showed it is just two popular items (lift 1.00). That is why Eclat is used as a quick "most common pairs" view and Apriori-style rules with lift for real decisions.

### Step 12: FP-Growth gives the same answer

```python
fp = fpgrowth(df, min_support=0.05, use_colnames=True)
print(len(fp), set(fp["itemsets"]) == set(itemsets["itemsets"]))
```

✅ Check: `73 True`. Same itemsets, different (usually faster) counting. You can pass `fp` to `association_rules` exactly like `itemsets`.

### Step 13: Plot the rules

```python
sc = plt.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", edgecolor="k")
plt.colorbar(sc, label="lift")
plt.xlabel("Support"); plt.ylabel("Confidence"); plt.show()
```

✅ Check: a cluster of dark (lift ≈ 1) points at the bottom, those are the milk rules. The bright points are the planted patterns. Good rules are bright; where they sit on the chart tells you how common (x) and how reliable (y) they are.

### Step 14: Use the rules: recommend for a basket

```python
def recommend(basket, rules, top=3):
    basket = set(basket)
    hits = rules[rules["antecedents"].apply(lambda a: a <= basket)        # left side is in the basket
                 & rules["consequents"].apply(lambda c: len(c) == 1 and not (c & basket))
                 & (rules["lift"] > 1.2)]
    hits = hits.sort_values(["lift", "confidence"], ascending=False)
    recs = {}
    for _, r in hits.iterrows():
        item = next(iter(r["consequents"]))
        recs.setdefault(item, (round(r["confidence"], 2), round(r["lift"], 2)))
    return list(recs.items())[:top]

for basket in [["pasta"], ["pasta", "tomato sauce"], ["burgers", "milk"], ["tea"], ["apples"]]:
    print(basket, "->", recommend(basket, rules))
```

✅ Check:

```
['pasta'] -> [('tomato sauce', (0.75, 3.98)), ('parmesan', (0.43, 3.93))]
['pasta', 'tomato sauce'] -> [('parmesan', (0.57, 5.15)), ('eggs', (0.3, 1.22))]
['burgers', 'milk'] -> [('burger buns', (0.79, 6.46)), ('ketchup', (0.41, 6.02))]
['tea'] -> [('biscuits', (0.55, 4.67))]
['apples'] -> []
```

Apples has no rules: it was filler with no pattern, which is the right answer. This is a tiny "frequently bought together" engine.

### Try this

1. Change `min_support` to 0.03, then 0.01. How many itemsets and rules do you get? Which new rules appear, and are they useful?
2. Use `metric="lift", min_threshold=2` in `association_rules` instead of confidence. What changes?
3. Find the rule `milk + pasta -> tomato sauce` (lift 4.47). Is milk doing any work in it? Compare with `pasta -> tomato sauce`.

## Bigger example: a month of real grocery receipts

`association_models.py` runs everything on 9,835 real baskets with 169 products (see [output.txt](output.txt)).

![groceries](groceries_rules.png)

What it shows:

1. **Real data is sparse.** The median basket has 3 items, 22% of baskets have only one, and only 2.6% of the one-hot table is True. Half the products (84 of 169) are in fewer than 1% of baskets.
2. **min_support controls everything.** At 5% there are only 31 itemsets (all pairs or single items, mostly with whole milk). At 1%: 333. At 0.5%: 1,001. Each step down multiplies the number of itemsets by 2 to 3. Apriori, FP-Growth and Eclat found *exactly* the same itemsets at every level; only the time differs, and FP-Growth and Eclat grow more slowly than Apriori as the threshold drops.
3. **The rules (1% support, 30% confidence): 125 of them.** The best by lift: `citrus fruit + other vegetables -> root vegetables` (lift 3.30), `beef -> root vegetables` (3.04, people cooking a stew), `curd + whole milk -> yogurt` (2.76). The fresh-produce shopper and the dairy shopper are the two big patterns.
4. **Each ranking tells a different story.** By confidence the top is `citrus fruit + root vegetables -> other vegetables` (0.59). By leverage it's `root vegetables -> other vegetables`: not the strongest, but common enough to affect the most baskets.
5. **The whole-milk trap, for real.** Whole milk is in 26% of baskets, and 66 of the 125 rules (53%) end in whole milk. Some, like `rolls/buns -> whole milk` (lift 1.21), only say "milk is popular".
6. **Targeted questions.** Filtering for rules that end in yogurt: `curd + tropical fruit -> yogurt` has confidence 0.52 and lift 3.69. A shop could put yogurt near the fruit.
7. **Redundant rules.** `soda + yogurt -> whole milk` (0.383) adds nothing over `yogurt -> whole milk` (0.402): adding soda lowers the confidence. Dropping such rules keeps the list short.

## Choosing min_support and min_confidence

There is no right answer; it depends on how much data and what decision.

- Think in **baskets**, not percentages: "the pair must appear at least ~3 times a day". With 7 days of data and 3 a day: 21 baskets. With 9,835 baskets, 1% means 98 baskets.
- Too high: you only see obvious pairs of best-sellers. Too low: thousands of rules, many from chance, and it's slow.
- Start with a confidence of about 20 to 30%, then sort by lift and read the top 10 to 20 rules. If they make sense and are actionable, you're done.
- The course uses min_support = 0.003 (3 a day × 7 days / 7,501 baskets), min_confidence = 0.2, min_lift = 3 and `max_length = 2` (only one item on each side).

## Method diagrams

### Which method should I use?

```mermaid
flowchart TD
    A["Basket data: which items appear together?"] --> B{"What do you need?"}
    B -- "Rules with confidence and lift<br/>(if A then B)" --> C{"How big is the data?"}
    C -- "Small or medium" --> D["Apriori<br/>(easy to explain)"]
    C -- "Large or many items" --> E["FP-Growth<br/>(same result, faster)"]
    B -- "Just the most common pairs / sets<br/>(support only)" --> F["Eclat"]
    D --> G["association_rules():<br/>filter by confidence, sort by lift"]
    E --> G
    F --> H["Rank sets by support<br/>(check lift before acting)"]
```

### 1. Support, confidence and lift for A → B

```mermaid
flowchart LR
    N["N baskets"] --> SA["support(A) = baskets with A / N"]
    N --> SB["support(B) = baskets with B / N"]
    N --> SAB["support(A,B) = baskets with A and B / N"]
    SAB --> C["confidence(A→B) = support(A,B) / support(A)"]
    SA --> C
    C --> L["lift = confidence / support(B)"]
    SB --> L
    L --> R["= 1: independent<br/>&gt; 1: go together<br/>&lt; 1: avoid each other"]
```

### 2. Apriori

```mermaid
flowchart TD
    A["Set min_support"] --> B["Count every single item<br/>keep items with support ≥ min_support"]
    B --> C["Join: combine frequent k-itemsets<br/>into (k+1)-item candidates"]
    C --> D["Prune: drop a candidate if any of its<br/>k-item subsets is not frequent<br/>(Apriori property)"]
    D --> E["Scan the baskets: count support<br/>of the remaining candidates"]
    E --> F["Keep candidates with support ≥ min_support"]
    F --> G{"Any frequent itemsets<br/>at this size?"}
    G -- Yes --> C
    G -- No --> H["All frequent itemsets found"]
    H --> I["Generate rules: split each itemset into<br/>left → right, keep confidence ≥ min_confidence"]
    I --> J["Sort by lift"]
```

### 3. Eclat

```mermaid
flowchart TD
    A["Flip the data: for each item,<br/>the SET of basket IDs that contain it (tidset)"] --> B["Keep items whose tidset has<br/>≥ min_support × N baskets"]
    B --> C["Pick an itemset, e.g. {pasta}"]
    C --> D["Extend with each later item:<br/>tidset(pasta) ∩ tidset(sauce)"]
    D --> E{"Intersection big enough?"}
    E -- Yes --> F["{pasta, sauce} is frequent<br/>support = size / N"]
    F --> G["Go deeper with this smaller set<br/>(depth-first): ∩ tidset(parmesan) ..."]
    G --> D
    E -- No --> H["Stop this branch"]
    H --> I["Rank itemsets by support"]
```

### 4. FP-Growth

```mermaid
flowchart TD
    A["Count items once; drop rare items"] --> B["Sort the items in each basket<br/>from most to least common"]
    B --> C["Insert every basket into one prefix tree (FP-tree):<br/>shared beginnings share a path, nodes keep counts"]
    C --> D["For each item, from the rarest up:<br/>collect the tree paths that end in it"]
    D --> E["Build a small conditional tree<br/>from those paths"]
    E --> F["Mine it recursively for frequent sets<br/>that end in this item"]
    F --> G["Same frequent itemsets as Apriori,<br/>without generating candidates"]
```

### 5. From itemsets to rules

```mermaid
flowchart LR
    I["Frequent itemset<br/>{pasta, sauce, parmesan}"] --> S1["pasta + sauce → parmesan"]
    I --> S2["pasta + parmesan → sauce"]
    I --> S3["sauce + parmesan → pasta"]
    I --> S4["pasta → sauce + parmesan"]
    I --> S5["... every split"]
    S1 --> F{"confidence ≥ min_confidence?"}
    S2 --> F
    S3 --> F
    S4 --> F
    S5 --> F
    F -- Yes --> K["Keep, then sort by lift"]
    F -- No --> X["Drop"]
```

## Quiz

1. In your own words, what do support, confidence and lift each measure? Which one is symmetric (same for A → B and B → A)?
2. In the 5-basket table, compute support, confidence and lift for {bread} → {milk}. What does the lift tell you?
3. Rule X → milk has confidence 0.45. Why might that be a useless rule? What number would you check?
4. What is the Apriori property, and how does it save work? Use step 6 to explain why only 37 triples were counted.
5. What does `min_support` control? What happens if you set it too high, and too low?
6. Why can't `pd.read_csv` load the basket file directly, and what shape is the data in before and after `TransactionEncoder`?
7. How does Eclat compute the support of {pasta, tomato sauce}? Why doesn't it need to rescan all the baskets?
8. Eclat ranks bread + milk as the 2nd most common pair in the shop. Is it a good pair to promote together? Why or why not?
9. Apriori, FP-Growth and Eclat found exactly the same 73 itemsets. So why have three algorithms?
10. `parmesan + tomato sauce -> pasta` has confidence 1.0 but `pasta -> parmesan + tomato sauce` only 0.42. Both have the same support and lift. Explain.
11. Why did nappies → baby wipes not appear in the rules, even though it was planted in the data with a very strong link?
12. In the groceries data, `soda + yogurt -> whole milk` was marked redundant. What does that mean?
13. A rule has lift 0.6. What does that say, and could it ever be useful?
14. An association rule says beef → root vegetables. Does buying beef *cause* people to buy root vegetables?

<details>
<summary>Answers</summary>

1. Support: how often the items appear together in all baskets. Confidence: of the baskets with A, the share that also have B (how reliable the rule is). Lift: confidence divided by B's normal rate, how much A raises the chance of B. Support and lift are symmetric; confidence is not.
2. Bread is in baskets 1, 2, 4, 5 (4 baskets); milk in 1, 3, 4, 5 (4); both in 1, 4, 5 (3). Support = 3/5 = 0.6, confidence = 3/4 = 0.75, support(milk) = 0.8, lift = 0.75/0.8 = 0.94. Lift below 1: bread buyers are very slightly *less* likely than average to buy milk; there is no real link.
3. If milk is in, say, 42% of all baskets, any rule ending in milk will have confidence around 0.42 regardless of X. Check lift: if it is close to 1, X adds nothing (step 10: every milk rule had lift 0.94 to 1.16).
4. If an itemset is not frequent, no bigger set containing it can be frequent, because every basket with the bigger set also has the smaller one. So Apriori only builds candidates whose every subset was already frequent. Of all the triples you could glue from 35 frequent pairs, only 37 had all three of their pairs frequent; the rest were skipped without counting.
5. The minimum share of baskets an itemset must appear in to be kept. Too high: only a few obvious best-seller pairs (groceries at 5%: 31 itemsets, nearly all with whole milk). Too low: thousands of itemsets, many due to chance, and much slower (0.5%: 1,001).
6. Each line has a different number of items and there is no header, so it isn't a rectangular table. It starts as a list of lists (one list of items per basket); `TransactionEncoder` turns it into a True/False table, one row per basket and one column per item (500 × 36).
7. It stores for each item the set of basket IDs containing it, then intersects: |baskets(pasta) ∩ baskets(sauce)| = 83, so support = 83 / 500. The ID sets already hold everything needed; bigger sets are found by intersecting smaller ID sets.
8. No. Its support is high only because both items are popular. Its lift is 1.00 (step 10): buying bread doesn't change the chance of buying milk. Promoting them together wouldn't change what people buy.
9. They count in different ways. Apriori is simple but rescans the data and generates candidates level by level. Eclat uses fast set intersections but needs memory for the ID sets. FP-Growth compresses the data into a tree and avoids candidates, so it's usually fastest on big data. Same answer, different speed and memory.
10. Same itemset, so same support, and lift is symmetric. Confidence divides by the support of the left side: there are 47 baskets with parmesan + sauce, and all 47 have pasta (1.0), but 111 baskets have pasta and only 47 of those have the other two (0.42).
11. Baby wipes had support 0.034, below `min_support = 0.05`, so the item was dropped in the first round and never used in any candidate. A strong rule about a rare item is invisible unless you lower min_support. That is the main weakness of support-based mining.
12. The shorter rule `yogurt -> whole milk` already has a higher confidence (0.402 vs 0.383). Adding soda to the left side doesn't make the rule more reliable, so the longer rule is extra noise.
13. Buying A makes B less likely than average (they are substitutes or serve different shoppers, e.g. two brands of the same thing). Useful: don't bundle them, or it can reveal competing products.
14. No. Association is not causation. The rule only says they appear together more than chance. Here a hidden reason (cooking a stew or roast) explains both. To claim cause you'd need an experiment.

</details>
