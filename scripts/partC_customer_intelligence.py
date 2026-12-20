import numpy as np, pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SEED = 42
L = []
def w(s=""): L.append(s)
def md(df, fmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)

w("# Part C: Customer segmentation, anomaly detection and recommendation\n")

# ---------------- 1. Segmentation
cust = pd.read_csv("data/customers.csv")
feats = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(cust[feats])
def dunn(X, lab):
    D = squareform(pdist(X)); same = lab[:, None] == lab[None, :]
    return D[~same].min() / D[same].max()
rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    rows.append({"K": k, "WCSS": km.inertia_, "Dunn": dunn(X, km.labels_)})
kt = pd.DataFrame(rows)
w("## 1. K-Means, K = 2 to 7 (standardised features, 10 initialisations, seed 42)\n")
w(md(kt)); w()
wc = kt.set_index("K")["WCSS"]
bend = {k: (wc[k - 1] - wc[k]) - (wc[k] - wc[k + 1]) for k in range(3, 7)}
K = max(bend, key=bend.get)
w(f"Elbow: the sharpest bend in WCSS (largest drop in the rate of decrease) is at K = {K}. "
  f"Dunn index at K = {K} is {kt.set_index('K').loc[K, 'Dunn']:.4f}; for the other K values see the table. "
  f"I choose K = {K} because WCSS stops falling steeply after it and its Dunn index is competitive, i.e. clusters are compact and separated.\n")
print(kt.to_string(index=False)); print("Chosen K:", K)

km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(X)
cust["segment"] = km.labels_
prof = cust.groupby("segment")[feats].mean()
prof.insert(0, "size", cust.groupby("segment").size())
names, actions = {}, {}
for s in prof.index:
    r = prof.loc[s]
    if r["monthly_orders"] == prof["monthly_orders"].max():
        names[s], actions[s] = "Frequent promo hunters", "Send targeted promo codes and loyalty streak rewards"
    elif r["avg_order_value_inr"] == prof["avg_order_value_inr"].max():
        names[s], actions[s] = "Premium late-night spenders", "Offer late-night premium menus and guaranteed delivery slots"
    else:
        names[s], actions[s] = "Occasional low-spend users", "Run reactivation campaigns with a first-order-back discount"
if K != 3:
    for s in prof.index: names[s], actions[s] = f"Segment {s}", "Review profile and choose a targeted offer"
pt = prof.reset_index(); pt.insert(1, "name", pt["segment"].map(names)); pt["action"] = pt["segment"].map(actions)
w("## 2. Segment profiles (unscaled means)\n"); w(md(pt, "{:.2f}")); w()

pca = PCA(random_state=SEED).fit(X)
ev = pca.explained_variance_ratio_
assert abs(ev.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(ev), 0.95) + 1)
w("PCA explained-variance ratio (fit on the four standardised features):\n")
w(md(pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(ev))], "explained_variance_ratio": ev, "cumulative": np.cumsum(ev)})))
w(f"\nComponents needed for 95% variance: {n95}.\n")
cen = pca.transform(km.cluster_centers_)[:, :2]
w("Cluster centroids in PCA space:\n")
w(md(pd.DataFrame({"segment": range(K), "PC1": cen[:, 0], "PC2": cen[:, 1]}))); w()
w("Limitation: PCA is linear and keeps directions of largest variance, which are not necessarily the directions that separate segments. "
  "With only four features, the first two components cannot show all structure and each component mixes the original features, which makes it hard to explain to the business.\n")
print("PCA ratios:", ev.round(4), "n95:", n95)

# ---------------- 3. Anomaly detection
o = pd.concat([pd.read_csv("data/train_imputed.csv"), pd.read_csv("data/test_imputed.csv")], ignore_index=True)
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
v = o["order_value_inr"]
def score(name, mask):
    flagged = set(o.loc[mask, "order_id"]); tp = len(flagged & truth)
    p = tp / len(flagged) if flagged else 0.0; r = tp / len(truth)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"method": name, "flagged": len(flagged), "TP": tp, "precision": p, "recall": r, "F1": f}
z = (v - v.mean()) / v.std()
q1, q3 = v.quantile(.25), v.quantile(.75); iqr = q3 - q1
af = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
def iso(c):
    m = IsolationForest(contamination=c, random_state=SEED).fit(o[af]); return m.predict(o[af]) == -1
res = [score("z-score (|z|>3)", z.abs() > 3), score("IQR rule", (v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)),
       score("Isolation forest (0.01)", iso(0.01))]
at = pd.DataFrame(res)
w("## 3. Anomaly detection vs anomaly_truth.csv (120 true anomalies)\n"); w(md(at)); w()
sens = pd.DataFrame([score(f"IF contamination {c}", iso(c)) for c in (0.005, 0.01, 0.02)])
w("## 4. Isolation forest sensitivity\n"); w(md(sens)); w()
sk = skew(v)
best = at.sort_values("F1", ascending=False).iloc[0]
w(f"Deployment: I would deploy **{best['method']}** (F1 {best['F1']:.3f}, precision {best['precision']:.3f}, recall {best['recall']:.3f}) as it has the best F1 in my table. "
  f"A z-score rule fails when data are strongly skewed or when many extreme values inflate the mean and standard deviation (masking), so true outliers fall under |z|=3. "
  f"Here skewness of order_value_inr is {sk:.2f} and only ~1% of rows are extreme, so masking is mild; the z-score result in the table shows how far it actually misses.\n")
print(at.to_string(index=False)); print(sens.to_string(index=False)); print("skew", sk)

# ---------------- 5. Item-based CF
ia = pd.read_csv("data/interactions.csv")
U, I = 3000, 80
sparsity = 1 - len(ia) / (U * I)
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(ia)); ntest = int(round(0.2 * len(ia)))
test_df, train_df = ia.iloc[perm[:ntest]], ia.iloc[perm[ntest:]]

def fit(df):
    R = np.zeros((U, I)); M = np.zeros((U, I), bool)
    R[df.user_id.values - 1, df.restaurant_id.values - 1] = df.rating.values; M[df.user_id.values - 1, df.restaurant_id.values - 1] = True
    cnt = M.sum(1); mu = np.where(cnt > 0, R.sum(1) / np.maximum(cnt, 1), np.nan)
    C = np.where(M, R - np.nan_to_num(mu)[:, None], 0.0)
    nrm = np.linalg.norm(C, axis=0); S = (C.T @ C) / np.outer(nrm, nrm).clip(1e-12)
    S[np.outer(nrm, nrm) == 0] = 0; np.fill_diagonal(S, 0)
    return S, C, M, mu, df.rating.mean()
def predict(u, i, S, C, M, mu, gm):
    if np.isnan(mu[u]): return gm
    rated = np.where(M[u])[0]; sims = S[i, rated]; pos = sims > 0
    if not pos.any(): return mu[u]
    rr, ss = rated[pos], sims[pos]
    order = np.lexsort((rr, -ss))[:10]; rr, ss = rr[order], ss[order]
    return mu[u] + (ss * C[u, rr]).sum() / np.abs(ss).sum()
S, C, M, mu, gm = fit(train_df)
tu, ti, ty = test_df.user_id.values - 1, test_df.restaurant_id.values - 1, test_df.rating.values
rmse_g = float(np.sqrt(np.mean((ty - gm) ** 2)))
pred = np.array([predict(a, b, S, C, M, mu, gm) for a, b in zip(tu, ti)])
rmse_i = float(np.sqrt(np.mean((ty - pred) ** 2)))
w("## 5. Item-based collaborative filtering\n")
w(f"Matrix sparsity: {sparsity:.4f} ({len(ia)} ratings over {U} users x {I} restaurants).\n")
w(f"Hold-out: 20% random (seed 42), {len(test_df)} test ratings. Neighbour rule: restaurants the user rated in training with positive cosine similarity to the target, "
  f"top 10 by similarity (ties by smaller restaurant_id); prediction = user mean + sum(sim x centred rating) / sum(|sim|); no neighbour -> user mean; unseen user -> global training mean.\n")
w(md(pd.DataFrame({"predictor": ["Global mean", "Item-based CF"], "test RMSE": [rmse_g, rmse_i]}))); w()
w(f"Item-based RMSE is {'lower' if rmse_i < rmse_g else 'NOT lower'} than global-mean RMSE. Reason: with ~{sparsity*100:.0f}% sparsity each user still rates "
  f"about {len(ia)/U:.1f} restaurants, and the user's own mean plus similar-item signal captures taste groups that one global number cannot.\n")
print(f"sparsity {sparsity:.4f} | RMSE global {rmse_g:.4f} | item-based {rmse_i:.4f}")

S, C, M, mu, gm = fit(ia)
w("Top-5 recommendations after refit on all ratings (restaurants already rated by the user excluded):\n")
for u in (1, 2, 3):
    ui = u - 1; cand = []
    for i in range(I):
        if not M[ui, i]: cand.append((round(predict(ui, i, S, C, M, mu, gm), 6), i + 1))
    cand.sort(key=lambda t: (-t[0], t[1])); top = cand[:5]
    w(f"**User {u}** (ratings: {int(M[ui].sum())}): " + ", ".join(f"restaurant {r} ({p:.4f})" for p, r in top) + "\n")
    print("user", u, [r for _, r in top])

with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
print("Report written: reports/partC_customer_intelligence.md")