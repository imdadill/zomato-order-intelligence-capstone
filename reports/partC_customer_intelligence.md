# Part C: Customer segmentation, anomaly detection and recommendation

## 1. K-Means, K = 2 to 7 (standardised features, 10 initialisations, seed 42)

| K | WCSS | Dunn |
|---|---|---|
| 2.0000 | 3587.0425 | 0.1740 |
| 3.0000 | 900.6426 | 0.3342 |
| 4.0000 | 811.7905 | 0.0108 |
| 5.0000 | 741.7513 | 0.0138 |
| 6.0000 | 702.1487 | 0.0282 |
| 7.0000 | 667.2131 | 0.0282 |

Elbow: the sharpest bend in WCSS (largest drop in the rate of decrease) is at K = 3. Dunn index at K = 3 is 0.3342; for the other K values see the table. I choose K = 3 because WCSS stops falling steeply after it and its Dunn index is competitive, i.e. clusters are compact and separated.

## 2. Segment profiles (unscaled means)

| segment | name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|---|
| 0 | Premium late-night spenders | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Offer late-night premium menus and guaranteed delivery slots |
| 1 | Occasional low-spend users | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Run reactivation campaigns with a first-order-back discount |
| 2 | Frequent promo hunters | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Send targeted promo codes and loyalty streak rewards |

PCA explained-variance ratio (fit on the four standardised features):

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed for 95% variance: 3.

Cluster centroids in PCA space:

| segment | PC1 | PC2 |
|---|---|---|
| 0.0000 | 1.4340 | 2.2305 |
| 1.0000 | -1.5106 | 0.0398 |
| 2.0000 | 1.2697 | -1.2700 |

Limitation: PCA is linear and keeps directions of largest variance, which are not necessarily the directions that separate segments. With only four features, the first two components cannot show all structure and each component mixes the original features, which makes it hard to explain to the business.

## 3. Anomaly detection vs anomaly_truth.csv (120 true anomalies)

| method | flagged | TP | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score (|z|>3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation forest sensitivity

| method | flagged | TP | precision | recall | F1 |
|---|---|---|---|---|---|
| IF contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| IF contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| IF contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Deployment: I would deploy **z-score (|z|>3)** (F1 1.000, precision 1.000, recall 1.000) as it has the best F1 in my table. A z-score rule fails when data are strongly skewed or when many extreme values inflate the mean and standard deviation (masking), so true outliers fall under |z|=3. Here skewness of order_value_inr is 10.46 and only ~1% of rows are extreme, so masking is mild; the z-score result in the table shows how far it actually misses.

## 5. Item-based collaborative filtering

Matrix sparsity: 0.9179 (19694 ratings over 3000 users x 80 restaurants).

Hold-out: 20% random (seed 42), 3939 test ratings. Neighbour rule: restaurants the user rated in training with positive cosine similarity to the target, top 10 by similarity (ties by smaller restaurant_id); prediction = user mean + sum(sim x centred rating) / sum(|sim|); no neighbour -> user mean; unseen user -> global training mean.

| predictor | test RMSE |
|---|---|
| Global mean | 1.1759 |
| Item-based CF | 0.9958 |

Item-based RMSE is lower than global-mean RMSE. Reason: with ~92% sparsity each user still rates about 6.6 restaurants, and the user's own mean plus similar-item signal captures taste groups that one global number cannot.

Top-5 recommendations after refit on all ratings (restaurants already rated by the user excluded):

**User 1** (ratings: 7): restaurant 71 (2.4691), restaurant 58 (2.3439), restaurant 56 (2.2886), restaurant 46 (2.2824), restaurant 6 (2.2787)

**User 2** (ratings: 6): restaurant 42 (4.7815), restaurant 68 (4.7236), restaurant 10 (4.6988), restaurant 8 (4.6801), restaurant 59 (4.6446)

**User 3** (ratings: 3): restaurant 1 (4.0000), restaurant 11 (4.0000), restaurant 12 (4.0000), restaurant 13 (4.0000), restaurant 14 (4.0000)

