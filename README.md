# Order Intelligence System (synthetic Zomato-style capstone)

One repository, five Parts (A to E). All data is synthetic, produced by `data/generate_data.py` (seed 2026). Scripts use seed 42.
Python stack used: see `requirements.txt` (pinned). Run every command from the repository root with `PYTHONPATH=.`.

## Reproduction commands (in order)

| # | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | writes 8 data files; prints 12,400 raw order rows, 400 duplicates, cancel rate 0.0653 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | all assertions pass; cleaned rows 11,960; train 9,568 / test 2,392; writes `reports/partA_data_audit.md` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | Stage 1 ETA: baseline RMSE 14.75, FINAL (lasso) test RMSE 5.58 (62% better, 30% target met); writes experiment log, `models/eta_pipeline.joblib`, `reports/partB_eta_model.md` |

(Parts B Stage 2 onwards: commands are added here as completed.)

## Data dictionary: `orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces, spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in INR; some rows stored as text like `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky) |

## Other files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); separate rating panel, user_id is not customers.csv's customer_id.
- `tickets.csv`: ticket_id, text, category (six support categories).
- `help_center.json`: 18 policy documents (doc_id, text). `golden_set.json`: 16 questions with expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets (only for scoring detectors in Part C).
- Part A outputs: `train.csv`, `test.csv` (missing values kept, outlier flag added), `train_imputed.csv`, `test_imputed.csv`.
