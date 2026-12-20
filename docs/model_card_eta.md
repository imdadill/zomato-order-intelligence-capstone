# Model card: ETA (delivery-time) regression

## Intended use
Show a customer a delivery-time estimate at order time. Not intended for rider payment, performance management or any decision about individuals.

## Model
`models/eta_pipeline.joblib`: scikit-learn pipeline (`build_features` -> imputation/scaling/one-hot -> `lasso`), params `{"alpha": 0.016681005372000592}`.

## Training data
`data/train.csv` (9,568 synthetic orders, Jan to Apr 2026, five cities). Features known at order time only; `prep_time_min`, `cancelled`, `refund_issued` excluded (leakage register in `reports/partB_eta_model.md`).

## Metrics
Test RMSE 5.579 min, MAE 4.148 min, R-squared 0.857 (baseline RMSE 14.75, a reduction of 62.2%).

By city (test RMSE):

| city | RMSE (min) |
|---|---|
| Bengaluru | 5.2805 |
| Delhi | 5.4778 |
| Hyderabad | 5.4307 |
| Mumbai | 5.4207 |
| Pune | 6.2552 |

By distance band:

| distance band | RMSE (min) |
|---|---|
| short (<2 km) | 4.1945 |
| medium (2 to <5 km) | 4.7714 |
| long (>=5 km) | 5.6825 |

## Limitations
Trained on synthetic data; errors are larger for long distances and for orders with a missing distance (imputed with the training median, test RMSE about 14 min); no knowledge of events outside the data (festivals, strikes).

## Ethical considerations
The estimate affects customer expectations and, indirectly, rider workload. It uses no personal attributes. Show it as a range for long distances rather than a promise, and review per-city error regularly.
