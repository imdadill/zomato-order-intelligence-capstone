# Model card: cancellation-risk classifier

## Intended use
Score an order at placement so operations can confirm shaky orders proactively. A flag triggers a confirmation message or call; it must never be used to refuse service or penalise a customer.

## Model
`models/cancel_pipeline.joblib` ((e) XGBoost scale_pos_weight), decision threshold 0.59 from `models/cancel_threshold.json`, chosen on training out-of-fold predictions by business cost (INR 120 per missed cancellation, INR 15 per unnecessary flag).

## Training data
`data/train.csv` (9,568 synthetic orders, 6.54% cancelled). Leak-free feature set: `refund_issued`, `delivery_time_min`, `prep_time_min` excluded.

## Metrics (test set)
PR-AUC 0.326 (no-skill 0.066); at threshold 0.59: precision 0.211, recall 0.573, cost INR 5474 per 1,000 orders.

By city at the chosen threshold:

| city | orders | actual cancellations | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1853 | 0.5758 | 0.1588 | 0.1979 |
| Delhi | 450 | 25 | 0.1622 | 0.5600 | 0.1388 | 0.1918 |
| Hyderabad | 426 | 29 | 0.1667 | 0.5862 | 0.1360 | 0.2394 |
| Mumbai | 525 | 29 | 0.2000 | 0.6207 | 0.1754 | 0.1714 |
| Pune | 473 | 41 | 0.1734 | 0.5366 | 0.1389 | 0.2683 |

## Limitations
Low precision (most flags are false alarms) because the signal is weak and the event is rare; probabilities are not calibrated because of class weighting; per-city positive counts are small (about 20 to 40), so city comparisons are noisy; trained on synthetic data.

## Ethical considerations
The model uses city, payment mode and order attributes, not personal traits, but city can act as a proxy for socio-economic factors. Fairness gaps are reported in `reports/partE_serving_and_responsible_ai.md`; the action on a flag is deliberately mild (a confirmation message).
