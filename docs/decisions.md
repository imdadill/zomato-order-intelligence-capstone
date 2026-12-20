# Decision records and risk register

## DR-1: Exclude `prep_time_min` from the ETA and cancellation features
- **Context:** realised kitchen time is the strongest operational signal, but it is only observed after the restaurant cooks the order, i.e. after the estimate is shown.
- **Decision:** exclude it and use the restaurant's historical `avg_prep_min` instead; keep `rider_load`, which dispatch knows when scoring.
- **Consequence:** slightly higher error than an oracle that knows the true prep time, but training and serving use the same information, so there is no hidden leakage. The API therefore does not ask for `prep_time_min`.

## DR-2: Choose the cancellation threshold by business cost on out-of-fold predictions
- **Context:** accuracy is meaningless at a 6.5 percent positive rate, and a missed cancellation (INR 120) costs eight times an unnecessary flag (INR 15).
- **Decision:** sweep 0.05 to 0.95 on training out-of-fold probabilities, pick the lowest expected cost (0.59), freeze it in `models/cancel_threshold.json`.
- **Consequence:** the test set is never used for the choice; the threshold is high because the class-weighted model inflates probabilities, so it must be re-derived whenever the model is retrained.

## DR-3: One saved pipeline per model, with `build_features` as its first step
- **Context:** training-serving skew is a common production failure.
- **Decision:** both pipelines embed `build_features` (with the training restaurant counts) via `FunctionTransformer`; the API only calls `pipeline.predict`.
- **Consequence:** API and offline predictions agree to floating-point precision (asserted in `tests/api_checks.py`); the price is that the API needs the `src` package on the path.

## DR-4: Store no personal identifiers in prediction logs
- **Context:** logs are useful for monitoring but spread widely and live long.
- **Decision:** log only timestamp, model version, endpoint, prediction, confidence and latency; never the request body or identifiers.
- **Consequence:** individual predictions cannot be traced to a customer, which limits debugging; monitoring relies on aggregates and drift statistics instead.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift (for example longer distances, more heavy rain) | medium | high | PSI and KS monitoring in `mlops/drift.py`; retrain when PSI > 0.2 |
| Poor precision causes alert fatigue for operations | high | medium | threshold by cost; mild action band for the middle risk range |
| Unequal flag rates across cities | medium | medium | fairness table per release; consider per-city thresholds |
| Prompt injection or unsafe content in the support assistant | medium | high | two-level input guard, similarity-threshold refusal, output masking |
| Loading a tampered model file | low | high | load models only from this repository; verify the SHA-256 in the reports |
| Models trained on synthetic data used on real traffic | high if misused | high | state clearly in the model cards; retrain on real data before any use |
