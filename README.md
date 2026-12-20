# Order Intelligence System (synthetic Zomato-style capstone)

One repository, five Parts (A to E), one `main` branch. All data is synthetic, produced by `data/generate_data.py` (seed 2026). Every script fixes its random seeds to 42.

**Stack used:** Python 3.12 on Windows (VS Code, PowerShell). Exact versions are pinned in `requirements.txt`, which is written by `python scripts/make_requirements.py` from the environment the results were produced in.

Run every command from the repository root with `PYTHONPATH=.` (PowerShell: `$env:PYTHONPATH="."` once per terminal; macOS/Linux: prefix the command with `PYTHONPATH=.`).

## Free-path choices (no paid service, no API key)

- **Language model (triage, answers, judge):** deterministic stub with the same function signatures as an LLM call (keyword rules and example overlap for triage, the top retrieved policy text returned verbatim for answers, an overlap-based scorer for the judge). No local LLM was run.
- **Embeddings / dense retrieval:** TF-IDF vectors (151 dimensions, unit length, cosine similarity) as the stand-in for a sentence-embedding model; the "dense" column in Part D is therefore a TF-IDF dense stand-in.
- **Cross-encoder re-ranker:** none available, so the re-ranked row (d) is identical to the hybrid row (c).
- **Vector store:** ChromaDB, in-process, cosine distance, persisted in `chroma_store/` (gitignored, rebuilt by `scripts/partD_build_index.py`).
- **Docker:** see `docs/verification_log.md` (it records either the build/run evidence or the statement that the image build could not be executed).

## Reproduction commands, in order

| # | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | writes 8 data files: 12,400 raw order rows, 400 duplicates, cancel rate 0.0653 |
| 2 | `python scripts/partA_clean_and_audit.py` | all assertions pass; cleaned rows 11,960; train 9,568 / test 2,392; writes `reports/partA_data_audit.md` |
| 3 | `python scripts/partB_eta.py` | Stage 1: baseline RMSE 14.75, FINAL (lasso) test RMSE 5.58 (62% better, 30% target met); `models/eta_pipeline.joblib`, experiment log |
| 4 | `python scripts/partB_cancel.py` | Stage 2: 5-approach CV (XGBoost best, near-tie), cost-based threshold 0.60, SHAP additivity asserted; `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` |
| 5 | `python scripts/partB_neural.py` | Stage 3: PyTorch MLP vs Stage 2 model; `models/cancel_mlp.pt`, `reports/partB_neural_challenger.md` |
| 6 | `python scripts/partC_customer_intelligence.py` | K = 3 segments, anomaly detectors scored against truth, item-based RMSE 0.996 vs global-mean 1.176 |
| 7 | `python scripts/partD_build_index.py` | rebuilds the Chroma collection (18 documents, 151-dimensional vectors) and shows a metadata-filtered query |
| 8 | `python scripts/partD_support_assistant.py` | triage, four retrievers, threshold sweep (chosen 0.25), guardrail tables, judge; human accuracy scores are kept in `data/human_scores.json` |
| 9 | `python scripts/make_requirements.py` | pins the installed versions in `requirements.txt` |
| 10 | `python scripts/partE_verify.py` | runs `tests/api_checks.py`, the passing and failing gate runs and a 200-request load test; writes `docs/verification_log.md` |
| 11 | `python scripts/partE_report.py` | drift tables (shifted data: `distance_km` PSI far above 0.2), fairness, privacy, oversight bands, model cards, `reports/partE_serving_and_responsible_ai.md` |

## Running the API (new engineer)

```
pip install -r requirements.txt
python scripts/partD_build_index.py          # builds chroma_store/ (needed only for /support/ask)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Then open `http://127.0.0.1:8000/docs` for the interactive API. Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Checks: `python tests/api_checks.py`. Release gates: `python mlops/pipeline_gates.py` (non-zero exit status on failure).

## Data dictionary: `orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| city | inconsistent case, stray spaces, spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in INR; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky on purpose) |

## Other files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, `user_id` is not `customers.csv`'s `customer_id`.
- `tickets.csv`: ticket_id, text, category (six support categories).
- `help_center.json`: 18 policy documents (doc_id, text). `golden_set.json`: 16 questions with the expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets (only for scoring detectors in Part C).
- `oos_questions.json`: 8 out-of-scope questions written for Part D. `human_scores.json`: my own accuracy grades for Part D.
- Part A outputs: `train.csv`, `test.csv` (missing values kept, outlier flag added), `train_imputed.csv`, `test_imputed.csv`.

## Layout

`data/` data and generator, `src/` importable modules (`cleaning.py`, `features.py`), `scripts/` one runnable script per stage, `reports/` one report per Part, `experiments/` experiment log, `models/` saved models, `prompts/`, `app/` FastAPI service and assistant, `guardrails/` input and output guards, `mlops/` gates, monitoring, drift, `tests/` API checks, `docs/` verification log, model cards, decision records.
