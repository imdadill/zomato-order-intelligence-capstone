"""Part B, Stage 3: PyTorch neural-network challenger for the cancellation task.
Run from repo root:  PYTHONPATH=. python scripts/partB_neural.py
Uses the same train/test files and the same fitted preprocessing as Stage 2 (taken from the saved Stage 2 pipeline).
The threshold for the network is chosen by cost on VALIDATION predictions, never on the test set.
"""
import copy
import json
import os
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.reporting import md

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)
COST_FN, COST_FP = 120.0, 15.0
T0 = time.time()

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
cfg = json.load(open("models/cancel_threshold.json"))
prep = cancel_pipe[:-1]                                    # build_features + fitted preprocessing from Stage 2
y_all, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
X_all = np.asarray(prep.transform(train), dtype=np.float32)
X_te = np.asarray(prep.transform(test), dtype=np.float32)
assert X_all.ndim == 2 and not np.isnan(X_all).any() and not np.isnan(X_te).any()
n_in = X_all.shape[1]

# 20% validation hold-out (stratified, seed 42)
idx_tr, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, random_state=SEED, stratify=y_all)
Xtr, ytr, Xval, yval = X_all[idx_tr], y_all[idx_tr], X_all[idx_val], y_all[idx_val]
print(f"input features = {n_in}; train {len(Xtr)} ({int(ytr.sum())} positives), validation {len(Xval)} ({int(yval.sum())} positives), test {len(X_te)}")


# ------------------------------------------------------------------ task 17: architecture
class CancelMLP(nn.Module):
    """Input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). No BN/ReLU on the output."""

    def __init__(self, n_features):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_features, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for m in (self.fc1, self.fc2, self.out):           # He (Kaiming) initialisation of the linear layers
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))                # batch norm BEFORE the activation
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                      # raw logit


model = CancelMLP(n_in)
formula_linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
formula_bn = 2 * 64 + 2 * 32                               # scale and shift of the two batch-norm layers
formula_total = formula_linear + formula_bn
library_total = sum(p.numel() for p in model.parameters())
assert formula_total == library_total, (formula_total, library_total)
print(f"Parameters by formula: linear {formula_linear} + batch-norm {formula_bn} = {formula_total}; "
      f"by sum(p.numel()) = {library_total}  -> equal")

# ------------------------------------------------------------------ task 18: loss and optimiser
pos_weight = torch.tensor([(ytr == 0).sum() / (ytr == 1).sum()], dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)    # sigmoid + BCE in one, positive class up-weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
# ------------------------------------------------------------------ task 20: scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

# ------------------------------------------------------------------ task 19: data loader and training loop
loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))),
                    batch_size=256, shuffle=True)
Xval_t = torch.from_numpy(Xval)


def val_scores():
    model.eval()
    with torch.no_grad():                                  # evaluation without gradient tracking
        logits = model(Xval_t)
    return logits.numpy(), 1 / (1 + np.exp(-logits.numpy()))


MAX_EPOCHS, PATIENCE = 60, 8
best_ap, best_state, best_epoch, bad = -1.0, None, 0, 0
hist = []
stopped_at = None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total, count = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()                              # 1. zero the gradients
        logits = model(xb)                                 # 2. forward pass
        loss = criterion(logits, yb)                       # 3. loss
        loss.backward()                                    # 4. backward pass
        optimizer.step()                                   # 5. optimiser step
        total += loss.item() * len(xb)
        count += len(xb)
    _, pv = val_scores()
    ap = float(average_precision_score(yval, pv))
    lr = optimizer.param_groups[0]["lr"]
    scheduler.step(ap)
    hist.append({"epoch": epoch, "train loss": total / count, "val PR-AUC": ap, "learning rate": lr})
    if ap > best_ap + 1e-6:
        best_ap, best_state, best_epoch, bad = ap, copy.deepcopy(model.state_dict()), epoch, 0
    else:
        bad += 1
    if bad >= PATIENCE:
        stopped_at = epoch
        break
hist_df = pd.DataFrame(hist)
print(f"Training stopped at epoch {stopped_at if stopped_at else MAX_EPOCHS} "
      f"({'early stopping, patience 8' if stopped_at else 'epoch cap 60 reached'}); best epoch {best_epoch}, best val PR-AUC {best_ap:.4f}")
print(f"learning rate: first {hist_df['learning rate'].iloc[0]:.6f}, last {hist_df['learning rate'].iloc[-1]:.6f}")

# ------------------------------------------------------------------ task 20: checkpoint save and reload assertion
model.load_state_dict(best_state)
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/cancel_mlp.pt")
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
fresh.eval()
logits_best, p_val = val_scores()
with torch.no_grad():
    logits_fresh = fresh(Xval_t).numpy()
max_diff = float(np.max(np.abs(logits_best - logits_fresh)))
assert max_diff < 1e-6, max_diff
print(f"Checkpoint reload: max |logit difference| on the validation set = {max_diff:.2e} (< 1e-6) OK")
size_mb = os.path.getsize("models/cancel_mlp.pt") / 1e6
assert size_mb < 25


# ------------------------------------------------------------------ task 21: comparison on the test set
def metrics(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "cost INR/1000 orders": (COST_FN * fn + COST_FP * fp) / len(y) * 1000, "flagged": int(tp + fp), "TP": int(tp), "FP": int(fp), "FN": int(fn)}


grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
val_costs = [metrics(yval, p_val, t)["cost INR/1000 orders"] for t in grid]
thr_nn = float(grid[int(np.argmin(val_costs))])            # lowest cost on validation predictions (lowest on ties)
model.eval()
with torch.no_grad():
    p_te_nn = torch.sigmoid(model(torch.from_numpy(X_te))).numpy()
p_te_s2 = cancel_pipe.predict_proba(test)[:, 1]
thr_s2 = float(cfg["threshold"])
rows = []
for name, p, thr in [(f"Stage 2 model ({cfg['model']})", p_te_s2, thr_s2), ("PyTorch MLP challenger", p_te_nn, thr_nn)]:
    m = metrics(y_te, p, thr)
    rows.append({"model": name, "threshold": thr, "PR-AUC": float(average_precision_score(y_te, p)), "recall": m["recall"],
                 "precision": m["precision"], "cost INR/1000 orders": m["cost INR/1000 orders"], "TP": m["TP"], "FP": m["FP"], "FN": m["FN"]})
cmp_df = pd.DataFrame(rows)
print(cmp_df.round(4).to_string(index=False))

s2, nn_ = rows[0], rows[1]
better_ap, better_cost = nn_["PR-AUC"] > s2["PR-AUC"] + 0.01, nn_["cost INR/1000 orders"] < s2["cost INR/1000 orders"] * 0.97
if better_ap and better_cost:
    rec = (f"Serve the MLP: on the same test orders it has a higher PR-AUC ({nn_['PR-AUC']:.3f} vs {s2['PR-AUC']:.3f}) and a lower cost "
           f"(INR {nn_['cost INR/1000 orders']:.0f} vs {s2['cost INR/1000 orders']:.0f} per 1,000 orders). The price is lower interpretability and "
           "a heavier runtime dependency (PyTorch), so keep the tree model as a fallback.")
else:
    rec = (f"Serve the Stage 2 tree model, not the network. The MLP's test PR-AUC ({nn_['PR-AUC']:.3f}) and cost (INR {nn_['cost INR/1000 orders']:.0f} per 1,000 orders) "
           f"do not clearly beat the tree model's ({s2['PR-AUC']:.3f}; INR {s2['cost INR/1000 orders']:.0f}). Gradient-boosted trees are explainable with SHAP, "
           "cheap to run and need no PyTorch in the container, so with no accuracy gain the network does not earn a place; its threshold also came from a small validation set, which makes it noisier.")
assert len(rec.split()) <= 150, len(rec.split())
print("Recommendation:", rec)

# ------------------------------------------------------------------ report
L = []


def w(s=""):
    L.append(s)


w("# Part B, Stage 3: Neural-network challenger (PyTorch)")
w()
w("Produced by `scripts/partB_neural.py`. Same training and test files as Stage 2, and the same fitted preprocessing (taken from the saved Stage 2 pipeline: `build_features`, imputation, scaling, one-hot; dense arrays). "
  f"The input has {n_in} features. A 20 percent stratified validation set (seed 42) is held out of the training set: {len(Xtr)} training and {len(Xval)} validation orders. The test set is used only for the final comparison.")
w()
w("## Architecture")
w()
w("```")
w(str(model))
w("```")
w()
w("`nn.Module` subclass: input layer = preprocessed feature count, hidden layers of 64 and 32 units, each linear layer followed by batch normalisation **before** the ReLU, and one output unit with no batch norm and no ReLU. Linear layers use He (Kaiming) initialisation.")
w()
w(f"Parameter count, two ways (asserted equal): by formula, linear layers {n_in}x64+64 + 64x32+32 + 32x1+1 = {formula_linear}, plus batch-norm scale and shift 2x64 + 2x32 = {formula_bn}, total **{formula_total}**; by `sum(p.numel() for p in model.parameters())` = **{library_total}**.")
w()
w("## Training set-up")
w()
w(f"Loss: `BCEWithLogitsLoss` (sigmoid output with binary cross-entropy in one numerically stable op) with `pos_weight` = {float(pos_weight):.2f} (negatives / positives) to counter the rare positive class. Optimiser: Adam (lr 1e-3, weight decay 1e-5). "
  "DataLoader: mini-batches of 256, shuffling on. Each batch: zero gradients, forward pass, loss, backward pass, optimiser step. Evaluation uses `model.eval()` and `torch.no_grad()`. "
  "Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs.")
w()
w(f"Result: {'early stopping triggered at epoch ' + str(stopped_at) if stopped_at else 'the 60-epoch cap was reached'}; best epoch {best_epoch} with validation PR-AUC {best_ap:.4f}. "
  f"The learning rate fell from {hist_df['learning rate'].iloc[0]:.6f} to {hist_df['learning rate'].iloc[-1]:.6f}.")
w()
w("## Epoch table")
w()
w(md(hist_df, 6))
w()
w("## Checkpoint")
w()
w(f"Best weights saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")` ({size_mb:.3f} MB), reloaded into a freshly constructed model; maximum absolute difference of the validation logits = {max_diff:.2e} (asserted < 1e-6).")
w()
w("## Comparison on the test set")
w()
w(f"Threshold rule as in Stage 2 (lowest expected cost with 120 x FN + 15 x FP, never tuned on the test set): the Stage 2 model uses its saved threshold {thr_s2:.2f} (training out-of-fold predictions); "
  f"the network uses {thr_nn:.2f}, chosen on its validation predictions. The Stage 2 model was refit on the whole training set while the network saw 80 percent of it, a small advantage for the tree model.")
w()
w(md(cmp_df))
w()
w("## Recommendation")
w()
w(rec)
open("reports/partB_neural_challenger.md", "w").write("\n".join(L) + "\n")
print(f"Report written: reports/partB_neural_challenger.md  ({time.time() - T0:.0f}s)")
