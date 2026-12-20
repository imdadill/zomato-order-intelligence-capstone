# Part B, Stage 3: Neural-network challenger (PyTorch)

Produced by `scripts/partB_neural.py`. Same training and test files as Stage 2, and the same fitted preprocessing (taken from the saved Stage 2 pipeline: `build_features`, imputation, scaling, one-hot; dense arrays). The input has 35 features. A 20 percent stratified validation set (seed 42) is held out of the training set: 7654 training and 1914 validation orders. The test set is used only for the final comparison.

## Architecture

```
CancelMLP(
  (fc1): Linear(in_features=35, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
  (act): ReLU()
)
```

`nn.Module` subclass: input layer = preprocessed feature count, hidden layers of 64 and 32 units, each linear layer followed by batch normalisation **before** the ReLU, and one output unit with no batch norm and no ReLU. Linear layers use He (Kaiming) initialisation.

Parameter count, two ways (asserted equal): by formula, linear layers 35x64+64 + 64x32+32 + 32x1+1 = 4417, plus batch-norm scale and shift 2x64 + 2x32 = 192, total **4609**; by `sum(p.numel() for p in model.parameters())` = **4609**.

## Training set-up

Loss: `BCEWithLogitsLoss` (sigmoid output with binary cross-entropy in one numerically stable op) with `pos_weight` = 14.28 (negatives / positives) to counter the rare positive class. Optimiser: Adam (lr 1e-3, weight decay 1e-5). DataLoader: mini-batches of 256, shuffling on. Each batch: zero gradients, forward pass, loss, backward pass, optimiser step. Evaluation uses `model.eval()` and `torch.no_grad()`. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs.

Result: early stopping triggered at epoch 17; best epoch 9 with validation PR-AUC 0.2728. The learning rate fell from 0.001000 to 0.000500.

## Epoch table

| epoch | train loss | val PR-AUC | learning rate |
|---|---|---|---|
| 1.000000 | 1.308960 | 0.129847 | 0.001000 |
| 2.000000 | 1.149210 | 0.198544 | 0.001000 |
| 3.000000 | 1.088148 | 0.226731 | 0.001000 |
| 4.000000 | 1.051216 | 0.248092 | 0.001000 |
| 5.000000 | 1.029285 | 0.253135 | 0.001000 |
| 6.000000 | 0.998739 | 0.261970 | 0.001000 |
| 7.000000 | 0.978842 | 0.267444 | 0.001000 |
| 8.000000 | 0.965946 | 0.262408 | 0.001000 |
| 9.000000 | 0.944955 | 0.272772 | 0.001000 |
| 10.000000 | 0.925483 | 0.267938 | 0.001000 |
| 11.000000 | 0.911082 | 0.268973 | 0.001000 |
| 12.000000 | 0.896342 | 0.264985 | 0.001000 |
| 13.000000 | 0.889082 | 0.270733 | 0.001000 |
| 14.000000 | 0.871292 | 0.267079 | 0.000500 |
| 15.000000 | 0.861789 | 0.264331 | 0.000500 |
| 16.000000 | 0.852078 | 0.264489 | 0.000500 |
| 17.000000 | 0.844133 | 0.266686 | 0.000500 |

## Checkpoint

Best weights saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")` (0.025 MB), reloaded into a freshly constructed model; maximum absolute difference of the validation logits = 0.00e+00 (asserted < 1e-6).

## Comparison on the test set

Threshold rule as in Stage 2 (lowest expected cost with 120 x FN + 15 x FP, never tuned on the test set): the Stage 2 model uses its saved threshold 0.59 (training out-of-fold predictions); the network uses 0.52, chosen on its validation predictions. The Stage 2 model was refit on the whole training set while the network saw 80 percent of it, a small advantage for the tree model.

| model | threshold | PR-AUC | recall | precision | cost INR/1000 orders | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Stage 2 model ((e) XGBoost scale_pos_weight) | 0.5900 | 0.3261 | 0.5732 | 0.2108 | 5474.4983 | 90 | 337 | 67 |
| PyTorch MLP challenger | 0.5200 | 0.2837 | 0.6369 | 0.1675 | 5976.1706 | 100 | 497 | 57 |

## Recommendation

Serve the Stage 2 tree model, not the network. The MLP's test PR-AUC (0.284) and cost (INR 5976 per 1,000 orders) do not clearly beat the tree model's (0.326; INR 5474). Gradient-boosted trees are explainable with SHAP, cheap to run and need no PyTorch in the container, so with no accuracy gain the network does not earn a place; its threshold also came from a small validation set, which makes it noisier.
