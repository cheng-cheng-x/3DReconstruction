# Neural3DRecon Contact-Band Module

This module is an isolated variant of `Code/Neural3DRecon`.
It keeps the same CLI workflow (`patchify/segment/train/export/evaluate/visualize`) but changes the training objective to improve physical packing behavior.

## Key changes

- Replaces overlap-only training term with contact-band loss:
  - `ReLU(R_i + R_j - d_3d)`
  - `+ lambda_gap * ReLU(d_3d - (R_i + R_j) - margin)`
- Keeps smoothness loss.
- Adds ratio mean regularization:
  - `rho = R / (r_nuc + eps)`
  - `(mean(rho) - rho0)^2`
- Keeps ratio variance regularization.
- Adds optional training precompute cache (`train.precompute_samples=true` by default):
  - pre-groups patches once
  - pre-builds graph samples on CPU once
  - supports multi-patch batching via block-diagonal graph concat
  - default `train.patch_batch_size=16`
- Keeps output schema of `pred_cells.csv` unchanged.

## Recommended baseline config

- `configs/baseline6000_graphsage_contact.yaml`

## Example commands

```bash
python -m Code.Neural3DRecon_contact.main train \
  --config Code/Neural3DRecon_contact/configs/baseline6000_graphsage_contact.yaml \
  --run-id brca6000_graphsage_contact_v1 \
  --nuclei-csv Result/Neural3DRecon/brca6000_cpsam_seg_v2_20260315/Predictions/nuclei.csv

python -m Code.Neural3DRecon_contact.main export-csv \
  --config Code/Neural3DRecon_contact/configs/baseline6000_graphsage_contact.yaml \
  --run-id brca6000_graphsage_contact_v1

python -m Code.Neural3DRecon_contact.main evaluate \
  --config Code/Neural3DRecon_contact/configs/baseline6000_graphsage_contact.yaml \
  --run-id brca6000_graphsage_contact_v1
```

## Early stopping

Supported train config fields:

- `train.early_stop_patience` (int, default `0`; `0` means disabled)
- `train.early_stop_min_delta_rel` (float, default `0.0`; relative improvement threshold)
- `train.early_stop_metric` (`loss_total` or `loss_contact`, default `loss_total`)

Recommended defaults in this module baseline:

- `early_stop_patience: 5`
- `early_stop_min_delta_rel: 0.0005`
- `early_stop_metric: loss_total`
