# PAAD_GRID1000

PAAD non-overlap full-grid patchify pipeline (1000x1000 fixed).

## Buckets

- `11Z`: `configs/v2/paad_11z_grid1000.yaml`
- `DX1`: `configs/v2/paad_dx1_grid1000.yaml`

## Guarantees

- Patch size fixed at `1000x1000`
- No overlap (`grid_nonoverlap` with stride=patch_size)
- Existing QC filters preserved (`tissue_threshold=0.6`, `white_threshold=0.35`)
- Grid edge policy: keep only full 1000x1000 windows

## Run (SSH)

```bash
bash Code/PAAD_GRID1000/scripts/run_paad_11z_grid_patchify.sh
bash Code/PAAD_GRID1000/scripts/run_paad_dx1_grid_patchify.sh
```
