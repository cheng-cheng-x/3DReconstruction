# Neural3DRecon_v2

V2 pipeline for multi-cancer data expansion up to Cellpose segmentation.

## Commands

```bash
python Code/Neural3DRecon_v2/main.py patchify-svs --config Code/Neural3DRecon_v2/configs/v2/brca.yaml
python Code/Neural3DRecon_v2/main.py segment-nuclei --config Code/Neural3DRecon_v2/configs/v2/brca.yaml --run-id brca_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS
python Code/Neural3DRecon_v2/main.py merge-manifest --config Code/Neural3DRecon_v2/configs/v2/multi4.yaml
python Code/Neural3DRecon_v2/main.py summarize-seg --config Code/Neural3DRecon_v2/configs/v2/multi4.yaml
```

## Output contract (segmentation)

- `Predictions/nuclei.parquet`: `patch_id,cell_id,x,y,area,r_nuc,centroid_x,centroid_y`
- `Meta/nuclei_qc.csv`
- `Meta/segment_failures.csv`
- `Meta/segment_patch_stats.csv`
- `Cellpose/masks_npy/*.npy` (per-patch mask)
- `Cellpose/flows_npy/*.npy` (per-patch flow_main, float16)
- `Cellpose/patch_index.parquet`
- `Cellpose/params.yaml`

## Notes

- `allow_fallback=false` is required in V2 for pure Cellpose provenance.
- Sampling is reproducible with fixed seed and `meta/selected_patch_ids.csv`.
- Segmentation supports thread-level parallel I/O and post-processing; per-patch timing is recorded.
