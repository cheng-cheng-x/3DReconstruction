# PAAD_V2

SVS-first preprocessing pipeline for PAAD up to Cellpose segmentation.

## Configs

- `Code/PAAD_V2/configs/v2/paad_smoke5.yaml` (smoke, 5 slides)
- `Code/PAAD_V2/configs/v2/paad.yaml` (full, 209 slides)

## Commands

```bash
python Code/PAAD_V2/main.py patchify-svs --config Code/PAAD_V2/configs/v2/paad_smoke5.yaml
python Code/PAAD_V2/main.py segment-nuclei --config Code/PAAD_V2/configs/v2/paad_smoke5.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS
python Code/PAAD_V2/main.py cellpose-geometry-viz --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS --limit 20 --workers 12
python Code/PAAD_V2/main.py build-starconvex-data --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS
python Code/PAAD_V2/main.py train-starconvex --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS --stage smoke
python Code/PAAD_V2/main.py predict-starconvex --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS
python Code/PAAD_V2/main.py visualize-starconvex-3d --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS --limit 20
python Code/PAAD_V2/main.py build-ellipsoid-data --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS
python Code/PAAD_V2/main.py train-ellipsoid --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS --stage smoke
python Code/PAAD_V2/main.py train-ellipsoid --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS --stage full
python Code/PAAD_V2/main.py predict-ellipsoid --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS
python Code/PAAD_V2/main.py visualize-ellipsoid-3d --config Code/PAAD_V2/configs/v2/paad.yaml --run-id paad_svsall_cpsam_seg_v2_YYYYMMDD_HHMMSS --limit 20
```

## Remote run scripts

```bash
bash Code/PAAD_V2/scripts/run_paad_smoke_to_seg.sh
bash Code/PAAD_V2/scripts/run_paad_full_to_seg.sh
```

## Output contract

- Patch:
  - `Raw_Data/PAAD_V2/PAAD_SVSALL_L0_20x1000/images/*.png`
  - `Raw_Data/PAAD_V2/PAAD_SVSALL_L0_20x1000/meta/patch_manifest.csv`
  - `Raw_Data/PAAD_V2/PAAD_SVSALL_L0_20x1000/meta/source_summary.csv`
  - `Raw_Data/PAAD_V2/PAAD_SVSALL_L0_20x1000/meta/selected_patch_ids.csv`
- Segmentation:
  - `Result/PAAD_V2/PAAD/<run_id>/Predictions/nuclei.parquet`
  - `Result/PAAD_V2/PAAD/<run_id>/Meta/*`
  - `Result/PAAD_V2/PAAD/<run_id>/Cellpose/*`
- Cell-mask geometry + visualization:
  - `Result/PAAD_V2/PAAD/<run_id>/Postprocess/CellposeGeometry/Tables/*`
  - `Result/PAAD_V2/PAAD/<run_id>/Postprocess/CellposeGeometry/Figures/contact_sheet_20x3.png`
  - `Result/PAAD_V2/PAAD/<run_id>/Postprocess/CellposeGeometry/Figures/Triplets/<patch_id>/{raw,mask,overlay}.png`
- Star-convex:
  - `Result/PAAD_V2/PAAD/<run_id>/StarConvex/Data/*`
  - `Result/PAAD_V2/PAAD/<run_id>/StarConvex/Checkpoints/*.pt`
  - `Result/PAAD_V2/PAAD/<run_id>/StarConvex/Predictions/starconvex_cells.{parquet,csv}`
  - `Result/PAAD_V2/PAAD/<run_id>/StarConvex/Visualizations/<patch_id>/{raw.png,overlay.png,scene3d.html,panel.html}`
  - `Result/PAAD_V2/PAAD/<run_id>/StarConvex/Visualizations/{index.html,visualize_summary.csv,visualize_failures.csv,selected_20.csv}`
- Ellipsoid:
  - `Result/PAAD_V2/PAAD/<run_id>/Ellipsoid/Data/*`
  - `Result/PAAD_V2/PAAD/<run_id>/Ellipsoid/Checkpoints/*.pt`
  - `Result/PAAD_V2/PAAD/<run_id>/Ellipsoid/Predictions/ellipsoid_cells.{parquet,csv}`
  - `Result/PAAD_V2/PAAD/<run_id>/Ellipsoid/Visualizations/<patch_id>/{raw.png,overlay.png,scene3d.html,panel.html}`
  - `Result/PAAD_V2/PAAD/<run_id>/Ellipsoid/Visualizations/{index.html,visualize_summary.csv,visualize_failures.csv,selected_20.csv}`
