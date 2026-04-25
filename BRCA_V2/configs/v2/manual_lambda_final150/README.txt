Manual lambda final comparison — 150 epochs per variant
========================================================
- materialize.py: copies ../brca_elc_iso_radius_grow_4000p100ep_zspread_equal.yaml, sets fixed lambdas, epochs_full=150, and keeps early_stopping from template (no relaxation).
- Run: python3 materialize.py
- Group run_id: brca_elc_irg150_bundle_20260420
- Workspace layout per variant: <run_id>/manual_lambda_final150_rerun/train_runs/vXX_*/
- Visualizations_NucleusCell summary target: <run_id>/manual_lambda_final150_rerun/Visualizations_NucleusCell_Summary/
- Index files: manifest.json + lambda_index.csv
