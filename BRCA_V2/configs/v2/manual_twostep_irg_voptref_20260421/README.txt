IRG manual two-step (no L_grow compute, then warm-start with full grow)
=======================================================================

Suggested run_id: brca_elc_irg150_twostep_vopt_20260421
Base data reuse (symlink): Ellipsoid_Layer_Continuation -> ../brca_elc_4000p100ep_iso_grow_20260417/Ellipsoid_Layer_Continuation

Workspace (under Result/BRCA_V2/BRCA/<run_id>/):
  manual_twostep_voptref_20260421/phase1/train  -> Ellipsoid_Layer_Continuation_IsoRadiusGrow/...
  manual_twostep_voptref_20260421/phase2/train -> ...

Generate YAMLs (from repo root or Code/BRCA_V2):
  python3 configs/v2/manual_twostep_irg_voptref_20260421/materialize_twostep.py

Phase 1 — train without computing L_grow (compute_grow: false, lambda_grow: 0):
  cd Code/BRCA_V2
  python -u main.py train-elc-iso-radius-grow \
    --config configs/v2/manual_twostep_irg_voptref_20260421/phase1_no_grow.yaml \
    --run-id brca_elc_irg150_twostep_vopt_20260421 --stage full

Phase 2 — after you review phase1; warm-start weights then full grow loss:
  # BEST = <output_root>/<CANCER>/<run_id>/manual_twostep_voptref_20260421/phase1/train/Ellipsoid_Layer_Continuation_IsoRadiusGrow/Checkpoints/elc_iso_radius_grow_best.pt
  BEST=<ABSOLUTE_PATH_TO_PHASE1_BEST_PT>
  python -u main.py train-elc-iso-radius-grow \
    --config configs/v2/manual_twostep_irg_voptref_20260421/phase2_with_grow.yaml \
    --run-id brca_elc_irg150_twostep_vopt_20260421 --stage full \
    --warm-start-ckpt "$BEST"

Notes:
  - Do not chain the two steps automatically; run phase2 only when satisfied with phase1.
  - Phase2 uses a fresh Adam + scheduler; adjust phase2 yaml train.lr if needed.
  - predict / visualize: use the same --config as the phase you want to evaluate (workspace differs per phase).
