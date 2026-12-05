"""Step 4B evaluation metrics, diagnostics, and promotion-gate checks."""

from thesis_sm.eval.diagnostics import (
    SMAP_OUTAGE_WINDOWS,
    build_run_manifest,
    check_promotion_gate,
    evaluate_predictions_table,
    run_eval_4b,
    tag_clay_bins,
    tag_season,
    tag_smap_outage,
)
from thesis_sm.eval.metrics import (
    compute_9km_consistency,
    compute_core_metrics,
    compute_porosity_violations,
    compute_psd1,
    compute_psd2,
)

__all__ = [
    "SMAP_OUTAGE_WINDOWS",
    "build_run_manifest",
    "check_promotion_gate",
    "compute_9km_consistency",
    "compute_core_metrics",
    "compute_porosity_violations",
    "compute_psd1",
    "compute_psd2",
    "evaluate_predictions_table",
    "run_eval_4b",
    "tag_clay_bins",
    "tag_season",
    "tag_smap_outage",
]
