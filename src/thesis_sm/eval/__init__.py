"""Step 4B evaluation metrics, diagnostics, and promotion-gate checks."""

from thesis_sm.eval.baselines import (
    Streaming9kmAccumulator,
    StreamingPorosityAccumulator,
    atomic_write_parquet,
    evaluate_raw_smap_baseline,
    load_enriched_ground_obs,
)
from thesis_sm.eval.diagnostics import (
    SMAP_OUTAGE_WINDOWS,
    build_run_manifest,
    build_v2_comparison_report,
    check_promotion_gate,
    classify_annual_hydro_regimes,
    compute_annual_hydro_regimes,
    evaluate_predictions_table,
    export_v2_diagnostic_maps,
    run_eval_4b,
    tag_clay_bins,
    tag_season,
    tag_smap_outage,
)
from thesis_sm.eval.gpu_accumulators import (
    GPU9kmAccumulator,
    GPUPorosityAccumulator,
)
from thesis_sm.eval.metrics import (
    compute_9km_consistency,
    compute_core_metrics,
    compute_pixel_day_average_metrics,
    compute_porosity_violations,
    compute_psd1,
    compute_psd2,
)

__all__ = [
    "GPU9kmAccumulator",
    "GPUPorosityAccumulator",
    "SMAP_OUTAGE_WINDOWS",
    "Streaming9kmAccumulator",
    "StreamingPorosityAccumulator",
    "atomic_write_parquet",
    "build_run_manifest",
    "build_v2_comparison_report",
    "check_promotion_gate",
    "classify_annual_hydro_regimes",
    "compute_9km_consistency",
    "compute_annual_hydro_regimes",
    "compute_core_metrics",
    "compute_pixel_day_average_metrics",
    "compute_porosity_violations",
    "compute_psd1",
    "compute_psd2",
    "evaluate_predictions_table",
    "evaluate_raw_smap_baseline",
    "export_v2_diagnostic_maps",
    "load_enriched_ground_obs",
    "run_eval_4b",
    "tag_clay_bins",
    "tag_season",
    "tag_smap_outage",
]
