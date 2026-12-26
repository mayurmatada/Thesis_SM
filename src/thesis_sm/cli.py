"""Unified CLI for config-driven satellite export, processing, ground compilation, and verification."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from thesis_sm.config import load_config
from thesis_sm.data.audit import audit_timestamps
from thesis_sm.data.compile_dataset import compile_all, verify_compiled_dataset
from thesis_sm.data.downscale_dataset import patch_downscale_ground, prepare_downscale_dataset, verify_downscale_dataset
from thesis_sm.data.gee_export import export_all, summarize_tasks, sync_drive
from thesis_sm.data.ground_compile import compile_total_ground
from thesis_sm.data.ground_ismn import (
    compile_ismn_directory,
    compile_ismn_to_parquet,
    extract_ismn_zips,
)
from thesis_sm.data.process_satellite import process_all_satellite
from thesis_sm.data.registry import get_active_sources
from thesis_sm.grid import MasterGrid


def _cmd_info(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    grid = MasterGrid.from_config(cfg)
    h_pad, w_pad = grid.padded_shape(cfg.region.unet_pad_multiple)
    sources = get_active_sources(cfg)
    print(f"Region          : {cfg.region.name} (prefix={cfg.region.resolved_task_prefix()})")
    print(f"BBox (WGS84)    : {cfg.region.bbox}")
    print(f"CRS / Grid      : {grid.crs} | {grid.height} x {grid.width} @ {grid.resolution_m:.0f} m (pad -> {h_pad} x {w_pad})")
    print(f"Origin          : ({grid.origin_x:.1f}, {grid.origin_y:.1f})")
    print(f"Study Window    : {cfg.time.start_date} -> {cfg.time.end_date} ({len(cfg.time.years())} years)")
    print(f"ISMN Matching   : {cfg.time.ismn_match_policy} @ {cfg.time.target_utc_time} UTC")
    print(f"Active Datasets : {[s.name for s in sources]}")
    print(f"GEE Project     : {cfg.gee.resolved_project_id()} | Drive folder: {cfg.drive_folder}")
    print(f"ISMN Raw Dir    : {cfg.ismn_raw_dir} (exists={cfg.ismn_raw_dir.exists()})")
    print(f"Compiled Dir    : {cfg.compiled_dir} (exists={cfg.compiled_dir.exists()})")
    if cfg.compiled_dir.exists():
        for fname in (
            "static_1km.npy",
            "spatial_folds.npy",
            "dynamic_base.dat",
            "lst_recon_4a.dat",
            "ground_ismn_train.dat",
            "metadata.json",
            "scalers_4a.json",
            "scalers_4b.json",
        ):
            p = cfg.compiled_dir / fname
            print(f"  - {fname:<24s}: {'present' if p.exists() else 'missing'}")
        downscale_files = (
            "valid_land_mask.npy",
            "ground_train.dat",
            "ground_station_obs.parquet",
            "scalers.json",
            "metadata.json",
        )
        if cfg.downscale_dir.exists():
            print(f"Downscale Dir   : {cfg.downscale_dir}")
            for fname in downscale_files:
                p = cfg.downscale_dir / fname
                print(f"  - {fname:<28s}: {'present' if p.exists() else 'missing'}")


def _cmd_export_gee(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    export_all(
        cfg,
        datasets=args.datasets,
        dry_run=args.dry_run,
        authenticate=args.authenticate,
        force_authenticate=args.reauth,
    )


def _cmd_status_gee(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    res = summarize_tasks(
        cfg,
        limit=args.limit,
        authenticate=args.authenticate,
        force_authenticate=args.reauth,
    )
    print("Recent task states:", res["counts"])
    if res["failed"]:
        print("\nFailed tasks:")
        for item in res["failed"][:10]:
            print(f" - {item['description']} -> {item['error']}")


def _cmd_sync_drive(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    sync_drive(cfg, method=args.method, credentials_json=args.credentials)


def _cmd_process_satellite(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    process_all_satellite(cfg, datasets=args.datasets, overwrite=args.overwrite)


def _cmd_compile_ismn(args: argparse.Namespace) -> None:
    if args.config is not None:
        cfg = load_config(args.config)
        raw_dir = args.raw_dir if args.raw_dir is not None else cfg.ismn_raw_dir
        out_path = args.out if args.out is not None else cfg.ismn_parquet
        dataset_label = cfg.region.name
    else:
        if args.raw_dir is None or args.out is None:
            raise ValueError("compile-ismn requires either --config or both --raw-dir and --out.")
        raw_dir = args.raw_dir
        out_path = args.out
        dataset_label = "Shared"

    if args.extract_zips:
        extracted = extract_ismn_zips(raw_dir)
        print(f"Extracted {extracted} ISMN zip archive(s) under {raw_dir}")

    variables = ("sm", "ts") if args.surface_only else None
    max_depth_to_m = 0.15 if args.surface_only else None
    compile_ismn_directory(
        ismn_dir=raw_dir,
        out_path=out_path,
        dataset_label=dataset_label,
        variables=variables,
        max_depth_to_m=max_depth_to_m,
        workers=args.workers,
        overwrite=args.overwrite,
    )


def _cmd_compile_ground(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    compile_total_ground(cfg, overwrite=args.overwrite)


def _cmd_scrape_texmesonet(args: argparse.Namespace) -> None:
    import json
    from thesis_sm.data.ground_texmesonet import probe_texmesonet_schema, scrape_texmesonet_5cm

    if args.probe_only:
        report = probe_texmesonet_schema(networks=tuple(args.networks))
        print(json.dumps(report, indent=2, default=str))
        return

    window = None if args.full_day else (args.overpass_window_utc[0], args.overpass_window_utc[1])
    out = scrape_texmesonet_5cm(
        out_dir=args.out_dir,
        networks=tuple(args.networks),
        start_date=args.start_date,
        end_date=args.end_date,
        overpass_window_utc=window,
        workers=args.workers,
        smoke_test=args.smoke_test,
        overwrite=args.overwrite,
    )
    print(f"TexMesonet 5 cm Parquet saved: {out}")


def _cmd_audit_ground_coverage(args: argparse.Namespace) -> None:
    from thesis_sm.data.ground_coverage import (
        DEFAULT_CANDIDATE_BBOXES,
        load_shared_ground_catalog,
        parse_bbox_spec,
        render_coverage_report,
    )

    shared_dir: Path = args.shared_dir
    ismn_pq = args.ismn_parquet or (shared_dir / "ISMN_ground_data.parquet")
    ok_pq = args.ok_mesonet_parquet or (shared_dir / "Oklahoma_Mesonet" / "mesonet_soil_moisture_derived.parquet")
    txm_pq = args.texmesonet_parquet or (shared_dir / "TexMesonet" / "texmesonet_5cm.parquet")
    txm_meta_pq = shared_dir / "TexMesonet" / "texmesonet_stations.parquet"

    catalog = load_shared_ground_catalog(
        ismn_parquet=ismn_pq,
        ok_mesonet_parquet=ok_pq,
        texmesonet_parquet=txm_pq,
        excluded_networks=tuple(args.exclude_networks),
        texmesonet_stations_parquet=txm_meta_pq if txm_meta_pq.exists() else None,
    )

    if args.bbox:
        candidate_bboxes = dict(parse_bbox_spec(spec) for spec in args.bbox)
    else:
        candidate_bboxes = dict(DEFAULT_CANDIDATE_BBOXES)

    summary_path, map_path = render_coverage_report(
        catalog,
        candidate_bboxes,
        args.out_dir,
        block_size_km=args.block_size_km,
        snap_to_smap_9km=not args.no_snap_smap_9km,
    )
    print(f"Ground coverage summary: {summary_path}")
    print(f"Station map (PNG): {map_path}")
    print(f"Interactive station map (HTML): {args.out_dir / 'station_map.html'}")


def _cmd_compile_dataset(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    compile_all(cfg, overwrite=args.overwrite, recompute_scalers_4b=args.recompute_scalers_4b)


def _cmd_verify(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    verify_compiled_dataset(cfg, check_4b=args.check_4b)


def _cmd_audit_timestamps(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    audit_timestamps(cfg, output_json=args.output, show_progress=not args.no_progress)


def _cmd_prepare_downscale(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    prepare_downscale_dataset(cfg, overwrite=args.overwrite, show_progress=not args.no_progress)


def _cmd_patch_downscale_ground(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    patch_downscale_ground(cfg, show_progress=not args.no_progress)


def _cmd_verify_downscale(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    verify_downscale_dataset(cfg, show_progress=not args.no_progress)


def _cmd_eval_smap_baseline(args: argparse.Namespace) -> None:
    from thesis_sm.eval.baselines import evaluate_raw_smap_baseline
    from thesis_sm.modeling.config import load_experiment_config

    exp_cfg = load_experiment_config(args.config)
    evaluate_raw_smap_baseline(exp_cfg, overwrite=args.overwrite)


def _cmd_train_stage1_lgbm(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import load_experiment_config
    from thesis_sm.modeling.stage1_lgbm import run_stage1_lgbm

    exp_cfg = load_experiment_config(args.config)
    run_stage1_lgbm(
        exp_cfg,
        fold=args.fold,
        smoke_test=args.smoke_test,
        overwrite=args.overwrite,
        n_jobs=args.n_jobs,
        skip_maps=args.skip_maps,
    )


def _cmd_train_stage1_unet(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import load_experiment_config
    from thesis_sm.modeling.train_stage1 import run_stage1_unet

    exp_cfg = load_experiment_config(args.config)
    run_stage1_unet(
        exp_cfg,
        fold=args.fold,
        smoke_test=args.smoke_test,
        no_compile=args.no_compile,
        resume=args.resume,
        overwrite=args.overwrite,
        eval_only=args.eval_only,
        show_progress=not args.no_progress,
        launch_mlflow_ui=not args.no_mlflow_ui,
        mlflow_port=args.mlflow_port,
    )


def _cmd_train_stage2_unet(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import load_experiment_config
    from thesis_sm.modeling.train_stage2 import run_stage2_unet

    exp_cfg = load_experiment_config(args.config)
    run_stage2_unet(
        exp_cfg,
        fold=args.fold,
        mode=args.mode,
        smoke_test=args.smoke_test,
        no_compile=args.no_compile,
        resume=args.resume,
        overwrite=args.overwrite,
        eval_only=args.eval_only,
        epochs=args.epochs,
        lambda_mass=args.lambda_mass,
        lambda_anom=args.lambda_anom,
        show_progress=not args.no_progress,
        launch_mlflow_ui=not args.no_mlflow_ui,
        mlflow_port=args.mlflow_port,
    )


def _cmd_eval_4b(args: argparse.Namespace) -> None:
    from thesis_sm.eval.diagnostics import run_eval_4b

    run_eval_4b(run_dir=args.run_dir, config_path=args.config, output_json=args.output)


def _cmd_build_pixel_clim(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import load_experiment_config
    from thesis_sm.modeling.pixel_climatology import build_pixel_climatology

    exp_cfg = load_experiment_config(args.config)
    build_pixel_climatology(
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
        overwrite=args.overwrite,
        log_path=exp_cfg.runtime.progress_log_path,
    )


def _cmd_train_pixelz_lgbm(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import load_experiment_config
    from thesis_sm.modeling.pixelz_lgbm import run_pixelz_lgbm_baseline

    exp_cfg = load_experiment_config(args.config)
    extra_ch = tuple(args.extra_channels) if args.extra_channels else ()
    run_pixelz_lgbm_baseline(
        exp_cfg,
        overwrite=args.overwrite,
        n_jobs=args.n_jobs,
        extra_feature_channels=extra_ch,
    )


def _cmd_train_v2(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import load_experiment_config
    from thesis_sm.modeling.train_v2 import run_v2_experiment

    exp_cfg = load_experiment_config(args.config)
    if getattr(args, "region_config", None) is not None:
        from thesis_sm.modeling.config import apply_region_config_to_experiment

        apply_region_config_to_experiment(exp_cfg, args.region_config)
    if args.use_static_film is not None:
        exp_cfg.v2.use_static_film = bool(args.use_static_film)
    if args.use_spca is not None:
        exp_cfg.v2.use_spca = bool(args.use_spca)
    if args.spca_mode is not None:
        exp_cfg.v2.spca_mode = str(args.spca_mode)
    if exp_cfg.v2.spca_mode in ("network", "sensor_family", "sensor_family_v2"):
        if args.use_spca is None:
            exp_cfg.v2.use_spca = True
        elif args.use_spca == 0:
            raise ValueError("--spca-mode network/sensor_family/sensor_family_v2 cannot be combined with --use-spca 0")
    if args.lambda_mass_raw is not None:
        exp_cfg.v2.lambda_mass_raw = float(args.lambda_mass_raw)
    if args.min_r2_9km is not None:
        exp_cfg.v2.min_r2_9km = float(args.min_r2_9km)
    if args.epochs is not None:
        exp_cfg.v2.epochs = int(args.epochs)
    if args.seq_len is not None:
        exp_cfg.v2.seq_len = int(args.seq_len)
    if args.temporal_fusion is not None:
        exp_cfg.v2.temporal_fusion = str(args.temporal_fusion).strip().lower()
    if args.temporal_channel_set is not None:
        exp_cfg.v2.temporal_channel_set = str(args.temporal_channel_set).strip().lower()
    if args.temporal_channels is not None:
        exp_cfg.v2.temporal_channels = int(args.temporal_channels)
    if args.extra_channels is not None:
        exp_cfg.v2.extra_feature_channels = tuple(str(c) for c in args.extra_channels)
        if exp_cfg.v2.extra_feature_channels and exp_cfg.v2.extra_feature_dir is None:
            exp_cfg.v2.extra_feature_dir = exp_cfg.data.downscale_dir / "extra_features" / "mrms_precip"
        exp_cfg.v2.in_channels = 25 + len(exp_cfg.v2.extra_feature_channels)
    if args.film_mode is not None:
        exp_cfg.v2.film_mode = str(args.film_mode)
    if args.use_climate_prior is not None:
        exp_cfg.v2.use_climate_prior = bool(args.use_climate_prior)
    if args.porosity_head is not None:
        exp_cfg.v2.porosity_head_mode = str(args.porosity_head)
    if args.lambda_kge is not None:
        exp_cfg.v2.lambda_kge = float(args.lambda_kge)
    if args.tail_weight_alpha is not None:
        exp_cfg.v2.tail_weight_alpha = float(args.tail_weight_alpha)
    if getattr(args, "hardware", None) is not None:
        exp_cfg.runtime.hardware_profile = str(args.hardware)
    if getattr(args, "drive_sync_dir", None) is not None:
        exp_cfg.runtime.drive_sync_dir = Path(args.drive_sync_dir)
    if getattr(args, "tensorboard_dir", None) is not None:
        exp_cfg.runtime.tensorboard_dir = Path(args.tensorboard_dir)
    if getattr(args, "compile_override", None) is not None:
        exp_cfg.runtime.force_compile = bool(args.compile_override)

    run_v2_experiment(
        exp_cfg,
        mode=args.mode,
        fold=args.fold,
        smoke_test=args.smoke_test,
        resume=args.resume,
        overwrite=args.overwrite,
        show_progress=not args.no_progress,
        launch_mlflow_ui=not args.no_mlflow_ui,
        mlflow_port=args.mlflow_port,
        run_name_suffix=args.tag,
    )


def _cmd_train_v2_temporal_holdout(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import load_experiment_config
    from thesis_sm.modeling.temporal_holdout import run_temporal_holdout

    exp_cfg = load_experiment_config(args.config)
    run_temporal_holdout(
        exp_cfg,
        smoke_test=args.smoke_test,
        resume=args.resume,
        overwrite=args.overwrite,
        overwrite_preprocessing=args.overwrite_preprocessing,
        show_progress=not args.no_progress,
        launch_mlflow_ui=not args.no_mlflow_ui,
        mlflow_port=args.mlflow_port,
    )


def _cmd_build_phase5_report(args: argparse.Namespace) -> None:
    from thesis_sm.eval.diagnostics import build_v2_comparison_report, export_v2_diagnostic_maps
    from thesis_sm.modeling.config import load_experiment_config

    exp_cfg = load_experiment_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = build_v2_comparison_report(
        v2_run_dir=args.run_dir,
        out_json=out_dir / "exp00_v2_5fold_comparison.json",
        out_md=out_dir / "exp00_v2_5fold_comparison.md",
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
    )
    print(
        f"Phase 5 comparison report saved -> {(out_dir / 'exp00_v2_5fold_comparison.json').as_posix()} "
        f"(models={len(report.get('models', {}))}, gate_b_passed={report.get('gate_b_signoff', {}).get('gate_b_passed')})"
    )
    if not args.skip_maps:
        map_meta = export_v2_diagnostic_maps(
            exp_cfg=exp_cfg,
            checkpoints_dir=exp_cfg.data.checkpoints_dir,
            out_npz=out_dir / "diagnostic_maps_4regimes.npz",
            tag=args.tag,
        )
        print(
            f"Phase 5 4-regime maps saved -> {map_meta['npz_path']} "
            f"(folds={map_meta['n_folds_loaded']}, por_viol={map_meta['porosity_violations_mean_map'].get('frac_total_violation', float('nan')):.6f})"
        )


def _cmd_run_local(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    ow = args.overwrite
    process_all_satellite(cfg, overwrite=ow)
    compile_ismn_to_parquet(cfg, overwrite=ow)
    compile_total_ground(cfg, overwrite=ow)
    compile_all(cfg, overwrite=ow)
    verify_compiled_dataset(cfg, check_4b=False)


def _cmd_ingest_mrms(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.mrms_precip import ingest_mrms_qpe

    cfg = load_config(args.config)
    res = ingest_mrms_qpe(
        cfg,
        start_year=args.start_year,
        end_year=args.end_year,
        workers=args.workers,
        source_dir=args.source_dir,
        overwrite=args.overwrite,
    )
    print(f"MRMS ingest complete -> {res['out_dir']}", flush=True)


def _cmd_build_mrms_features(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.mrms_precip import build_mrms_feature_cache

    cfg = load_config(args.config)
    build_mrms_feature_cache(cfg, overwrite=args.overwrite)


def _cmd_verify_mrms_features(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.mrms_precip import verify_mrms_feature_cache

    cfg = load_config(args.config)
    verify_mrms_feature_cache(cfg)


def _cmd_build_exp01_report(args: argparse.Namespace) -> None:
    from thesis_sm.eval.diagnostics import build_exp01_ablation_report

    rep = build_exp01_ablation_report(
        ref_dir=args.ref_dir,
        exp01_dir=args.exp01_dir,
        out_dir=args.out_dir,
    )
    print(f"EXP-01 report complete ({len(rep['variants'])} variants) -> {args.out_dir or args.exp01_dir}", flush=True)


def _cmd_build_exp02_report(args: argparse.Namespace) -> None:
    from thesis_sm.eval.diagnostics import build_exp02_ablation_report

    rep = build_exp02_ablation_report(
        ref_dir=args.ref_dir,
        exp02_dir=args.exp02_dir,
        out_dir=args.out_dir,
    )
    print(f"EXP-02 report complete ({len(rep['variants'])} variants) -> {args.out_dir or args.exp02_dir}", flush=True)


def _cmd_build_extra_sidecars(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.extra_sidecars import build_all_extra_sidecars

    cfg = load_config(args.config)
    built = build_all_extra_sidecars(cfg, groups=args.groups, overwrite=args.overwrite)
    print(f"Built extra sidecars: { {k: str(v) for k, v in built.items()} }", flush=True)


def _cmd_static_gate(args: argparse.Namespace) -> None:
    import json
    import numpy as np
    from thesis_sm.eval.static_observability_gate import run_static_observability_gate

    rasters: dict[str, np.ndarray] = {}
    npy_path = Path(args.static_npy)
    if npy_path.exists():
        arr = np.load(npy_path)
        meta = json.loads((npy_path.parent / "meta.json").read_text(encoding="utf-8"))
        for i, cname in enumerate(meta["channel_names"]):
            rasters[str(cname)] = arr[i]
    rep = run_static_observability_gate(
        preds_dir=args.preds_dir,
        candidate_rasters=rasters,
        out_path=args.out,
        fdr_alpha=args.fdr_alpha,
    )
    if npy_path.parent.exists():
        import shutil
        sidecar_gate = npy_path.parent / "static_gate.json"
        if Path(args.out).resolve() != sidecar_gate.resolve():
            shutil.copy2(args.out, sidecar_gate)
    print(f"EXP-06-0 static gate passing ({len(rep['passing_channels'])}): {rep['passing_channels']}", flush=True)


def _cmd_pack_colab_bundle(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.extra_sidecars import pack_colab_bundle

    cfg = load_config(args.config)
    out = pack_colab_bundle(cfg, output_path=args.output, rclone_dest=args.rclone_dest)
    print(f"Packed Colab bundle -> {out}", flush=True)


def _cmd_pack_colab_step4a(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.extra_sidecars import pack_colab_step4a_bundle

    cfg = load_config(args.config)
    out = pack_colab_step4a_bundle(
        cfg,
        output_path=args.output,
        rclone_dest=args.rclone_dest,
        zstd_level=args.zstd_level,
    )
    size_mb = out.stat().st_size / (1024 ** 2)
    print(f"Packed Colab Step 4A bundle -> {out} ({size_mb:.1f} MB)", flush=True)


def _cmd_sync_colab_data(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.extra_sidecars import sync_colab_data_to_drive

    cfg = load_config(args.config)
    cmds = sync_colab_data_to_drive(cfg, rclone_dest=args.rclone_dest, dry_run=args.dry_run)
    if args.dry_run:
        for cmd in cmds:
            print(f"[DRY-RUN] {' '.join(cmd)}", flush=True)
    else:
        print(f"Synced uncompressed Colab data -> {args.rclone_dest}", flush=True)


def _cmd_train_exp05a_hybrid(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.config import resolve_region_data_paths
    from thesis_sm.modeling.exp05a_anomaly_lgbm import run_exp05a_anomaly_hybrid

    if args.downscale_dir is not None:
        downscale_dir: str | None = str(args.downscale_dir) if str(args.downscale_dir).strip() else None
    elif getattr(args, "region_config", None) is not None:
        downscale_dir = str(resolve_region_data_paths(args.region_config)["downscale_dir"])
    else:
        downscale_dir = "Data/Oklahoma/Compiled/downscale"
    rep = run_exp05a_anomaly_hybrid(
        preds_dir=args.preds_dir,
        downscale_dir=downscale_dir,
        out_dir=args.out_dir,
        n_jobs=args.n_jobs,
        features_dir=args.features_dir,
        region_config=args.region_config,
    )
    print(
        f"EXP-05A ({rep['n_features']} features): champ={rep['champ_ubrmse']:.5f} -> "
        f"hybrid={rep['hybrid_ubrmse']:.5f} (delta={rep['delta_ubrmse']:+.5f}, "
        f"CI95={[round(x, 5) for x in rep['delta_ubrmse_ci95']]}) | "
        f"within={rep['champ_within_ubrmse']:.5f} -> {rep['within_ubrmse']:.5f}",
        flush=True,
    )
    print(f"Chosen weights: {rep['chosen_weights']}", flush=True)
    for f_idx, fd in sorted(rep["fold_deltas"].items()):
        print(
            f"  Fold {f_idx}: champ={fd['champ_ubrmse']:.5f} hybrid={fd['hybrid_ubrmse']:.5f} "
            f"delta={fd['delta_ubrmse']:+.5f} (w={fd['weight']:.2f})",
            flush=True,
        )
    print("Top 10 features:", [f"{k}({v:.0f})" for k, v in rep["top_features"][:10]], flush=True)


def _cmd_batch_run(args: argparse.Namespace) -> None:
    from thesis_sm.modeling.batch_runner import run_batch_queue

    rows = run_batch_queue(
        sweep_yaml=args.config,
        hardware=args.hardware,
        drive_sync_dir=args.drive_sync_dir,
        enable_mlflow=not args.no_mlflow_ui,
        smoke_test=args.smoke_test,
        tensorboard_dir=None if args.no_tensorboard else args.tensorboard_dir,
        disable_tensorboard=bool(args.no_tensorboard),
        force_compile=args.compile_override,
        region_config=args.region_config,
    )
    print(f"Batch queue complete ({len(rows)} experiments)", flush=True)


def _cmd_train_step4a(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.modeling.step4a_lst import Step4ATrainConfig, run_step4a_pipeline

    region_cfg = load_config(args.config)
    train_cfg = Step4ATrainConfig(
        folds=tuple(int(f) for f in args.folds),
        epochs=int(args.epochs),
        batch_size=args.batch_size,
        hardware=args.hardware,
        base_ch=int(args.base_ch),
        crop_size=int(args.crop_size),
        tile_overlap=int(args.tile_overlap),
        crops_per_day=int(args.crops_per_day),
        smoke_test=bool(args.smoke_test),
        infer_only=bool(args.infer_only),
        run_inference=not bool(args.no_infer),
        enable_mlflow=not bool(args.no_mlflow),
        start_mlflow_ui=not bool(args.no_mlflow_ui),
        mlflow_port=int(args.mlflow_port),
        force_compile=args.compile_override,
        ckpt_dir=args.ckpt_dir,
        output_dir=args.output_dir,
        device=args.device,
    )
    if args.val_every_epochs is not None:
        train_cfg.val_every_epochs = int(args.val_every_epochs)
        train_cfg.auto_large_grid_tuning = False
    if args.max_val_days is not None:
        train_cfg.max_val_days = int(args.max_val_days)
    if args.n_unc_samples is not None:
        train_cfg.n_unc_samples = int(args.n_unc_samples)
    if args.unc_steps is not None:
        train_cfg.unc_steps = int(args.unc_steps)
    if args.mean_draws is not None:
        train_cfg.mean_draws = int(args.mean_draws)
    res = run_step4a_pipeline(region_cfg, train_cfg)
    print(
        f"Step 4A complete ({res['region']}, grid={res['grid_shape']}, profile={res['hardware_profile']}) -> "
        f"lst={res['lst_recon_path']} | scalers_4b={res['scalers_4b_path']}",
        flush=True,
    )


def _cmd_archive_region(args: argparse.Namespace) -> None:
    from thesis_sm.config import load_config
    from thesis_sm.data.archive_region import archive_region

    cfg = load_config(args.config)
    out_dir = args.out_dir or (Path("Archives") / cfg.region.name)
    res = archive_region(
        cfg,
        out_dir=out_dir,
        tiers=tuple(args.tiers),
        level=args.level,
        include_intermediates=bool(args.include_intermediates),
        include_raw_stm=bool(args.include_raw_stm),
        keep_checkpoints=tuple(args.keep_checkpoints),
        dry_run=bool(args.dry_run),
        overwrite=bool(args.overwrite),
    )
    prefix = "[DRY RUN] " if res["dry_run"] else ""
    print(f"{prefix}Archive summary for {res['region']} -> {res['out_dir']}", flush=True)
    for fname, meta in res["bundles"].items():
        if res["dry_run"]:
            mb = meta["uncompressed_bytes"] / (1024 * 1024)
            print(f"  {fname} ({meta['tier']}): {meta['member_count']} files, {mb:.2f} MiB raw", flush=True)
        else:
            raw_mb = meta["uncompressed_bytes"] / (1024 * 1024)
            zst_mb = meta["size_bytes"] / (1024 * 1024)
            print(
                f"  {fname} ({meta['tier']}): {meta['member_count']} files, "
                f"{raw_mb:.2f} MiB -> {zst_mb:.2f} MiB zst | sha256={meta['sha256'][:12]}...",
                flush=True,
            )


def _cmd_restore_region(args: argparse.Namespace) -> None:
    from thesis_sm.data.archive_region import restore_region

    res = restore_region(
        archive_dir=args.archive_dir,
        target_root=args.target_root,
        tiers=tuple(args.tiers),
        region_name=args.region,
    )
    print(f"Restored {len(res['restored'])} bundle(s) into {res['target_root']}", flush=True)
    for fname, meta in res["restored"].items():
        print(
            f"  {fname} ({meta['tier']}): {meta['member_count']} files | sha256={meta['sha256'][:12]}...",
            flush=True,
        )


def _cmd_stream_process(args: argparse.Namespace) -> None:
    from thesis_sm.data.stream_pipeline import stream_process_regions

    primary_cfg = load_config(args.config)
    extra_cfgs = [load_config(p) for p in (args.extra_regions or [])]
    res = stream_process_regions(
        primary_cfg=primary_cfg,
        extra_cfgs=extra_cfgs,
        source_remote=args.source_remote,
        scratch_raw_dir=args.scratch_raw_dir,
        stages=args.stages,
        sidecar_groups=tuple(args.sidecar_groups),
        with_mrms=bool(args.with_mrms),
        mrms_workers=int(args.mrms_workers),
        prune_intermediate=bool(args.prune_intermediate),
        upload_dest=args.upload_dest,
        compress_upload=bool(args.compress_upload),
        zstd_level=int(args.zstd_level),
        rclone_transfers=int(args.rclone_transfers),
        overwrite=bool(args.overwrite),
        dry_run=bool(args.dry_run),
    )
    print(f"Stream-process complete: {res}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="thesis-sm", description="Config-driven SMAP downscaling data pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_cfg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, required=True, help="Path to region YAML config")

    p_info = sub.add_parser("info", help="Print resolved grid, dates, datasets, and file status")
    add_cfg(p_info)
    p_info.set_defaults(func=_cmd_info)

    p_exp = sub.add_parser("export-gee", help="Submit resumable GEE export tasks (or preview with --dry-run)")
    add_cfg(p_exp)
    p_exp.add_argument("--datasets", nargs="+", default=None, help="Subset of dataset names to export")
    p_exp.add_argument("--dry-run", action="store_true", help="Print planned tasks without contacting GEE")
    p_exp.add_argument("--authenticate", action="store_true", help="Run notebook GEE auth if uninitialized")
    p_exp.add_argument("--reauth", action="store_true", help="Force fresh GEE login to switch Google accounts")
    p_exp.set_defaults(func=_cmd_export_gee)

    p_st = sub.add_parser("status-gee", help="Summarize recent GEE batch tasks")
    add_cfg(p_st)
    p_st.add_argument("--limit", type=int, default=120)
    p_st.add_argument("--authenticate", action="store_true")
    p_st.add_argument("--reauth", action="store_true", help="Force fresh GEE login to switch Google accounts")
    p_st.set_defaults(func=_cmd_status_gee)

    p_sync = sub.add_parser("sync-drive", help="Download GEE Drive exports to Raw/ via rclone or Drive API")
    add_cfg(p_sync)
    p_sync.add_argument("--method", choices=["rclone", "api"], default="rclone")
    p_sync.add_argument("--credentials", type=Path, default=None, help="OAuth client credentials.json for --method api")
    p_sync.set_defaults(func=_cmd_sync_drive)

    p_proc = sub.add_parser("process-satellite", help="Reproject Raw GeoTIFFs -> Processed NetCDFs & Static TIFs")
    add_cfg(p_proc)
    p_proc.add_argument("--datasets", nargs="+", default=None)
    p_proc.add_argument("--overwrite", action="store_true")
    p_proc.set_defaults(func=_cmd_process_satellite)

    p_ismn = sub.add_parser("compile-ismn", help="Scan ISMN .stm files -> ISMN_ground_data.parquet")
    p_ismn.add_argument("--config", type=Path, default=None, help="Path to region YAML config")
    p_ismn.add_argument("--raw-dir", type=Path, default=None, help="Standalone raw ISMN directory (.stm / .zip)")
    p_ismn.add_argument("--out", type=Path, default=None, help="Standalone output Parquet path")
    p_ismn.add_argument(
        "--surface-only",
        action="store_true",
        help="Filter to surface sm/ts probes (depth_to_m <= 0.15)",
    )
    p_ismn.add_argument("--workers", type=int, default=4, help="Parallel worker threads for .stm parsing")
    p_ismn.add_argument(
        "--extract-zips",
        action="store_true",
        help="Safely unpack any .zip archives under the raw directory first",
    )
    p_ismn.add_argument("--overwrite", action="store_true")
    p_ismn.set_defaults(func=_cmd_compile_ismn)

    p_grd = sub.add_parser("compile-ground", help="Compile ISMN (+ optional holdouts) -> Total_ground.parquet")
    add_cfg(p_grd)
    p_grd.add_argument("--overwrite", action="store_true")
    p_grd.set_defaults(func=_cmd_compile_ground)

    p_txm = sub.add_parser("scrape-texmesonet", help="Scrape TexMesonet (TWDB + WTM) 5 cm SM/TS from public S3")
    p_txm.add_argument("--out-dir", type=Path, default=Path("Data/Shared/Ground_SM/TexMesonet"))
    p_txm.add_argument("--networks", nargs="+", default=["TWDB", "WTM"], choices=["TWDB", "WTM"])
    p_txm.add_argument("--start-date", default="2016-01-01")
    p_txm.add_argument("--end-date", default="2025-12-31")
    p_txm.add_argument("--overpass-window-utc", nargs=2, default=["10:00", "16:00"], metavar=("START", "END"))
    p_txm.add_argument("--full-day", action="store_true", help="Keep all 24h rows instead of filtering to overpass window")
    p_txm.add_argument("--workers", type=int, default=6)
    p_txm.add_argument("--probe-only", action="store_true", help="Inspect S3 folders and 10 KB sample CSVs without scraping")
    p_txm.add_argument("--smoke-test", action="store_true", help="Scrape a tiny 1-2 file sample per network")
    p_txm.add_argument("--overwrite", action="store_true")
    p_txm.set_defaults(func=_cmd_scrape_texmesonet)

    p_aud_cov = sub.add_parser(
        "audit-ground-coverage",
        help="Audit shared 5 cm ground station coverage and evaluate candidate bounding boxes",
    )
    p_aud_cov.add_argument("--shared-dir", type=Path, default=Path("Data/Shared/Ground_SM"))
    p_aud_cov.add_argument("--ismn-parquet", type=Path, default=None)
    p_aud_cov.add_argument("--ok-mesonet-parquet", type=Path, default=None)
    p_aud_cov.add_argument("--texmesonet-parquet", type=Path, default=None)
    p_aud_cov.add_argument(
        "--bbox",
        nargs="+",
        default=None,
        metavar="NAME=W,S,E,N",
        help="Candidate bounding boxes as name=west,south,east,north",
    )
    p_aud_cov.add_argument("--block-size-km", type=int, default=40)
    p_aud_cov.add_argument("--exclude-networks", nargs="+", default=["PBO_H2O", "COSMOS"])
    p_aud_cov.add_argument(
        "--no-snap-smap-9km",
        action="store_true",
        help="Disable automatic outward snapping of candidate bboxes to SMAP 9 km pixel edges",
    )
    p_aud_cov.add_argument("--out-dir", type=Path, default=Path("Outputs/ground_coverage"))
    p_aud_cov.set_defaults(func=_cmd_audit_ground_coverage)

    p_cmp = sub.add_parser("compile-dataset", help="Compile NetCDFs + ground targets -> Compiled memmaps & scalers")
    add_cfg(p_cmp)
    p_cmp.add_argument("--overwrite", action="store_true")
    p_cmp.add_argument("--recompute-scalers-4b", action="store_true")
    p_cmp.set_defaults(func=_cmd_compile_dataset)

    p_s4a = sub.add_parser(
        "train-step4a",
        help="Train/infer region-portable Step 4A Rectified Flow LST reconstruction -> lst_recon_4a.dat & scalers_4b.json",
    )
    add_cfg(p_s4a)
    p_s4a.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="Spatial folds to train/ensemble")
    p_s4a.add_argument("--epochs", type=int, default=35, help="Max epochs per fold")
    p_s4a.add_argument("--batch-size", default="auto", help="Micro-batch size or 'auto' for hardware profile")
    p_s4a.add_argument(
        "--hardware",
        choices=["auto", "rtx_4gb", "gpu_12gb", "colab_t4", "colab_l4", "colab_a100_g4", "cpu"],
        default="auto",
    )
    p_s4a.add_argument("--base-ch", type=int, default=64, help="U-Net base channels (default 64)")
    p_s4a.add_argument("--ckpt-dir", type=Path, default=None, help="Override Step 4A checkpoint directory")
    p_s4a.add_argument("--output-dir", type=Path, default=None, help="Override Step 4A output/MLflow directory")
    p_s4a.add_argument("--device", default=None, help="Optional torch device override (e.g. cpu, cuda)")
    p_s4a.add_argument("--smoke-test", action="store_true", help="Fast 1-fold, 1-epoch smoke test + inference")
    p_s4a.add_argument("--infer-only", action="store_true", help="Skip training and run full-map inference + scalers_4b")
    p_s4a.add_argument("--no-infer", action="store_true", help="Train only; skip full-map inference")
    p_s4a.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    p_s4a.add_argument("--no-mlflow-ui", action="store_true", help="Do not auto-start local MLflow UI")
    p_s4a.add_argument("--mlflow-port", type=int, default=5000, help="MLflow UI port")
    p_s4a.add_argument(
        "--compile",
        dest="compile_override",
        action="store_true",
        default=None,
        help="Force-enable torch.compile on CUDA",
    )
    p_s4a.add_argument(
        "--no-compile",
        dest="compile_override",
        action="store_false",
        help="Force-disable torch.compile",
    )
    p_s4a.add_argument("--crop-size", type=int, default=256, help="Spatial crop/tile size for large grids (0 disables)")
    p_s4a.add_argument("--tile-overlap", type=int, default=64, help="Sliding-window overlap for tiled inference")
    p_s4a.add_argument("--crops-per-day", type=int, default=2, help="Random spatial crops per training day when cropped")
    p_s4a.add_argument("--val-every-epochs", type=int, default=None, help="Override validation frequency (epochs)")
    p_s4a.add_argument("--max-val-days", type=int, default=None, help="Cap validation days per epoch (0 = all)")
    p_s4a.add_argument("--n-unc-samples", type=int, default=None, help="Override inference uncertainty sample count")
    p_s4a.add_argument("--unc-steps", type=int, default=None, help="Override inference ODE steps")
    p_s4a.add_argument("--mean-draws", type=int, default=None, help="Override posterior mean draw count")
    p_s4a.set_defaults(func=_cmd_train_step4a)

    p_run = sub.add_parser("run-local", help="Run full local pipeline: satellite -> ISMN -> ground -> compile -> verify")
    add_cfg(p_run)
    p_run.add_argument("--overwrite", action="store_true")
    p_run.set_defaults(func=_cmd_run_local)

    p_ver = sub.add_parser("verify", help="Run read-only integrity checks on Compiled/ artifacts")
    add_cfg(p_ver)
    p_ver.add_argument("--check-4b", action="store_true", help="Also verify Step 4A lst_recon_4a.dat & scalers_4b.json")
    p_ver.set_defaults(func=_cmd_verify)

    p_aud = sub.add_parser("audit-timestamps", help="Audit raw SMAP L4 UTC timestamps and ground matching policies")
    add_cfg(p_aud)
    p_aud.add_argument("--output", type=Path, default=None, help="Optional output JSON report path")
    p_aud.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    p_aud.set_defaults(func=_cmd_audit_timestamps)

    p_prep = sub.add_parser(
        "prepare-downscale",
        help="Prepare downscaling ground targets, valid mask, and fold scalers under Compiled/downscale/",
    )
    add_cfg(p_prep)
    p_prep.add_argument("--overwrite", action="store_true")
    p_prep.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    p_prep.set_defaults(func=_cmd_prepare_downscale)

    p_patch = sub.add_parser(
        "patch-downscale-ground",
        help="Live-patch ground_station_obs.parquet, ground_train.dat, and metadata.json without rebuilding scalers",
    )
    add_cfg(p_patch)
    p_patch.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    p_patch.set_defaults(func=_cmd_patch_downscale_ground)

    p_vds = sub.add_parser(
        "verify-downscale",
        help="Run downscale dataset integrity, NaN, scaler, and base-file safety checks",
    )
    add_cfg(p_vds)
    p_vds.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    p_vds.set_defaults(func=_cmd_verify_downscale)

    p_smap_bl = sub.add_parser(
        "eval-smap-baseline",
        help="Evaluate raw 9 km SMAP L4 baseline across all 5 outer spatial folds",
    )
    add_cfg(p_smap_bl)
    p_smap_bl.add_argument("--overwrite", action="store_true")
    p_smap_bl.set_defaults(func=_cmd_eval_smap_baseline)

    p_s1_lgbm = sub.add_parser(
        "train-stage1-lgbm",
        help="Train fold-strict Stage 1 LightGBM 9 km -> 1 km residual proxy",
    )
    add_cfg(p_s1_lgbm)
    p_s1_lgbm.add_argument("--fold", type=int, default=None, help="Optional single outer fold (0..4)")
    p_s1_lgbm.add_argument("--smoke-test", action="store_true", help="Run a fast synthetic/subset smoke pass")
    p_s1_lgbm.add_argument("--overwrite", action="store_true")
    p_s1_lgbm.add_argument("--n-jobs", type=int, default=None, help="Override LightGBM thread count")
    p_s1_lgbm.add_argument("--skip-maps", action="store_true", help="Skip generating PNG sanity maps")
    p_s1_lgbm.set_defaults(func=_cmd_train_stage1_lgbm)

    p_s1_unet = sub.add_parser(
        "train-stage1-unet",
        help="Run Stage 1 dense proxy U-Net pretraining and zero-shot evaluation",
    )
    add_cfg(p_s1_unet)
    p_s1_unet.add_argument("--fold", type=int, default=None, help="Optional single outer spatial CV fold (0..4)")
    p_s1_unet.add_argument("--smoke-test", action="store_true", help="Run a fast VRAM/loss smoke test")
    p_s1_unet.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    p_s1_unet.add_argument("--resume", action="store_true", help="Resume from last.pt if present")
    p_s1_unet.add_argument("--overwrite", action="store_true", help="Overwrite completed checkpoints")
    p_s1_unet.add_argument("--eval-only", action="store_true", help="Skip training and score existing best.pt checkpoints")
    p_s1_unet.add_argument("--no-progress", action="store_true", help="Disable live tqdm progress bars")
    p_s1_unet.add_argument("--no-mlflow-ui", action="store_true", help="Do not auto-launch the MLflow UI web server")
    p_s1_unet.add_argument(
        "--mlflow-port",
        type=int,
        default=5000,
        help="Port for MLflow UI links and auto-launch (default: 5000)",
    )
    p_s1_unet.set_defaults(func=_cmd_train_stage1_unet)

    p_s2_unet = sub.add_parser(
        "train-stage2-unet",
        help="Run Stage 2 sparse ground fine-tuning (inner_val, inner_sweep, or refit)",
    )
    add_cfg(p_s2_unet)
    p_s2_unet.add_argument("--fold", type=int, default=None, help="Optional outer spatial CV fold (0..4)")
    p_s2_unet.add_argument(
        "--mode",
        choices=["inner_val", "inner_sweep", "refit"],
        default="refit",
        help="Stage 2 mode: inner validation, 9-config inner sweep, or full 4-fold outer refit",
    )
    p_s2_unet.add_argument("--smoke-test", action="store_true", help="Run a fast VRAM/loss smoke test")
    p_s2_unet.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    p_s2_unet.add_argument("--resume", action="store_true", help="Resume from last.pt / partial sweep if present")
    p_s2_unet.add_argument("--overwrite", action="store_true", help="Overwrite completed checkpoints")
    p_s2_unet.add_argument("--eval-only", action="store_true", help="Skip training and score existing Stage 2 checkpoints")
    p_s2_unet.add_argument("--epochs", type=int, default=None, help="Override Stage 2 epoch budget")
    p_s2_unet.add_argument("--lambda-mass", type=float, default=None, help="Override Stage 2 lambda_mass weight")
    p_s2_unet.add_argument("--lambda-anom", type=float, default=None, help="Override Stage 2 lambda_anom weight")
    p_s2_unet.add_argument("--no-progress", action="store_true", help="Disable live tqdm progress bars")
    p_s2_unet.add_argument("--no-mlflow-ui", action="store_true", help="Do not auto-launch the MLflow UI web server")
    p_s2_unet.add_argument(
        "--mlflow-port",
        type=int,
        default=5000,
        help="Port for MLflow UI links and auto-launch (default: 5000)",
    )
    p_s2_unet.set_defaults(func=_cmd_train_stage2_unet)

    p_e4b = sub.add_parser(
        "eval-4b",
        help="Compute full Step 4B core, network, PSD1/PSD2, and stratified diagnostics",
    )
    p_e4b.add_argument("--run-dir", type=Path, required=True, help="Directory with preds_fold_*.parquet")
    p_e4b.add_argument("--config", type=Path, default=None, help="Optional experiment YAML for clay/LST enrichment")
    p_e4b.add_argument("--output", type=Path, default=None, help="Optional output JSON report path")
    p_e4b.set_defaults(func=_cmd_eval_4b)

    p_clim = sub.add_parser(
        "build-pixel-clim",
        help="Compute unsupervised per-pixel climatology stats (mean/std) for Pixel-Z normalization",
    )
    add_cfg(p_clim)
    p_clim.add_argument("--overwrite", action="store_true")
    p_clim.set_defaults(func=_cmd_build_pixel_clim)

    p_pz_lgbm = sub.add_parser(
        "train-pixelz-lgbm",
        help="Train & score zero-fingerprint 1d and 14d Pixel-Z LightGBM baselines across 5-fold CV",
    )
    add_cfg(p_pz_lgbm)
    p_pz_lgbm.add_argument("--overwrite", action="store_true")
    p_pz_lgbm.add_argument("--n-jobs", type=int, default=4)
    p_pz_lgbm.add_argument("--extra-channels", nargs="+", default=None, help="Optional sidecar channels")
    p_pz_lgbm.set_defaults(func=_cmd_train_pixelz_lgbm)

    p_v2 = sub.add_parser(
        "train-v2",
        help="Train & evaluate EXP-00 v2 end-to-end models (local_res_attn_unet / hydro_st_net)",
    )
    add_cfg(p_v2)
    p_v2.add_argument("--mode", choices=["inner_val", "screen", "cv5"], default="inner_val")
    p_v2.add_argument("--fold", type=int, default=None)
    p_v2.add_argument("--smoke-test", action="store_true")
    p_v2.add_argument("--resume", action="store_true")
    p_v2.add_argument("--overwrite", action="store_true")
    p_v2.add_argument("--epochs", type=int, default=None)
    p_v2.add_argument("--use-static-film", type=int, choices=[0, 1], default=None)
    p_v2.add_argument("--use-spca", type=int, choices=[0, 1], default=None)
    p_v2.add_argument("--spca-mode", choices=["binary", "network", "sensor_family", "sensor_family_v2"], default=None)
    p_v2.add_argument(
        "--region-config",
        type=Path,
        default=None,
        help="Optional region PipelineConfig YAML to override compiled/downscale/sidecar paths",
    )
    p_v2.add_argument("--lambda-mass-raw", type=float, default=None)
    p_v2.add_argument("--min-r2-9km", type=float, default=None)
    p_v2.add_argument("--tag", type=str, default="", help="Optional suffix for checkpoint/output/MLflow names")
    p_v2.add_argument("--seq-len", type=int, default=None, help="Override temporal sequence length L")
    p_v2.add_argument(
        "--temporal-fusion",
        choices=["dual", "bottleneck", "fullres"],
        default=None,
        help="Override temporal fusion mode for local_res_attn_unet_tcn",
    )
    p_v2.add_argument(
        "--temporal-channel-set",
        choices=["hydro_core", "smap_only", "weather_lst", "all"],
        default=None,
        help="Override temporal channel subset for local_res_attn_unet_tcn",
    )
    p_v2.add_argument("--temporal-channels", type=int, default=None, help="Override TCN hidden channels")
    p_v2.add_argument("--extra-channels", nargs="+", default=None, help="Override extra sidecar channels")
    p_v2.add_argument("--film-mode", choices=["pre_norm", "post_norm_dual"], default=None)
    p_v2.add_argument("--use-climate-prior", type=int, choices=[0, 1], default=None)
    p_v2.add_argument("--porosity-head", choices=["sigmoid", "linear_clamped", "temp_sigmoid"], default=None)
    p_v2.add_argument("--lambda-kge", type=float, default=None)
    p_v2.add_argument("--tail-weight-alpha", type=float, default=None)
    p_v2.add_argument(
        "--hardware",
        choices=["auto", "rtx_4gb", "gpu_12gb", "colab_t4", "colab_l4", "colab_a100_g4", "cpu", "none"],
        default=None,
        help="Override hardware auto-detection profile",
    )
    p_v2.add_argument("--drive-sync-dir", type=Path, default=None, help="Optional Google Drive sync directory")
    p_v2.add_argument("--tensorboard-dir", type=Path, default=None, help="Optional TensorBoard root log directory")
    p_v2.add_argument(
        "--compile",
        dest="compile_override",
        action="store_true",
        default=None,
        help="Force-enable torch.compile regardless of hardware profile",
    )
    p_v2.add_argument(
        "--no-compile",
        dest="compile_override",
        action="store_false",
        help="Force-disable torch.compile regardless of hardware profile",
    )
    p_v2.add_argument("--no-progress", action="store_true")
    p_v2.add_argument("--no-mlflow-ui", action="store_true")
    p_v2.add_argument("--mlflow-port", type=int, default=5000)
    p_v2.set_defaults(func=_cmd_train_v2)

    p_temporal = sub.add_parser(
        "train-v2-temporal-holdout",
        help="Train the locked EXP-00 v2 champion on 2015–2024 and test once on 2025",
    )
    add_cfg(p_temporal)
    p_temporal.add_argument("--smoke-test", action="store_true")
    p_temporal.add_argument("--resume", action="store_true")
    p_temporal.add_argument("--overwrite", action="store_true")
    p_temporal.add_argument("--overwrite-preprocessing", action="store_true")
    p_temporal.add_argument("--no-progress", action="store_true")
    p_temporal.add_argument("--no-mlflow-ui", action="store_true")
    p_temporal.add_argument("--mlflow-port", type=int, default=5000)
    p_temporal.set_defaults(func=_cmd_train_v2_temporal_holdout)

    p_p5 = sub.add_parser(
        "build-phase5-report",
        help="Build full Phase 5 Gate B comparison JSON/Markdown and 4-regime diagnostic maps",
    )
    add_cfg(p_p5)
    p_p5.add_argument("--run-dir", type=Path, required=True, help="v2 cv5 run directory (with preds_fold_*.parquet)")
    p_p5.add_argument("--out-dir", type=Path, default=Path("Outputs/Step4B/exp00_v2"), help="Output directory for Phase 5 bundle")
    p_p5.add_argument("--tag", type=str, default="_film_spca", help="Checkpoint suffix tag (default: _film_spca)")
    p_p5.add_argument("--skip-maps", action="store_true", help="Skip exporting 4-regime 1 km diagnostic maps")
    p_p5.set_defaults(func=_cmd_build_phase5_report)

    p_mrms_in = sub.add_parser(
        "ingest-mrms",
        help="Ingest NOAA MRMS 1 km QPE (06H, 24H, 72H at 13:00 UTC) into yearly NetCDFs",
    )
    add_cfg(p_mrms_in)
    p_mrms_in.add_argument("--start-year", type=int, default=None)
    p_mrms_in.add_argument("--end-year", type=int, default=None)
    p_mrms_in.add_argument("--workers", type=int, default=4)
    p_mrms_in.add_argument("--source-dir", type=Path, default=None)
    p_mrms_in.add_argument("--overwrite", action="store_true")
    p_mrms_in.set_defaults(func=_cmd_ingest_mrms)

    p_mrms_b = sub.add_parser(
        "build-mrms-features",
        help="Build zero-overwrite MRMS 1 km fp16 sidecar cache and fold-strict scalers",
    )
    add_cfg(p_mrms_b)
    p_mrms_b.add_argument("--overwrite", action="store_true")
    p_mrms_b.set_defaults(func=_cmd_build_mrms_features)

    p_mrms_v = sub.add_parser(
        "verify-mrms-features",
        help="Verify MRMS 1 km sidecar cache, fold-strict scalers, and Daymet correlation",
    )
    add_cfg(p_mrms_v)
    p_mrms_v.set_defaults(func=_cmd_verify_mrms_features)

    p_e01 = sub.add_parser(
        "build-exp01-report",
        help="Compare EXP-01 variants against EXP-00 v2 cv5_film_spca_sfam reference",
    )
    add_cfg(p_e01)
    p_e01.add_argument(
        "--ref-dir",
        type=Path,
        default=Path("Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam"),
    )
    p_e01.add_argument("--exp01-dir", type=Path, default=Path("Outputs/Step4B/exp01"))
    p_e01.add_argument("--out-dir", type=Path, default=None)
    p_e01.set_defaults(func=_cmd_build_exp01_report)

    p_e02 = sub.add_parser(
        "build-exp02-report",
        help="Compare EXP-02 temporal-TCN variants against EXP-00 v2 cv5_film_spca_sfam reference",
    )
    add_cfg(p_e02)
    p_e02.add_argument(
        "--ref-dir",
        type=Path,
        default=Path("Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam"),
    )
    p_e02.add_argument("--exp02-dir", type=Path, default=Path("Outputs/Step4B/exp02"))
    p_e02.add_argument("--out-dir", type=Path, default=None)
    p_e02.set_defaults(func=_cmd_build_exp02_report)

    p_ex_sc = sub.add_parser(
        "build-extra-sidecars",
        help="Build zero-overwrite extra feature sidecars (G1..G4) under Compiled/downscale/extra_features/",
    )
    add_cfg(p_ex_sc)
    p_ex_sc.add_argument("--groups", nargs="+", choices=["G1", "G2", "G3", "G4"], default=None)
    p_ex_sc.add_argument("--overwrite", action="store_true")
    p_ex_sc.set_defaults(func=_cmd_build_extra_sidecars)

    p_sg = sub.add_parser(
        "static-gate",
        help="Run EXP-06-0 static observability gate (ExtraTrees + Spearman BH-FDR)",
    )
    p_sg.add_argument("--preds-dir", type=Path, default=Path("Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam"))
    p_sg.add_argument("--static-npy", type=Path, default=Path("Data/Oklahoma/Compiled/downscale/extra_features/static_hydro_subsurface/static_hydro_subsurface.npy"))
    p_sg.add_argument("--out", type=Path, default=Path("Outputs/Step4B/diagnostics/exp06_0_static_gate.json"))
    p_sg.add_argument("--fdr-alpha", type=float, default=0.05)
    p_sg.set_defaults(func=_cmd_static_gate)

    p_pack = sub.add_parser(
        "pack-colab-bundle",
        help="Pack downscale/ (excluding proxies/), static_1km.npy, spatial_folds.npy, metadata.json into .tar/.tar.zst",
    )
    add_cfg(p_pack)
    p_pack.add_argument("--output", type=Path, default=Path("Data/Oklahoma/colab_bundle.tar"))
    p_pack.add_argument("--rclone-dest", type=str, default=None)
    p_pack.set_defaults(func=_cmd_pack_colab_bundle)

    p_pack4a = sub.add_parser(
        "pack-colab-step4a",
        help="Pack minimal Step 4A Compiled/ inputs (metadata, static, folds, scalers_4a, dynamic_base) into .tar.zst",
    )
    add_cfg(p_pack4a)
    p_pack4a.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output archive path (default: Data/<region>/colab_step4a_bundle.tar.zst)",
    )
    p_pack4a.add_argument("--rclone-dest", type=str, default=None)
    p_pack4a.add_argument("--zstd-level", type=int, default=3)
    p_pack4a.set_defaults(func=_cmd_pack_colab_step4a)

    p_sync_colab = sub.add_parser(
        "sync-colab-data",
        help="Sync uncompressed Compiled/ (excluding downscale/proxies/) directly to Google Drive via rclone",
    )
    add_cfg(p_sync_colab)
    p_sync_colab.add_argument("--rclone-dest", type=str, default="gdrive:Thesis_SM_Data/Compiled")
    p_sync_colab.add_argument("--dry-run", action="store_true")
    p_sync_colab.set_defaults(func=_cmd_sync_colab_data)

    p_e05a = sub.add_parser(
        "train-exp05a-hybrid",
        help="Train 5-fold EXP-05A decomposed anomaly LightGBM hybrid",
    )
    p_e05a.add_argument("--preds-dir", type=Path, default=Path("Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam"))
    p_e05a.add_argument(
        "--region-config",
        type=Path,
        default=None,
        help="Optional region PipelineConfig YAML to resolve downscale_dir",
    )
    p_e05a.add_argument("--downscale-dir", type=str, default=None)
    p_e05a.add_argument("--features-dir", type=Path, default=None, help="Optional directory of enriched preds_fold_*.parquet supplying pre-extracted compiled channels")
    p_e05a.add_argument("--out-dir", type=Path, default=Path("Outputs/Step4B/exp05a"))
    p_e05a.add_argument("--n-jobs", type=int, default=4)
    p_e05a.set_defaults(func=_cmd_train_exp05a_hybrid)

    p_br = sub.add_parser(
        "batch-run",
        help="Run Colab/local Mega-Model sweep queue with Fold 0+1 gate, resume, and Drive sync",
    )
    p_br.add_argument("--config", type=Path, default=Path("configs/colab_mega_sweep.yaml"))
    p_br.add_argument(
        "--region-config",
        type=Path,
        default=None,
        help="Optional region PipelineConfig YAML to override compiled/downscale/sidecar paths",
    )
    p_br.add_argument(
        "--hardware",
        choices=["auto", "rtx_4gb", "gpu_12gb", "colab_t4", "colab_l4", "colab_a100_g4", "cpu", "none"],
        default="auto",
    )
    p_br.add_argument("--drive-sync-dir", type=Path, default=None)
    p_br.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=None,
        help="TensorBoard root logdir (defaults to sweep YAML `tensorboard_dir` if set)",
    )
    p_br.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard event logging")
    p_br.add_argument(
        "--compile",
        dest="compile_override",
        action="store_true",
        default=None,
        help="Force-enable torch.compile regardless of hardware profile",
    )
    p_br.add_argument(
        "--no-compile",
        dest="compile_override",
        action="store_false",
        help="Force-disable torch.compile regardless of hardware profile",
    )
    p_br.add_argument("--smoke-test", action="store_true")
    p_br.add_argument("--no-mlflow-ui", action="store_true")
    p_br.set_defaults(func=_cmd_batch_run)

    p_arch = sub.add_parser(
        "archive-region",
        help="Pack finished region artifacts into verified .tar.zst master bundles",
    )
    add_cfg(p_arch)
    p_arch.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: Archives/<region>)")
    p_arch.add_argument(
        "--tiers",
        nargs="+",
        choices=["training", "ground", "raw_satellite", "legacy_checkpoints"],
        default=["training", "ground", "raw_satellite"],
    )
    p_arch.add_argument("--level", type=int, default=6, help="Zstandard compression level (1-22)")
    p_arch.add_argument("--include-intermediates", action="store_true")
    p_arch.add_argument("--include-raw-stm", action="store_true")
    p_arch.add_argument("--keep-checkpoints", nargs="*", default=["P5_mega48_mrms_sar_swir_reg"])
    p_arch.add_argument("--dry-run", action="store_true")
    p_arch.add_argument("--overwrite", action="store_true")
    p_arch.set_defaults(func=_cmd_archive_region)

    p_rest = sub.add_parser(
        "restore-region",
        help="Verify SHA-256 and extract .tar.zst master bundles into target root",
    )
    p_rest.add_argument("--archive-dir", type=Path, required=True)
    p_rest.add_argument("--target-root", type=Path, default=Path("."))
    p_rest.add_argument(
        "--tiers",
        nargs="+",
        choices=["training", "ground", "raw_satellite", "legacy_checkpoints"],
        default=["training"],
    )
    p_rest.add_argument("--region", type=str, default=None, help="Optional region name filter")
    p_rest.set_defaults(func=_cmd_restore_region)

    p_sp = sub.add_parser(
        "stream-process",
        help="Stream raw GEE GeoTIFFs stage-by-stage from Drive across one or more overlapping regions",
    )
    add_cfg(p_sp)
    p_sp.add_argument(
        "--extra-regions",
        type=Path,
        nargs="*",
        default=[],
        help="Optional additional overlapping region YAML configs to process in the same raw pass",
    )
    p_sp.add_argument(
        "--source-remote",
        type=str,
        default=None,
        help="rclone source remote:folder (defaults to <rclone_remote>:<drive_folder> from primary config)",
    )
    p_sp.add_argument(
        "--scratch-raw-dir",
        type=Path,
        default=None,
        help="Shared temporary raw scratch directory (defaults to Data/<primary>/_stream_raw_scratch)",
    )
    p_sp.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help="Optional subset of stages to run (manifests, static, daymet, modis_lst, smap_era5_nbar_g3, s1_sar, compile, mrms, upload)",
    )
    p_sp.add_argument(
        "--sidecar-groups",
        nargs="*",
        default=["G3", "G4"],
        help="Extra sidecar groups to build inline (default: G3 G4)",
    )
    p_sp.add_argument("--with-mrms", dest="with_mrms", action="store_true", default=True)
    p_sp.add_argument("--no-mrms", dest="with_mrms", action="store_false")
    p_sp.add_argument("--mrms-workers", type=int, default=8)
    p_sp.add_argument("--prune-intermediate", dest="prune_intermediate", action="store_true", default=True)
    p_sp.add_argument("--no-prune-intermediate", dest="prune_intermediate", action="store_false")
    p_sp.add_argument(
        "--upload-dest",
        type=str,
        default=None,
        help="Optional rclone destination root (e.g. gdrive:Thesis_SM_Regions) to upload Compiled/ bundles",
    )
    p_sp.add_argument(
        "--compress-upload",
        dest="compress_upload",
        action="store_true",
        default=True,
        help="Stream-compress .dat files with zstd during upload and skip all-NaN lst_recon_4a.dat (default: on)",
    )
    p_sp.add_argument("--no-compress-upload", dest="compress_upload", action="store_false")
    p_sp.add_argument("--zstd-level", type=int, default=3, help="zstd compression level for streaming upload (default: 3)")
    p_sp.add_argument("--rclone-transfers", type=int, default=8)
    p_sp.add_argument("--overwrite", action="store_true")
    p_sp.add_argument("--dry-run", action="store_true")
    p_sp.set_defaults(func=_cmd_stream_process)

    p_ie = sub.add_parser("interpret-exp05a", help="Run 5-fold native TreeSHAP interpretability on EXP-05A")
    p_ie.add_argument("--exp05a-dir", type=Path, required=True)
    p_ie.add_argument("--out-dir", type=Path, required=True)
    p_ie.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_ie.add_argument("--max-rows-per-fold", type=int, default=None)
    p_ie.add_argument("--region-title", type=str, default="Full Upper")
    p_ie.add_argument("--plot", dest="plot", action="store_true", default=True)
    p_ie.add_argument("--no-plot", dest="plot", action="store_false")
    p_ie.set_defaults(func=_cmd_interpret_exp05a)

    p_im = sub.add_parser("interpret-mega", help="Run Captum & internals interpretability on MegaSMNet")
    p_im.add_argument("--exp-id", type=str, default="P5_mega48_mrms_sar_swir_reg")
    p_im.add_argument("--ckpt-root", type=Path, required=True)
    p_im.add_argument("--region-config", type=Path, default=Path("configs/full_upper.yaml"))
    p_im.add_argument("--sweep-config", type=Path, default=Path("configs/champion_p5_template.yaml"))
    p_im.add_argument("--preds-dir", type=Path, default=None)
    p_im.add_argument("--out-dir", type=Path, required=True)
    p_im.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_im.add_argument("--n-samples", type=int, default=1000)
    p_im.add_argument("--ig-steps", type=int, default=32)
    p_im.add_argument("--gradshap-samples", type=int, default=20)
    p_im.add_argument("--noise-tunnel-samples", type=int, default=64)
    p_im.add_argument("--patch-size", type=int, default=64)
    p_im.add_argument("--showcase-dates", type=str, nargs="*", default=None)
    p_im.add_argument("--device", type=str, default="auto")
    p_im.add_argument("--region-title", type=str, default="Full Upper")
    p_im.add_argument("--plot", dest="plot", action="store_true", default=True)
    p_im.add_argument("--no-plot", dest="plot", action="store_false")
    p_im.set_defaults(func=_cmd_interpret_mega)

    p_err = sub.add_parser("analyze-mega-errors", help="Run MegaSMNet (P5) + EXP-05A multi-region error analysis study")
    p_err.add_argument("--out-dir", type=Path, default=Path("Outputs/Step4B/Full_Upper_error_study"))
    p_err.add_argument("--rclone-meta-dir", type=Path, default=Path("Outputs/Step4B/Full_Upper_error_study/rclone_meta"))
    p_err.add_argument("--n-boot", type=int, default=1000)
    p_err.add_argument("--plot", dest="plot", action="store_true", default=True)
    p_err.add_argument("--no-plot", dest="plot", action="store_false")
    p_err.set_defaults(func=_cmd_analyze_mega_errors)

    return parser


def _cmd_interpret_exp05a(args: argparse.Namespace) -> None:
    from thesis_sm.eval.interpret_exp05a import run_exp05a_interpretability
    from thesis_sm.eval.interpret_viz import plot_exp05a_suite

    run_exp05a_interpretability(
        exp05a_dir=args.exp05a_dir,
        out_dir=args.out_dir,
        folds=args.folds,
        max_rows_per_fold=args.max_rows_per_fold,
    )
    if args.plot:
        plot_exp05a_suite(args.out_dir, region_title=args.region_title)


def _cmd_interpret_mega(args: argparse.Namespace) -> None:
    from thesis_sm.eval.interpret_mega import run_mega_interpretability
    from thesis_sm.eval.interpret_viz import plot_mega_suite

    run_mega_interpretability(
        exp_id=args.exp_id,
        ckpt_root=args.ckpt_root,
        out_dir=args.out_dir,
        sweep_config=args.sweep_config,
        region_config=args.region_config,
        preds_dir=args.preds_dir,
        folds=args.folds,
        n_samples=args.n_samples,
        ig_steps=args.ig_steps,
        gradshap_samples=args.gradshap_samples,
        noise_tunnel_samples=args.noise_tunnel_samples,
        patch_size=args.patch_size,
        showcase_dates=args.showcase_dates,
        device=args.device,
    )
    if args.plot:
        plot_mega_suite(args.out_dir, region_title=args.region_title)


def _cmd_analyze_mega_errors(args: argparse.Namespace) -> None:
    from thesis_sm.eval.mega_error_study import run_mega_error_study

    run_mega_error_study(
        out_dir=args.out_dir,
        rclone_meta_dir=args.rclone_meta_dir,
        n_boot=args.n_boot,
        plot=args.plot,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
