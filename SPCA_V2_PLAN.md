# Implementation Plan: Multi-Group Post-Physics Sensor/Network Conditioning (`SPCA-v2`)

> **Handoff Note:** This document is a self-contained implementation specification for adding multi-group post-physics sensor/network conditioning (`SPCA-v2`) to `EXP-00 v2` (`LocalResAttnUNet` and `HydroSTNet`) in `Thesis_SM`. It is ready to execute in a new chat without re-discovering the empirical motivation or design constraints.

---

## 1. Motivation & Empirical Diagnosis (`EXP-00 v2 S6` CV5)

`EXP-00 v2 S6` (`LocalResAttnUNet + Static-FiLM + binary SPCA`, `Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca/`) currently uses a 2-group post-physics calibration adapter (`SensorPhysicsAdapter`) that only separates matric-potential probes (`"229"` token: `Mesonet CSI-229L` + `ARM Campbell-229`) from all other sensors (`ARM Hydraprobe`, `ARM SMP1`, `USCRN Hydraprobe`, `SOILSCAPE Meter-EC5`).

### Why Passing `network` as a U-Net Backbone Input Fails
1. **Sparse spatial coverage & bullseye risk:** `99.8%` of the `167 × 278` 1 km grid has no station or network. Feeding a sparse spatial network mask into the U-Net risks station bullseyes, whereas feeding a uniform network ID into the encoder couples sensor calibration into `theta_phys` and breaks the single network-invariant 1 km physical map + 9 km SMAP consistency constraint.
2. **Co-located multi-network / multi-sensor cells:** In `Data/Oklahoma/Compiled/downscale/ground_station_obs.parquet`, there are **6,199** pixel-days where multiple `(network, sensor)` profiles share the same `(time_idx, row, col)` 1 km cell (maximum **2** distinct profiles per cell, e.g., `ARM:Pawhuska` + `Mesonet:FORA`). A single patch-level or pixel-level input cannot represent two simultaneous sensor targets at one cell; conditioning must happen at the **post-physics output/observation head**.

### Spatial-CV `network × fold` Station Availability

| Network | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Total Stations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ARM` | 0 | 5 | 4 | 3 | 5 | 17 |
| `Mesonet` | 5 | 6 | 9 | 5 | 2 | 27 |
| `SOILSCAPE` | 16 | 0 | 0 | 0 | 0 | 16 |
| `USCRN` | 0 | 0 | 2 | 0 | 0 | 2 |

- `SOILSCAPE` (`Meter-EC5`, 16 nodes) exists **only in Fold 0** (`0` training obs when Fold 0 is held out).
- `USCRN` (`Stevens-Hydraprobe-Digital`, 2 stations) exists **only in Fold 2** (`0` training obs when Fold 2 is held out).

### Per-`(network, sensor)` Empirical Breakdown in `S6` CV5

| Network | Sensor | `n` | `phys_bias` | `cal_bias` | Oracle `slope` on `theta_phys` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ARM` | `Stevens-Hydraprobe-Digital` | 23,155 | `-0.0129` | `-0.0129` | `0.952` |
| `ARM` | `SMP1` | 3,992 | `+0.0331` | `+0.0331` | `0.492` |
| `ARM` | `SMP1+Stevens-Hydraprobe-Digital` | 13,921 | `+0.0160` | `+0.0160` | `0.725` |
| `ARM` | `Campbell-229` | 1,408 | `-0.0932` | `-0.0377` | `0.327` |
| `ARM` | `Campbell-229+SMP1` | 420 | `-0.0799` | `-0.0353` | `0.514` |
| `ARM` | `Campbell-229+Stevens-Hydraprobe-Digital` | 412 | `-0.0005` | `+0.0495` | `0.793` |
| `Mesonet` | `CSI-229L` | 83,538 | `-0.0493` | `+0.0115` | `1.175` |
| `USCRN` | `Stevens-Hydraprobe-Digital` | 5,707 | `-0.0196` | `-0.0196` | `1.064` |
| `SOILSCAPE` | `Meter-EC5` | 3,218 | `-0.0563` | `-0.0563` | `0.481` |

### Key Takeaways Driving the Design
1. **Sensor heterogeneity inside `ARM`:** `SMP1+Stevens-Hydraprobe-Digital` (`slope = 0.725`, `bias = +0.0160`) behaves as the near-exact 50/50 linear blend of `SMP1` (`0.492`, `+0.0331`) and `Stevens-Hydraprobe-Digital` (`0.952`, `-0.0129`), while `ARM Campbell-229` (`-0.0377` cal bias) differs from `Mesonet CSI-229L` (`+0.0115` cal bias).
2. **Isolating `SOILSCAPE` cleans up `theta_phys` on Folds 1–4:** In `S6`, `SOILSCAPE` (`-0.0563` bias) has no adapter, so during Folds 1–4 training it drags `theta_phys` upward (contributing to Fold 1's `+0.0305` `pred_cal` bias and `Mesonet`'s `+0.0115` overshoot). Giving `SOILSCAPE` its own adapter keeps `theta_phys` uncorrupted on Folds 1–4 while falling back cleanly to identity `(1.0, 0.0)` when Fold 0 is held out.
3. **Sharing `Hydraprobe` across `ARM` + `USCRN` solves Fold 2 identifiability & anchors `theta_phys`:** Conditioning strictly on `network` leaves `USCRN` untrained on Fold 2. Grouping by **sensor family** shares `Stevens-Hydraprobe-Digital` physics across `ARM` (`23,155` obs in Folds 1–4) and `USCRN` (`5,707` obs in Fold 2) and naturally anchors `theta_phys` to dielectric VWC, which aligns closely with raw SMAP L4 (`0.227` vs `0.232`).
4. **Realistic expectation:** Even within a single sensor (`Mesonet CSI-229L`), station-mean `cal_bias` has `std ≈ 0.040 m³/m³` (`ARM std ≈ 0.053 m³/m³`) due to micro-site soil/installation differences. Multi-group sensor conditioning removes systematic inter-network/inter-sensor bias and gain mismatch, not per-station micro-site offsets.

---

## 2. Approved Architecture & Mathematical Specification

```mermaid
flowchart LR
    X["25-ch Pixel-Z + Forcing\n+ 8-ch Static-FiLM"] --> BB["Network-Invariant Backbone\n(LocalResAttnUNet / HydroSTNet)"]
    BB --> TP["theta_phys in (0, theta_sat)\nSupervised by 9 km SMAP + TV"]
    TP --> AD["MultiGroupSensorAdapter(w)\n(Hydraprobe anchor: s=1, b=0\n+ learnable s_g, b_g for g >= 1)"]
    W["Profile Weight Vector w\n(one-hot or 50/50 mixed blend)"] --> AD
    AD --> TC["pred_cal = clip(theta_phys * (w·s) + (w·b),\n1e-4, theta_sat - 1e-4)"]
    TC --> LOSS["Station Huber+MSE + Profile-Aware\nRunning-Bias Anomaly (ubRMSE) Loss"]
```

### Three Configurable Modes (`V2TrainConfig.spca_mode: str = "binary"`)

| Mode | Atomic Groups (`G`) | Anchor (`idx=0`, fixed `s=1, b=0`) | Learnable Params | Bounds | Notes |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `"binary"` | `("dielectric", "matric")` | `dielectric` | 2 (`log_scale_mp`, `shift_mp`) | `scale ∈ [0.5, 2.0]`, `shift ∈ [-0.15, 0.15]` | Exact legacy `S6` (`SensorPhysicsAdapter`); `strict=True` checkpoint compatible. |
| `"sensor_family"` *(primary)* | `("hydraprobe", "mesonet_csi229l", "arm_smp1", "arm_c229", "soilscape_ec5")` | `hydraprobe` (`ARM` + `USCRN`) | 8 (`4` active groups × `2`) | `scale ∈ [0.35, 2.0]`, `shift ∈ [-0.20, 0.25]` | Fractional linear blending (`W_profiles @ scales`, `W_profiles @ shifts`) for `+`-joined mixed probes. |
| `"network"` *(ablation)* | `("ARM", "Mesonet", "USCRN", "SOILSCAPE")` | `ARM` | 6 (`3` active groups × `2`) | `scale ∈ [0.35, 2.0]`, `shift ∈ [-0.20, 0.25]` | Pure 1-hot by `network`; unseen CV groups (`USCRN` Fold 2, `SOILSCAPE` Fold 0) freeze to identity. |

### Unseen-Group Freeze & Porosity Clamping
- Buffer `learnable_mask = seen_mask & (arange(G) != anchor_idx)` is set from `train_ds.seen_group_mask` before training/EMA:
  ```python
  raw_scales = torch.exp(self.log_scales).clamp(min=self.min_scale, max=self.max_scale)
  raw_shifts = self.shifts.clamp(min=-self.max_shift, max=self.max_shift)
  scales = torch.where(self.learnable_mask, raw_scales, torch.ones_like(raw_scales))
  shifts = torch.where(self.learnable_mask, raw_shifts, torch.zeros_like(raw_shifts))
  ```
- Any group absent from the fold's training split receives **exact `0.0` gradient** and stays pinned at `(scale=1.0, shift=0.0)`.
- Effective profile calibration:
  - `eff_scale = w_profiles @ scales`, `eff_shift = w_profiles @ shifts`
  - `pred_cal = clamp(theta_phys * eff_scale + eff_shift, min=1e-4, max=theta_sat - 1e-4)` (when `theta_sat` is provided).

---

## 3. Exact File-by-File Implementation Guide

### 3.1 `[NEW]` `src/thesis_sm/modeling/sensor_groups.py`
Create a small, dependency-light module shared by dataset, model, trainer, and evaluator:
- `SPCA_MODES = ("binary", "network", "sensor_family")`
- `GROUP_SCHEMAS: dict[str, tuple[str, ...]]`:
  - `"binary"`: `("dielectric", "matric")`
  - `"network"`: `("ARM", "Mesonet", "USCRN", "SOILSCAPE")`
  - `"sensor_family"`: `("hydraprobe", "mesonet_csi229l", "arm_smp1", "arm_c229", "soilscape_ec5")`
- Token parser for `"sensor_family"` (splits `sensor` on `+`):
  - If `network == "Mesonet"` or `"csi-229"` in `tok.lower()` → `"mesonet_csi229l"`
  - Else if `"hydraprobe"` in `tok.lower()` → `"hydraprobe"`
  - Else if `"smp1"` in `tok.lower()` → `"arm_smp1"`
  - Else if `"229"` in `tok.lower()` → `"arm_c229"`
  - Else if `"ec5"` in `tok.lower()` or `network == "SOILSCAPE"` → `"soilscape_ec5"`
  - Deduplicate matched group indices per row and assign equal weights `1.0 / len(matched)`; unrecognized rows fall back to anchor `[1.0, 0.0, ...]`.
- Canonical profile tables (`build_profile_table(mode) -> tuple[tuple[str, ...], np.ndarray]`):
  - Returns `(profile_names, W_profiles)` with `W_profiles` shape `(N_profiles, G)` `float32`, invariant across folds and between train/eval.
  - For `"sensor_family"`, the 8 canonical profiles are:
    `0: hydraprobe`, `1: mesonet_csi229l`, `2: arm_smp1`, `3: arm_c229`, `4: soilscape_ec5`, `5: arm_smp1+hydraprobe`, `6: arm_c229+arm_smp1`, `7: arm_c229+hydraprobe`.
  - Include deterministic fallback/extension if any unseen `+`-combination appears, plus:
    - `encode_obs_profiles(networks, sensors, mode) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]` returning `(profile_ids_uint8, W_profiles, group_names)`.
    - `compute_obs_weight_matrix(networks, sensors, mode) -> np.ndarray` returning `(N_obs, G)` `float32` directly for vectorized evaluation.

### 3.2 `[MODIFY]` `src/thesis_sm/models/local_unet.py`
- Keep `SensorPhysicsAdapter` completely untouched.
- Add `MultiGroupSensorAdapter(nn.Module)`:
  - `__init__(self, group_names: Sequence[str], anchor_idx: int = 0, min_scale: float = 0.35, max_scale: float = 2.0, max_shift: float = 0.25)`
  - Registers `self.log_scales` `(G,)`, `self.shifts` `(G,)` initialized to `0.0`, and buffer `self.learnable_mask` `(G,)` (`False` at `anchor_idx`).
  - Methods: `set_active_groups(seen_mask)`, `get_group_params()`, `apply_profiles(theta_phys, w_profiles, prof_slots, theta_sat=None)`, `export_params_dict()`.
- Add `spca_mode: str = "binary"` to `LocalResAttnUNet.__init__`:
  - If `not self.use_spca`: `self.spca = None`
  - Else if `spca_mode == "binary"`: `self.spca = SensorPhysicsAdapter()`
  - Else: `self.spca = MultiGroupSensorAdapter(group_names=get_group_names(spca_mode), anchor_idx=0)`
- In `LocalResAttnUNet.forward`: when `return_phys_and_mp=True`, if `isinstance(self.spca, SensorPhysicsAdapter)` return `(theta_phys, self.spca(theta_phys, theta_sat=theta_sat))`; otherwise return `(theta_phys, theta_phys)` so the compiled backbone graph stays 100% static and untouched.

### 3.3 `[MODIFY]` `src/thesis_sm/models/hydro_st_net.py`
- Mirror the exact same `spca_mode: str = "binary"` parameter and `SensorPhysicsAdapter` / `MultiGroupSensorAdapter` instantiation + `forward` behavior in `HydroSTNet`.

### 3.4 `[MODIFY]` `src/thesis_sm/modeling/config.py`
- Add `spca_mode: str = "binary"` to `V2TrainConfig`.
- In `V2TrainConfig.__post_init__`: normalize `self.spca_mode = str(self.spca_mode).strip().lower()` and validate `self.spca_mode in ("binary", "network", "sensor_family")`.

### 3.5 `[MODIFY]` `src/thesis_sm/cli.py`
- Add `--spca-mode` (`choices=["binary", "network", "sensor_family"]`, `default=None`) to the `train-v2` subparser.
- In `_cmd_train_v2`:
  - If `args.spca_mode is not None`: set `exp_cfg.v2.spca_mode = str(args.spca_mode)`.
  - If `exp_cfg.v2.spca_mode in ("network", "sensor_family")`:
    - If `args.use_spca is None`: automatically set `exp_cfg.v2.use_spca = True`.
    - If `args.use_spca == 0`: raise `ValueError("--spca-mode network/sensor_family cannot be combined with --use-spca 0")`.

### 3.6 `[MODIFY]` `src/thesis_sm/modeling/dataset.py`
- Add `spca_mode: str = "binary"` to `PixelZTemporalDataset.__init__` (default `"binary"`).
- Store `self.spca_mode`, `self.profile_weights` `(N_profiles, G)`, `self.group_names`, `self.num_profiles = len(self.profile_weights)`, and `self.seen_group_mask: np.ndarray` `(G,)` (`bool`, true where any observation in `df_sub` has `w[g] > 0`).
- Build `self.day_obs_slots: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]`:
  - Group `df_sub` by `["time_idx", "row", "col", "profile_id"]` averaging `"obs"`.
  - Assign deterministic `slot_idx = 0, 1, ...` within each `(time_idx, row, col)` sorted by `profile_id`.
  - Set `self.max_slots = max(2, max_coloc)` (verified `2` on Oklahoma).
  - Store `(slot_idx, rr, cc, obs_vals, prof_ids)` per `time_idx`.
- Update `_build_day_targets`, `iter_train_patch_batches`, and `iter_buffered_train_patch_batches` (when `self.spca_mode != "binary"`, or always cleanly with zero-copy pinned slots of ~192 KB/batch):
  - Populate `y_slots: (B, S, P, P)` `float32`, `mask_slots: (B, S, P, P)` `bool`, `prof_slots: (B, S, P, P)` `uint8`.
- Update `PixelZGPUInputPreprocessor`:
  - Cache `self.profile_weights = torch.from_numpy(ds.profile_weights).to(self.device)` (`(N_prof, G)`).
  - In `transform_train_patch_batch`:
    - Transfer `y_slots`, `mask_slots`, `prof_slots` to GPU (`non_blocking=nb`).
    - When `running_bias` is 3D `(N_prof, H, W)`, gather exact per-(pixel, profile) bias:
      `rb_slots = rb_3d[prof_slots.long(), rr[:, None, :, :], cc[:, None, :, :]]` (`(B, S, P, P)`) **before** `_aug4`.
    - Apply the exact same vectorized 3-bit `_aug4` (`flip(-2)`, `flip(-1)`, `transpose(-2, -1)`) to `y_slots`, `mask_slots`, `prof_slots`, and `rb_slots`.
    - Apply `station_dropout_prob` using a shared spatial keep mask `(B, 1, P, P)` broadcast across `S` slots (with safe fallback if all masked).

### 3.7 `[MODIFY]` `src/thesis_sm/modeling/losses.py`
- Extend `StationRunningBiasTracker.__init__(self, grid_shape, momentum=0.95, num_profiles: int | None = None)`:
  - When `num_profiles is None`: exact legacy `(H, W)` buffers.
  - When `num_profiles is not None`: `(num_profiles, H, W)` buffers so co-located `ARM` and `Mesonet` stations at `(r, c)` never contaminate each other's running residual bias $\overline{e}_{p,r,c}$.
- Extend `EndToEndDownscaleLoss.forward(...)` with optional `pred_slots: torch.Tensor | None = None`, `y_slots: torch.Tensor | None = None`, `mask_slots: torch.Tensor | None = None`:
  - When `pred_slots is not None`: compute `err_slot = torch.where(m_slot, pred_slots.float() - y_slots.float(), 0.0)`, blended Huber + MSE `loss_station`, and detached `running_bias` `(B, S, P, P)` `loss_anom`.
  - Keep `loss_9km_corr`, `loss_mass_raw`, and `loss_tv` strictly on **`theta_phys`** `(B, 1, P, P)`.
  - When `pred_slots is None`: exact legacy `binary` / non-SPCA path unchanged.

### 3.8 `[MODIFY]` `src/thesis_sm/modeling/train_v2.py`
- `build_v2_model`: pass `spca_mode=v2.spca_mode` to `build_model(...)`.
- `train_v2_fold`:
  - Pass `spca_mode=v2.spca_mode` to `PixelZTemporalDataset` (`train_ds` and `eval_ds`).
  - Determine `is_multigroup = v2.use_spca and v2.spca_mode != "binary"`.
  - After `model = build_v2_model(...)`: if `is_multigroup`, call `unwrap_model(model).spca.set_active_groups(train_ds.seen_group_mask)` (before `ema = EMA(model)` and before `resume` loading).
  - Create `StationRunningBiasTracker(train_ds.grid_shape, momentum=v2.bias_ema_momentum, num_profiles=train_ds.num_profiles if is_multigroup else None)`.
  - Print `SPCA={v2.use_spca} ({v2.spca_mode})` and active vs. unseen groups in the startup banner.
  - Training hot loop: after `p_phys, p_mp = _model_forward_pair(...)`, if `is_multigroup`:
    ```python
    p_slots = unwrap_model(model).spca.apply_profiles(
        p_phys, preproc_tr.profile_weights, gb["prof_slots"], theta_sat=gb["theta_sat"]
    )
    ```
    and pass `pred_slots=p_slots, y_slots=gb["y_slots"], mask_slots=gb["mask_slots"]` to `criterion(...)`.
  - `compute_exact_v2_bias`: when `is_multigroup`, accumulate exact `(N_profiles, H, W)` residual errors using `spca.get_group_params()`, `preproc.profile_weights`, and `ds.day_obs_slots` on GPU.
  - `evaluate_v2_split`: when `is_multigroup`, compute `df_out["pred_cal"]` in one vectorized pass from `phys_arr`, `ds.theta_sat[rows, cols]`, `compute_obs_weight_matrix(df_out["network"], df_out["sensor"], v2.spca_mode)`, and EMA-averaged `spca.get_group_params()`.
  - MLflow & summary JSON logging: log `spca/{group}_scale` and `spca/{group}_shift` metrics and store `spca_params = spca.export_params_dict()` in `summary_*.json`, `summary_9km_and_porosity.json`, and `run_manifest.json`.

### 3.9 `[MODIFY]` `src/thesis_sm/eval/diagnostics.py`
- Update `build_v2_comparison_report` Markdown rendering for `spca_params_by_fold` to support both legacy `binary` (`scale_mp` / `shift_mp`) and multi-group (`spca_params_by_fold[fold]["groups"]` with `[anchor]` / `[unseen->id]` tags).
- Add `"spca_mode"` to the checkpoint-config restore attribute tuple in `export_v2_diagnostic_maps` so 4-regime 1 km map export works for both `S6` and `SPCA-v2` checkpoints.

### 3.10 `[MODIFY]` `tests/test_v2_models_and_clim.py`
Add 4 unit tests:
1. `test_sensor_group_encoding_and_mixed_probe_blending`: verify all 9 Oklahoma `(network, sensor)` pairs in `binary`, `network`, and `sensor_family` modes (including `SMP1+Stevens-Hydraprobe-Digital` → `[0.5, 0, 0.5, 0, 0]`, `USCRN` → `[1, 0, 0, 0, 0]`, and unknown-sensor anchor fallback).
2. `test_multigroup_spca_anchor_unseen_freeze_and_gradients`: verify anchor pinned at `(1.0, 0.0)`, unseen group (`seen=False`) receives exact `0.0` gradient and stays `(1.0, 0.0)` after an AdamW step, active groups receive finite gradients through pure and `0.5/0.5` mixed probes, and outputs remain in `[1e-4, theta_sat - 1e-4]`.
3. `test_multigroup_colocated_slots_d4_aug_and_profile_bias`: verify co-located `ARM` + `Mesonet` at the exact same `(t, r, c)` occupy slots `0` and `1` without overwriting each other, D4 augmentation keeps `(y_slots, mask_slots, prof_slots, rb_slots)` aligned, and `EndToEndDownscaleLoss` anomaly loss is invariant to adding independent constant offsets per profile.
4. `test_binary_spca_backward_compatibility`: verify `spca_mode="binary"` preserves exact `log_scale_mp`/`shift_mp` state dict keys and outputs for both `LocalResAttnUNet` and `HydroSTNet`.

---

## 4. Verification & Experimental Ablation Commands

1. **Targeted unit tests:**
   ```bash
   .venv/bin/python -m unittest tests.test_v2_models_and_clim tests.test_losses_4b tests.test_config_and_registry -v
   ```
2. **GPU smoke tests (`sensor_family` and `network`):**
   ```bash
   .venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode inner_val --fold 0 --use-static-film 1 --use-spca 1 --spca-mode sensor_family --smoke-test --overwrite --no-mlflow-ui --tag _smoke_sfam
   .venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode inner_val --fold 0 --use-static-film 1 --use-spca 1 --spca-mode network --smoke-test --overwrite --no-mlflow-ui --tag _smoke_net
   ```
   Verify finite loss, peak VRAM `< 2.0 GB`, zero porosity violations, `soilscape_ec5`/`SOILSCAPE` pinned at `(1.0, 0.0)` on Fold 0, and valid dual `report_phys` + `report_cal`.
3. **Full test suite sign-off:**
   ```bash
   .venv/bin/python -m unittest discover -s tests -v
   ```
4. **Fold-0 `inner_val` ablation screen (`S7_spca_sfam` & `S7_spca_net` vs `S6_film_spca`):**
   ```bash
   .venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode inner_val --fold 0 --use-static-film 1 --use-spca 1 --spca-mode sensor_family --overwrite --tag _S7_spca_sfam
   .venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode inner_val --fold 0 --use-static-film 1 --use-spca 1 --spca-mode network --overwrite --tag _S7_spca_net
   ```
5. **If Fold 0 + Fold 1 beat `S6` (two-step promotion gate in `EXP00_CHECKLIST.md`), run 5-fold CV & Phase 5 report:**
   ```bash
   .venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode cv5 --use-static-film 1 --use-spca 1 --spca-mode sensor_family --overwrite --tag _film_spca_sfam
   .venv/bin/thesis-sm build-phase5-report --config configs/exp00_v2_local_unet.yaml --run-dir Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam --out-dir Outputs/Step4B/exp00_v2/spca_sfam_report --tag _film_spca_sfam
   ```

---

## 5. Guardrails & Pitfalls to Avoid

- **Protect existing data & `S6` artifacts:** Never overwrite or delete `Data/Oklahoma/Compiled/`, `Checkpoints/Step4B/exp00_v2/local_unet/cv5_fold_*_film_spca/`, or `Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca/`. Use distinct `--tag` suffixes (`_S7_spca_sfam`, `_film_spca_sfam`, etc.).
- **Preserve `torch.compile` static shapes:** Keep `MultiGroupSensorAdapter.apply_profiles` outside the compiled backbone forward pass (while remaining a registered `nn.Module` child of `model` for optimizer/EMA/checkpointing) so compiled tensor shapes do not change.
- **4 GB VRAM & 1.05 GB patch-buffer RAM budget:** Slot tensors (`(B, S, P, P)` with `S=2, P=32`) add ~192 KB/batch. Reuse pre-allocated pinned slots in `iter_buffered_train_patch_batches`.
- **No GPU sync in hot loop:** Never call `.item()`, `.cpu()`, or `torch.cuda.synchronize()` inside the micro-batch loop.
- **Optimizer weight decay:** Keep `spca` parameters in the `no_decay_std` param group (`weight_decay=0.0`) in `build_v2_param_groups` (already matched by `"spca" in name` at `train_v2.py:116`).
