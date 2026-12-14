"""Multi-group sensor/network profile encoding for post-physics SPCA-v2 conditioning."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

SPCA_MODES: tuple[str, ...] = ("binary", "network", "sensor_family", "sensor_family_v2")

GROUP_SCHEMAS: dict[str, tuple[str, ...]] = {
    "binary": ("dielectric", "matric"),
    "network": ("ARM", "Mesonet", "USCRN", "SOILSCAPE"),
    "sensor_family": ("hydraprobe", "mesonet_csi229l", "arm_smp1", "arm_c229", "soilscape_ec5"),
    "sensor_family_v2": (
        "hydraprobe",       # 0: USCRN, SCAN, SNOTEL, HydraProbe / Hydra-Probe II
        "mesonet_csi229l",  # 1: Oklahoma Mesonet CSI-229L (matric potential)
        "arm_smp1",         # 2: ARM SMP1
        "arm_c229",         # 3: ARM 229
        "soilscape_ec5",    # 4: Decagon/METER EC-5, 5TM, 5TE, TEROS-10/12
        "cs655_tdr",        # 5: Campbell Scientific CS655, CS616, CS650 (TWDB TexMesonet, TxSON)
        "other_dielectric", # 6: Other 5 cm dielectric probes (WTM / ThetaProbe / Acclima / fallback)
    ),
}

_CANONICAL_SFAM_PROFILES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("hydraprobe", (0,)),
    ("mesonet_csi229l", (1,)),
    ("arm_smp1", (2,)),
    ("arm_c229", (3,)),
    ("soilscape_ec5", (4,)),
    ("arm_smp1+hydraprobe", (0, 2)),
    ("arm_c229+arm_smp1", (2, 3)),
    ("arm_c229+hydraprobe", (0, 3)),
)


def normalize_spca_mode(mode: str) -> str:
    """Normalize and validate an SPCA conditioning mode."""
    m = str(mode).strip().lower()
    if m not in GROUP_SCHEMAS:
        raise ValueError(f"Unsupported spca_mode {mode!r}; expected one of {SPCA_MODES}")
    return m


def get_group_names(mode: str) -> tuple[str, ...]:
    """Return ordered atomic group names for `mode`."""
    return GROUP_SCHEMAS[normalize_spca_mode(mode)]


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "<na>") else s


def _parse_obs_group_tuple(network: Any, sensor: Any, mode: str) -> tuple[int, ...]:
    """Map one `(network, sensor)` observation to a sorted tuple of atomic group indices."""
    net = _clean_str(network)
    sens = _clean_str(sensor)
    if mode == "binary":
        return (1,) if "229" in sens.lower() else (0,)
    if mode == "network":
        net_map = {name: i for i, name in enumerate(GROUP_SCHEMAS["network"])}
        return (net_map.get(net, 0),)

    if mode == "sensor_family_v2":
        matched_v2: list[int] = []
        for tok in sens.split("+"):
            tl = tok.strip().lower()
            if not tl:
                continue
            if net == "Mesonet" or "csi-229" in tl:
                matched_v2.append(1)
            elif "hydraprobe" in tl or "hydra-probe" in tl:
                matched_v2.append(0)
            elif "smp1" in tl:
                matched_v2.append(2)
            elif "229" in tl:
                matched_v2.append(3)
            elif any(k in tl for k in ("ec5", "ec-5", "5tm", "5te", "teros")) or net == "SOILSCAPE":
                matched_v2.append(4)
            elif any(k in tl for k in ("cs655", "cs616", "cs650")) or net in ("TxSON", "TWDB"):
                matched_v2.append(5)
            else:
                matched_v2.append(6)

        if not matched_v2:
            if net == "Mesonet":
                matched_v2.append(1)
            elif net == "SOILSCAPE":
                matched_v2.append(4)
            elif net in ("TxSON", "TWDB"):
                matched_v2.append(5)
            elif net in ("USCRN", "SCAN", "SNOTEL"):
                matched_v2.append(0)
            else:
                matched_v2.append(6)

        return tuple(sorted(set(matched_v2)))

    # sensor_family mode
    matched: list[int] = []
    for tok in sens.split("+"):
        tl = tok.strip().lower()
        if not tl:
            continue
        if net == "Mesonet" or "csi-229" in tl:
            matched.append(1)
        elif "hydraprobe" in tl:
            matched.append(0)
        elif "smp1" in tl:
            matched.append(2)
        elif "229" in tl:
            matched.append(3)
        elif "ec5" in tl or net == "SOILSCAPE":
            matched.append(4)

    if not matched:
        if net == "Mesonet":
            matched.append(1)
        elif net == "SOILSCAPE":
            matched.append(4)
        else:
            matched.append(0)

    return tuple(sorted(set(matched)))


def _tuple_to_weights(tup: tuple[int, ...], n_groups: int) -> np.ndarray:
    w = np.zeros(n_groups, dtype=np.float32)
    wt = 1.0 / float(len(tup))
    for g_idx in tup:
        w[g_idx] = wt
    return w


def build_profile_table(mode: str) -> tuple[tuple[str, ...], np.ndarray]:
    """Return canonical `(profile_names, W_profiles)` `(N_profiles, G)` float32 weight matrix."""
    m = normalize_spca_mode(mode)
    groups = GROUP_SCHEMAS[m]
    n_g = len(groups)
    if m == "sensor_family":
        names = tuple(name for name, _ in _CANONICAL_SFAM_PROFILES)
        weights = np.stack([_tuple_to_weights(tup, n_g) for _, tup in _CANONICAL_SFAM_PROFILES], axis=0)
        return names, weights.astype(np.float32, copy=False)
    return groups, np.eye(n_g, dtype=np.float32)


def encode_obs_profiles(
    networks: Iterable[Any],
    sensors: Iterable[Any],
    mode: str,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Encode `(network, sensor)` sequences into `(profile_ids_uint8, W_profiles, group_names)`."""
    m = normalize_spca_mode(mode)
    groups = GROUP_SCHEMAS[m]
    n_g = len(groups)
    canon_names, canon_w = build_profile_table(m)

    if m == "sensor_family":
        tup_to_id: dict[tuple[int, ...], int] = {
            tup: idx for idx, (_, tup) in enumerate(_CANONICAL_SFAM_PROFILES)
        }
    else:
        tup_to_id = {(i,): i for i in range(n_g)}

    w_rows = [row for row in canon_w]
    obs_tups: list[tuple[int, ...]] = [
        _parse_obs_group_tuple(net, sens, m) for net, sens in zip(networks, sensors)
    ]

    unseen_tups = sorted({tup for tup in obs_tups if tup not in tup_to_id})
    for tup in unseen_tups:
        tup_to_id[tup] = len(w_rows)
        w_rows.append(_tuple_to_weights(tup, n_g))

    if len(w_rows) > 255:
        raise ValueError(f"Profile table exceeded uint8 capacity: {len(w_rows)}")

    prof_ids = np.asarray([tup_to_id[tup] for tup in obs_tups], dtype=np.uint8)
    w_mat = np.stack(w_rows, axis=0).astype(np.float32, copy=False) if w_rows else np.zeros((0, n_g), dtype=np.float32)
    return prof_ids, w_mat, groups


def compute_obs_weight_matrix(
    networks: Sequence[Any] | Iterable[Any],
    sensors: Sequence[Any] | Iterable[Any],
    mode: str,
) -> np.ndarray:
    """Return `(N_obs, G)` float32 weight matrix directly for vectorized evaluation."""
    m = normalize_spca_mode(mode)
    n_g = len(GROUP_SCHEMAS[m])
    rows = [_tuple_to_weights(_parse_obs_group_tuple(net, sens, m), n_g) for net, sens in zip(networks, sensors)]
    if not rows:
        return np.zeros((0, n_g), dtype=np.float32)
    return np.stack(rows, axis=0).astype(np.float32, copy=False)
