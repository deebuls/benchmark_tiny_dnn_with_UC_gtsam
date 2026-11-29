"""
M7: Experiment Matrix Runner (protocol-aligned).

Axes:  method (learned heads + classical baselines) x backbone x seed x mode (A/B)
       x task x association x odometry noise x condition x calibration (off/on)

Learned heads : mse_fixed (tuned fixed R), gaussian, laplace, student_t, gaussian_beta, ...
Baselines     : fixedR_{huber,cauchy,dcs}, handcraftedR, oracleR, adaptiveR,
                fiducial_fixedR, fiducial_handcraftedR       (see src/eval/baselines.py)

Design rules enforced here:
  * fixed R / hand-crafted R / calibration are fit on `val_condition` only (never on test conditions),
  * detections are computed once per (backbone, head, seed, condition) and cached,
  * the same simulated odometry (seed, level) is used by every method -> paired comparisons,
  * no silent checkpoint fallback, no silent loading of mismatched weights,
  * unsupported back-end features are recorded as status="unsupported", never silently ignored,
  * paired TOST / bootstrap by key-merge (not by array order), Holm-corrected.

Outputs: results.parquet, summary_by_method.csv, analysis_comparisons.csv. Resumable via JSON cache.
"""
from __future__ import annotations

import argparse
import functools
import inspect
import itertools
import json
import pickle
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from src.models.model import MarkerModel
from src.backend.slam import run_localization_known_map
from src.backend.slam_unkown import run_slam_unknown_map
from src.blender.trajectory import simulate_odometry
from src.eval.metrics import compute_model_compute_cost
from src.eval.stats import tost_equivalence_test, compute_paired_bootstrap_ci
from src.baselines import baselines as bl

NAN = float("nan")

# Heads whose output does not depend on Mode A vs B (plain Gaussian / point estimate).
MODE_AGNOSTIC_HEADS = {"mse_fixed", "gaussian", "gaussian_beta"}

DEFAULT_SPEC = dict(detector="net", noise="net", kernel="none", adaptive=False)
BASELINES: Dict[str, Dict[str, Any]] = {
    "fixedR_huber":          dict(noise="fixed", kernel="huber"),
    "fixedR_cauchy":         dict(noise="fixed", kernel="cauchy"),
    "fixedR_dcs":            dict(noise="fixed", kernel="dcs"),
    "handcraftedR":          dict(noise="handcrafted"),
    "oracleR":               dict(noise="oracle"),
    "adaptiveR":             dict(noise="fixed", adaptive=True),
    "fiducial_fixedR":       dict(detector="fiducial", noise="fixed"),
    "fiducial_handcraftedR": dict(detector="fiducial", noise="handcrafted"),
}

METRIC_KEYS = [
    "ate_mean", "ate_median", "ate_std", "ate_max", "ate_aligned_rmse",
    "ate_rot_deg_rmse", "ate_rot_deg_max",
    "rpe_trans_d1_rmse", "rpe_rot_deg_d1_rmse", "rpe_trans_d10_rmse", "rpe_rot_deg_d10_rmse",
    "path_length_m", "final_error_m", "drift_percent", "ate_rmse_baseline", "ate_improvement_percent",
    "anees", "anees_normalized", "nees_frac_in_bounds", "anees_trans_normalized", "anees_rot_normalized",
    "mean_whitened_chi2", "outlier_ratio", "mean_irls_weight", "downweighted_ratio",
    "landmark_rmse", "landmark_recall", "landmark_precision",
    "landmarks_confirmed", "duplicate_or_spurious_landmarks",
    # association quality (protocol sec. 7) - filled only if the back-end returns them
    "assoc_precision", "assoc_recall", "false_assoc_rate",
    "adaptive_mult_mean", "adaptive_mult_max",
    "runtime_s",
]


class UnsupportedBackend(RuntimeError):
    """Requested feature (robust kernel, adaptive R, oracle association...) not supported by the back-end."""


# =========================================================================== small utilities
def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _eff_sigma():
    """Moment-matching helper from the factor module. Adjust the import path if yours differs."""
    try:
        from src.backend.factors import effective_sigma
        return effective_sigma
    except ImportError:
        return None


def _describe(e: BaseException) -> str:
    """repr(FileNotFoundError) hides the path; build a message with the path and the failing source line."""
    import traceback
    fr = traceback.extract_tb(e.__traceback__)[-1]
    fn = getattr(e, "filename", None)
    return f"{type(e).__name__}: {e}" + (f" [file={fn}]" if fn else "") + f" @ {Path(fr.filename).name}:{fr.lineno}"


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# =========================================================================== method / back-end resolution
def resolve_method(method: str, baseline_head: str) -> Dict[str, Any]:
    if method in BASELINES:
        spec = {**DEFAULT_SPEC, "head": baseline_head, "family": "baseline", **BASELINES[method]}
    else:
        spec = {**DEFAULT_SPEC, "head": method, "family": "learned"}
        if method == "mse_fixed":
            spec["noise"] = "fixed"
    if spec["detector"] == "fiducial":
        spec["head"] = "none"
    spec["method"] = method
    return spec


def backend_settings(spec: Dict[str, Any], mode: str, kernel_param=None) -> Tuple[str, str, Dict[str, Any]]:
    """-> (mode, head_type, extra kwargs) passed to the back-end."""
    extra: Dict[str, Any] = {}
    kernel = spec["kernel"]
    if kernel == "cauchy":                       # Cauchy kernel == Student-t with nu=1 (native IRLS in the factor)
        m, h = "B", "cauchy"
    elif kernel in ("huber", "dcs"):             # needs back-end support, see baselines.huber_weight / dcs_weight
        m, h = "B", "mse_fixed"
        extra.update(robust_kernel=kernel, kernel_param=kernel_param)
    elif spec["noise"] != "net":                 # fixed / hand-crafted / oracle R -> plain Gaussian factor
        m, h = "A", "mse_fixed"
    else:
        m, h = mode, spec["head"]
    if spec["adaptive"]:
        extra["adaptive_R"] = True
    return m, h, extra


def call_backend(fn, args, kwargs):
    """Call fn with kwargs it accepts. Truthy kwargs it does not accept raise UnsupportedBackend."""
    params = inspect.signature(fn).parameters
    var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kept = {k: v for k, v in kwargs.items() if var_kw or k in params}
    lost = [k for k, v in kwargs.items() if k not in kept and v]
    if lost:
        raise UnsupportedBackend(f"{fn.__name__} does not accept {lost}")
    return fn(*args, **kept)


def run_backend(task, seq, odom_level, seed, dets, mode, head_type, oracle, extra):
    rel_noisy, covs = simulate_odometry(seq["poses"], noise_level=odom_level, seed=seed)
    if task == "localization":
        fn, args = run_localization_known_map, (seq["poses"], rel_noisy, covs, dets, seq["landmarks"])
    else:
        fn, args = run_slam_unknown_map, (seq["poses"], rel_noisy, covs, dets)
    N = len(seq["poses"])
    kwargs = dict(mode=mode, head_type=head_type, oracle=oracle, **extra)
    if oracle:  # the back-ends raise without GT ids; before this, oracle silently meant gated association
        kwargs["gts_by_frame"] = [seq["gt"].get(f, []) for f in range(N)]
    if task != "localization":
        kwargs["map_gt"] = seq["landmarks"]  # evaluation only (landmark RMSE / recall / precision)
    t0 = time.perf_counter()
    res = call_backend(fn, args, kwargs)
    return res, time.perf_counter() - t0


# =========================================================================== data
@functools.lru_cache(maxsize=16)
def load_sequence(data_dir: str, cond: str) -> Dict[str, Any]:
    p = Path(data_dir + cond)
    poses = np.load(str(p / "poses_gt.npy"))
    markers = np.load(str(p / "markers_gt.npy"))
    return dict(
        p=p, poses=poses,
        landmarks={int(m[0]): m[1:] for m in markers},
        imgs=sorted((p / "images").glob("*.jpg")),
        gt=bl.load_meas_gt(p / "meas_gt.jsonl"),
    )


def find_checkpoint(cfg, backbone, head, seed) -> Tuple[Path, int]:
    root = Path(cfg.get("checkpoint_dir", "checkpoints"))
    p = root / f"{backbone}_{head}_seed{seed}" / "model_final.pt"
    if p.exists():
        return p, seed
    if cfg.get("allow_seed_fallback", False):
        p42 = root / f"{backbone}_{head}_seed42" / "model_final.pt"
        if p42.exists():
            print(f"[warn] seed fallback: {p} missing, using {p42}")
            return p42, 42
    raise FileNotFoundError(f"checkpoint missing: {p}")


def _model_cost(model, hw) -> Tuple[float, float]:
    params = float(sum(p.numel() for p in model.parameters()))
    flops = NAN
    try:  # signature of compute_model_compute_cost is assumed: (model, input_shape) -> dict
        c = compute_model_compute_cost(model, (1, 3, hw[0], hw[1]))
        if isinstance(c, dict):
            flops = float(c.get("flops", c.get("macs", NAN)))
    except Exception:
        pass
    return params, flops


def get_detections(spec, backbone, seed, cond, data_dir, cfg, dev) -> Tuple[list, Dict[str, Any]]:
    """Per-frame detections for one (detector, backbone, head, seed, condition); cached on disk."""
    seq = load_sequence(data_dir, cond)
    N = len(seq["poses"])
    if len(seq["imgs"]) < N:
        raise FileNotFoundError(f"{seq['p']}: {len(seq['imgs'])} images for {N} poses")
    thr = float(cfg.get("score_threshold", 0.3))
    tag = _slug(Path(data_dir + cond).name)
    if spec["detector"] == "fiducial":
        key = f"fiducial_{tag}"
    else:
        key = f"{backbone}_{spec['head']}_s{seed}_{tag}_th{thr}"
    path = Path(cfg["_det_dir"]) / f"{key}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)

    dets, lat = [], []
    info: Dict[str, Any] = dict(ckpt_seed=seed)
    if spec["detector"] == "fiducial":
        fc = cfg["fiducial"]
        calib = np.load(fc["intrinsics"])
        K, dist = calib["K"], calib["dist"]
        for i in range(N):
            img = cv2.imread(str(seq["imgs"][i]))
            t0 = time.perf_counter()
            dets.append(bl.detect_fiducial(img, K, dist, fc["marker_size_m"],
                                           fc.get("dictionary", "DICT_APRILTAG_36h11")))
            lat.append((time.perf_counter() - t0) * 1e3)
        info.update(params=0.0, flops=0.0)
    else:
        ckpt, info["ckpt_seed"] = find_checkpoint(cfg, backbone, spec["head"], seed)
        model = MarkerModel(backbone_type=backbone, head_type=spec["head"]).to(dev)
        missing, unexpected = model.load_state_dict(torch.load(str(ckpt), map_location=dev), strict=False)
        bad = [k for k in list(missing) + list(unexpected) if "num_batches_tracked" not in k]
        if bad:
            raise RuntimeError(f"state_dict mismatch for {ckpt}: {bad[:5]}")
        model.eval()
        hw = None
        for i in range(N):
            img_bgr = cv2.imread(str(seq["imgs"][i]))
            hw = hw or img_bgr.shape[:2]
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                d = model.predict(t, score_threshold=thr)[0]
            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            dets.append(list(d))
        info["params"], info["flops"] = _model_cost(model, hw)
    lat = np.asarray(lat[3:] if len(lat) > 8 else lat)  # drop warm-up frames
    info.update(lat_median_ms=float(np.median(lat)), lat_p99_ms=float(np.percentile(lat, 99)),
                device=str(dev))
    with open(path, "wb") as f:
        pickle.dump((dets, info), f)
    return dets, info


# =========================================================================== validation-time fits (no test leakage)
def _require_val(cfg):
    val = cfg.get("val_condition")
    if not val:
        raise ValueError("val_condition is required (fixed R / calibration must not be tuned on test data)")
    if val in cfg["conditions"]:
        raise ValueError(f"val_condition '{val}' is also a test condition -> leakage")
    return val


def _cached_json(cfg, key, fn):
    path = Path(cfg["_fit_dir"]) / f"{_slug(key)}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    out = fn()
    with open(path, "w") as f:
        json.dump(out, f, default=_json_default)
    return out


def tune_fixed_R(spec, backbone, seed, data_dir, cfg, dev) -> Dict[str, Any]:
    """Initialise from val residual RMS, then grid a global scale (and kernel parameter) to minimise val ATE."""
    val = _require_val(cfg)
    key = f"fixedR_{backbone}_{spec['head']}_{spec['detector']}_s{seed}_{spec['kernel']}_{int(spec['adaptive'])}"

    def _fit():
        dets, _ = get_detections(spec, backbone, seed, val, data_dir, cfg, dev)
        seq = load_sequence(data_dir, val)
        res, _, _ = bl.residuals_and_features(dets, bl.match_to_gt(dets, seq["gt"]))
        sigma0 = bl.fit_fixed_sigma(res)
        kgrid = cfg.get("kernel_grid", {}).get(spec["kernel"], [None]) if spec["kernel"] in ("huber", "dcs") else [None]
        best = None
        for mult, kp in itertools.product(cfg.get("fixed_R_grid", [0.5, 1.0, 2.0]), kgrid):
            m, h, extra = backend_settings(spec, "A", kp)
            r, _ = run_backend("localization", seq, cfg.get("tune_odometry", 0.02), seed,
                               bl.apply_fixed(dets, sigma0 * mult), m, h, True, extra)
            ate = float(r["ate_rmse"])
            if best is None or ate < best["val_ate"]:
                best = dict(sigma=(sigma0 * mult).tolist(), mult=mult, kernel_param=kp, val_ate=ate)
        return best

    return _cached_json(cfg, key, _fit)


def fit_handcrafted_val(spec, backbone, seed, data_dir, cfg, dev) -> np.ndarray:
    val = _require_val(cfg)
    key = f"hand_{backbone}_{spec['head']}_{spec['detector']}_s{seed}"

    def _fit():
        dets, _ = get_detections(spec, backbone, seed, val, data_dir, cfg, dev)
        seq = load_sequence(data_dir, val)
        res, rho, th = bl.residuals_and_features(dets, bl.match_to_gt(dets, seq["gt"]))
        return bl.fit_handcrafted(res, rho, th).tolist()

    return np.asarray(_cached_json(cfg, key, _fit))


def fit_temperature(spec, backbone, seed, mode, data_dir, cfg, dev) -> np.ndarray:
    """Per-dimension temperature T so that RMS(z)=1 on val, where z = residual / effective sigma."""
    eff = _eff_sigma()
    if eff is None:
        raise RuntimeError("effective_sigma not importable (adjust import in _eff_sigma) -> cannot calibrate")
    val = _require_val(cfg)
    key = f"temp_{backbone}_{spec['head']}_s{seed}_m{mode}"

    def _fit():
        dets, _ = get_detections(spec, backbone, seed, val, data_dir, cfg, dev)
        seq = load_sequence(data_dir, val)
        matches = bl.match_to_gt(dets, seq["gt"])
        res, _, _ = bl.residuals_and_features(dets, matches)
        sig = []
        for (f, k) in matches:
            d = dets[f][k]
            scale = np.array([d[s] for s in bl.SCALE_KEYS])
            nu = np.array([d.get(n, 3.0) for n in bl.NU_KEYS])
            sig.append(eff(scale, spec["head"], nu, "variance") if mode == "A" else scale)
        z2 = (res / np.asarray(sig)) ** 2
        return np.sqrt(np.mean(z2, axis=0)).tolist()

    return np.asarray(_cached_json(cfg, key, _fit))


def apply_noise(dets, spec, backbone, seed, mode, calibration, seq, data_dir, cfg, dev):
    noise = spec["noise"]
    if noise == "net":
        if calibration == "on":
            dets = bl.scale_by(dets, fit_temperature(spec, backbone, seed, mode, data_dir, cfg, dev))
        return dets, {}
    if noise == "fixed":
        fit = tune_fixed_R(spec, backbone, seed, data_dir, cfg, dev)
        return bl.apply_fixed(dets, fit["sigma"]), fit
    if noise == "handcrafted":
        return bl.apply_handcrafted(dets, fit_handcrafted_val(spec, backbone, seed, data_dir, cfg, dev)), {}
    if noise == "oracle":  # upper bound: uses test GT by design
        return bl.apply_oracle_stratum(dets, seq["gt"]), {}
    raise ValueError(noise)


# =========================================================================== measurement-level metrics
def measurement_metrics(dets, gt, bmode, bhead) -> Dict[str, float]:
    keys = ["meas_rmse_az", "meas_rmse_el", "meas_rmse_rho", "meas_z_rms",
            "meas_cov68", "meas_cov95", "meas_n_matched", "meas_fp_rate"]
    out = {k: NAN for k in keys}
    matches = bl.match_to_gt(dets, gt)
    if not matches:
        return out
    res, _, _ = bl.residuals_and_features(dets, matches)
    out["meas_rmse_az"], out["meas_rmse_el"], out["meas_rmse_rho"] = np.sqrt(np.mean(res ** 2, 0)).tolist()
    out["meas_n_matched"] = float(len(matches))
    out["meas_fp_rate"] = 1.0 - len(matches) / max(sum(len(x) for x in dets), 1)
    eff = _eff_sigma()
    if eff is not None:
        sig = []
        for (f, k) in matches:
            d = dets[f][k]
            scale = np.array([d[s] for s in bl.SCALE_KEYS])
            nu = np.array([d.get(n, 3.0) for n in bl.NU_KEYS])
            sig.append(eff(scale, bhead, nu, "variance") if bmode == "A" else scale)
        z = np.abs(res / np.asarray(sig))
        out["meas_z_rms"] = float(np.sqrt(np.mean(z ** 2)))
        out["meas_cov68"], out["meas_cov95"] = float(np.mean(z < 1.0)), float(np.mean(z < 1.96))
    return out


# =========================================================================== single trial
def run_experiment_trial(method, backbone, seed, mode, task, condition, odometry_level,
                         association, calibration, data_dir, cfg, device="cuda") -> Dict[str, Any]:
    dev = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    spec = resolve_method(method, cfg.get("baseline_head", "mse_fixed"))
    seq = load_sequence(data_dir, condition)
    N = len(seq["poses"])
    spacing = float(cfg.get("marker_spacing_m", 1.5))

    rec: Dict[str, Any] = dict(
        method=method, family=spec["family"], head=spec["head"], backbone=backbone, seed=seed,
        mode=mode, task=task, scene=_slug(Path(data_dir + condition).name), condition=condition,
        calibration=calibration, kernel=spec["kernel"], noise_source=spec["noise"],
        adaptive_R=bool(spec["adaptive"]), odometry_level=odometry_level,
        drift_to_spacing=float(odometry_level / spacing),
        association=association, assoc_protocol="A" if association == "oracle" else "B",
        num_frames=N, status="ok", error="",
    )
    try:
        dets, info = get_detections(spec, backbone, seed, condition, data_dir, cfg, dev)
        dets, fit = apply_noise(dets, spec, backbone, seed, mode, calibration, seq, data_dir, cfg, dev)
        bmode, bhead, extra = backend_settings(spec, mode, fit.get("kernel_param"))
        res, t_backend = run_backend(task, seq, odometry_level, seed, dets, bmode, bhead,
                                     association == "oracle", extra)
    except UnsupportedBackend as e:
        rec.update(status="unsupported", error=str(e), ate_rmse=NAN, is_failure=False)
        return rec
    except Exception as e:  # recorded, not cached -> retried on next run
        rec.update(status="error", error=_describe(e)[:500], ate_rmse=NAN, is_failure=False)
        return rec

    ate = float(res["ate_rmse"])
    thr = float(cfg.get("failure_threshold_m", 1.0))
    scalar = lambda k: NAN if res.get(k) is None else float(res.get(k, NAN))
    rec.update(
        ate_rmse=ate, is_failure=bool(ate > thr),
        accepted_associations=res.get("accepted_associations", res.get("num_marker_factors", 0)),
        # compute accounting (protocol sec. 10)
        params=info.get("params", NAN), flops=info.get("flops", NAN),
        lat_median_ms=info.get("lat_median_ms", NAN), lat_p99_ms=info.get("lat_p99_ms", NAN),
        lat_device=info.get("device", ""), ckpt_seed=info.get("ckpt_seed", seed),
        backend_time_s=t_backend,
        e2e_ms_per_frame=info.get("lat_median_ms", NAN) + 1e3 * t_backend / max(N, 1),
        fixedR_sigma=json.dumps(fit.get("sigma")) if fit else "",
        fixedR_mult=fit.get("mult", NAN), kernel_param=fit.get("kernel_param") or NAN,
        **measurement_metrics(dets, seq["gt"], bmode, bhead),
        **{k: scalar(k) for k in METRIC_KEYS},
    )
    return rec


# =========================================================================== matrix
def iter_trials(cfg) -> Iterator[Dict[str, Any]]:
    for method in list(cfg["heads"]) + list(cfg.get("baselines", [])):
        spec = resolve_method(method, cfg.get("baseline_head", "mse_fixed"))
        bbs = ["none"] if spec["detector"] == "fiducial" else cfg["backbones"]
        no_mode = spec["family"] == "baseline" or spec["head"] in MODE_AGNOSTIC_HEADS
        modes = ["A"] if no_mode else cfg["modes"]
        cals = cfg.get("calibration", ["off"]) if (spec["family"] == "learned" and spec["noise"] == "net") else ["off"]
        for bb, s, mode, task, assoc, odom, cond, cal in itertools.product(
                bbs, cfg["seeds"], modes, cfg["tasks"], cfg["association"],
                cfg["odometry_noise_levels"], cfg["conditions"], cals):
            yield dict(method=method, backbone=bb, seed=s, mode=mode, task=task, association=assoc,
                       odometry_level=odom, condition=cond, calibration=cal)


def preflight(cfg, data_dir) -> None:
    """Fail fast (before any trial) when required data is missing; warn about missing checkpoints."""
    specs = [resolve_method(m, cfg.get("baseline_head", "mse_fixed"))
             for m in list(cfg["heads"]) + list(cfg.get("baselines", []))]
    needs_val = any(sp["noise"] in ("fixed", "handcrafted") for sp in specs) or "on" in cfg.get("calibration", ["off"])
    problems, conds = [], list(cfg["conditions"])
    if needs_val:
        if cfg.get("val_condition"):
            conds.append(cfg["val_condition"])
        else:
            problems.append("config has no val_condition, but fixed-R / hand-crafted R / calibration need one")
    for c in conds:
        p = Path(data_dir + c)
        role = "val" if c == cfg.get("val_condition") else "test"
        for fn in ("poses_gt.npy", "markers_gt.npy"):
            if not (p / fn).exists():
                problems.append(f"[{role}] missing {p / fn}")
        if (p / "poses_gt.npy").exists():
            n, k = len(np.load(str(p / "poses_gt.npy"))), len(list((p / "images").glob("*.jpg")))
            if k < n:
                problems.append(f"[{role}] {p}: {k} images for {n} poses")
        if not (p / "meas_gt.jsonl").exists():
            print(f"[warn] {p / 'meas_gt.jsonl'} missing: oracle association, fixed-R tuning, hand-crafted/oracle R "
                  f"and measurement metrics will fail")
    if any(sp["detector"] == "fiducial" for sp in specs) and not Path(cfg.get("fiducial", {}).get("intrinsics", "")).is_file():
        problems.append("fiducial baselines need fiducial.intrinsics (.npz with K, dist)")
    missing = []
    heads = {sp["head"] for sp in specs if sp["detector"] == "net"}
    for h, bb, sd in itertools.product(sorted(heads), cfg["backbones"], cfg["seeds"]):
        try:
            find_checkpoint(cfg, bb, h, sd)
        except FileNotFoundError as e:
            missing.append(str(e))
    if problems:
        print("\n=== PREFLIGHT FAILED ===\n  " + "\n  ".join(problems))
        print(f"  (data_dir prefix = '{data_dir}', conditions = {conds})")
        raise SystemExit(1)
    if missing:
        print(f"[warn] {len(missing)} checkpoints missing; those trials will be recorded as errors, e.g.:")
        for m in missing[:5]:
            print("   ", m)


def run_experiment_matrix(config_path, data_dir, smoke=False, force=False, device="cuda") -> pd.DataFrame:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if smoke:
        cfg.update(heads=["mse_fixed", "gaussian", "student_t"],
                   baselines=["fixedR_cauchy", "handcraftedR", "oracleR"],
                   backbones=["resnet9", "resnet18"], seeds=[42], modes=["A"], tasks=["localization"],
                   association=["gated_nn", "oracle"], odometry_noise_levels=[0.01, 0.02],
                   conditions=["nominal"], calibration=["off"])
    out_file = Path(cfg.get("output_file", "results.parquet"))
    cache_dir = Path(cfg.get("cache_dir", "results_cache"))
    for sub in ("", "detections", "fits"):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)
    cfg["_det_dir"], cfg["_fit_dir"] = str(cache_dir / "detections"), str(cache_dir / "fits")
    if cfg.get("val_condition") in cfg["conditions"]:
        raise ValueError("val_condition must not be one of the test conditions")

    preflight(cfg, data_dir)
    trials = list(iter_trials(cfg))
    print(f">>> Experiment matrix: {len(trials)} trials | methods: {cfg['heads']} + {cfg.get('baselines', [])}")
    print(f"    backbones={cfg['backbones']} seeds={cfg['seeds']} modes={cfg['modes']} "
          f"assoc={cfg['association']} odom={cfg['odometry_noise_levels']} cond={cfg['conditions']}")

    tag = _slug(Path(data_dir).name)
    records = []
    for i, t in enumerate(trials, 1):
        key = _slug(f"{t['method']}_{t['backbone']}_s{t['seed']}_m{t['mode']}_{t['task']}_{t['association']}"
                    f"_odom{t['odometry_level']}_{t['condition']}_cal{t['calibration']}_{tag}")
        cpath = cache_dir / f"{key}.json"
        if cpath.exists() and not force:
            with open(cpath) as f:
                rec = json.load(f)
        else:
            rec = run_experiment_trial(data_dir=data_dir, cfg=cfg, device=device, **t)
            if rec["status"] != "error":
                with open(cpath, "w") as f:
                    json.dump(rec, f, default=_json_default)
        records.append(rec)
        ate = rec.get("ate_rmse", NAN)
        print(f"[{i}/{len(trials)}] {rec['status']:<11} {key} -> ATE=" + (f"{ate:.3f} m" if ate == ate else "n/a")
              + (f"  ({rec['error'][:220]})" if rec["error"] else ""))

    df = pd.DataFrame(records)
    df.to_parquet(out_file)
    print(f"\nSaved {len(df)} rows to {out_file}  "
          f"(ok={int((df.status == 'ok').sum())}, unsupported={int((df.status == 'unsupported').sum())}, "
          f"error={int((df.status == 'error').sum())})")
    analyze(df, cfg)
    return df


# =========================================================================== analysis
PAIR_KEYS = ["seed", "task", "association", "odometry_level", "condition"]


def _paired(a: pd.DataFrame, b: pd.DataFrame):
    m = a.merge(b, on=PAIR_KEYS, suffixes=("_a", "_b"))
    return m["ate_rmse_a"].to_numpy(), m["ate_rmse_b"].to_numpy()


def analyze(df: pd.DataFrame, cfg: Dict[str, Any]) -> None:
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        print("No successful runs to analyse.")
        return
    out_dir = Path(cfg.get("output_file", "results.parquet")).parent

    # ---- per-method summary (accuracy, failure rate, consistency, compute)
    grp = ["family", "method", "backbone", "mode", "calibration", "task", "association"]
    summ = ok.groupby(grp, dropna=False).agg(
        n=("ate_rmse", "size"), ate_mean=("ate_rmse", "mean"), ate_median=("ate_rmse", "median"),
        ate_p95=("ate_rmse", lambda x: x.quantile(0.95)), failure_rate=("is_failure", "mean"),
        nees_in_bounds=("nees_frac_in_bounds", "mean"), meas_z_rms=("meas_z_rms", "mean"),
        meas_cov95=("meas_cov95", "mean"), params=("params", "first"), flops=("flops", "first"),
        lat_median_ms=("lat_median_ms", "first"), e2e_ms=("e2e_ms_per_frame", "mean"),
    ).reset_index()
    summ.to_csv(out_dir / "summary_by_method.csv", index=False)
    print("\n=== Summary (head of summary_by_method.csv) ===")
    print(summ.sort_values("ate_mean").head(15).to_string(index=False))

    # ---- paired comparisons
    margin = float(cfg.get("margin_rel", 0.05))
    ref_bb = cfg.get("reference_backbone", "resnet18")
    primary = cfg.get("primary_head", "student_t")
    base = ok[ok["calibration"] == "off"]
    ref_all = base[(base["method"] == "mse_fixed")]
    rows = []

    def compare(label, sub, ref, **meta):
        a, b = _paired(sub, ref)
        if len(a) < 2:
            return
        ci = compute_paired_bootstrap_ci(a, b)
        row = dict(comparison=label, n_pairs=len(a), mean_a=float(a.mean()), mean_b=float(b.mean()),
                   mean_diff=ci["mean_diff"], ci_lower=ci["ci_lower"], ci_upper=ci["ci_upper"], **meta)
        if label != "baseline_vs_primary":
            t = tost_equivalence_test(a, b, margin_rel=margin)
            row.update(equivalent=bool(t["is_equivalent"]), p_tost=float(t["p_tost"]))
        rows.append(row)

    learned = ok[(ok["family"] == "learned") & (ok["method"] != "mse_fixed")]
    # (1) primary non-inferiority: small backbone + NLL head vs reference backbone + MSE-F
    ref = ref_all[ref_all["backbone"] == ref_bb]
    for (head, mode, cal, bb), sub in learned[learned["backbone"] != ref_bb].groupby(
            ["method", "mode", "calibration", "backbone"]):
        compare("noninferiority_vs_ref", sub, ref, head=head, mode=mode, calibration=cal, backbone=bb,
                reference=f"mse_fixed@{ref_bb}", primary=bool(head == primary))
    # (2) head effect at fixed backbone: NLL head vs MSE-F on the same backbone
    for (head, mode, cal, bb), sub in learned.groupby(["method", "mode", "calibration", "backbone"]):
        r = ref_all[ref_all["backbone"] == bb]
        compare("head_effect_same_backbone", sub, r, head=head, mode=mode, calibration=cal, backbone=bb,
                reference=f"mse_fixed@{bb}", primary=bool(head == primary))
    # (3) classical baselines vs primary head on the same backbone (bootstrap only)
    prim = learned[(learned["method"] == primary) & (learned["calibration"] == "off")]
    for (m, bb), sub in ok[ok["family"] == "baseline"].groupby(["method", "backbone"]):
        p = prim if bb == "none" else prim[prim["backbone"] == bb]
        if p.empty:
            continue
        compare("baseline_vs_primary", sub, p, head=m, mode="A", calibration="off", backbone=bb,
                reference=f"{primary}", primary=False)

    if rows:
        comp = pd.DataFrame(rows)
        for lab in ("noninferiority_vs_ref", "head_effect_same_backbone"):
            mask = (comp["comparison"] == lab)
            if mask.any():
                comp.loc[mask, "p_holm"] = holm(comp.loc[mask, "p_tost"].to_numpy())
        comp.to_csv(out_dir / "analysis_comparisons.csv", index=False)
        print(f"\n=== Paired comparisons (margin={margin:.0%}, Holm-adjusted within each family) ===")
        print(comp.to_string(index=False))
    print("\nNOTE: with one trajectory per condition, CIs reflect seed + odometry-noise variability only, "
          "not sequence-to-sequence variability. Add more sequences/scenes before claiming generality.")


# =========================================================================== CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Full Experiment Matrix")
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--data_dir", default="data/blender/room1_",
                    help="prefix; the condition name is appended (room1_ + nominal / low_light / val ...)")
    ap.add_argument("--smoke", action="store_true", help="reduced matrix for quick verification")
    ap.add_argument("--force", action="store_true", help="ignore the per-trial JSON cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyze_only", action="store_true", help="re-run analysis on the saved parquet")
    args = ap.parse_args()

    if args.analyze_only:
        with open(args.config) as f:
            _cfg = yaml.safe_load(f)
        analyze(pd.read_parquet(_cfg.get("output_file", "results.parquet")), _cfg)
    else:
        run_experiment_matrix(args.config, args.data_dir, smoke=args.smoke, force=args.force, device=args.device)

