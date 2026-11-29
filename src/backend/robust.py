"""
Shared marker-graph solver with optional robust kernels and innovation-adaptive R.

Used by run_localization_known_map (slam.py) and run_slam_unknown_map (slam_unkown.py), so both
back-ends support the same extra options and the experiment runner can pass them through
`call_backend`:

    robust_kernel : None | "huber" | "dcs" | "cauchy"
                    Replaces the head's IRLS weights (Mode-B Student-t etc.) by the kernel's per-dimension
                    IRLS weight on the whitened residual. Meant for the fixed-R baselines (head=mse_fixed).
    kernel_param  : Huber k (default 1.345), DCS phi (default 1.0), Cauchy c (default 1.0).
    adaptive_R    : Causal windowed NIS matching on the marker factors (see NISAdaptiveScale). After each
                    solve, every factor's sigma is multiplied by sqrt(scale_t), where scale_t follows the mean
                    whitened chi2/3 of the preceding `adapt_window` factors (in frame order); then the graph
                    is re-solved. This is a SMOOTHER-residual variant of innovation adaptation: post-fit
                    residuals are smaller than filter innovations, so the estimated scale is biased low.
                    State this in the paper.

All weights are IRLS weights w = rho'(r)/r per measurement dimension, the same convention as
MarkerMeasurementFactor.compute_irls_weight, and are passed to make_gtsam_marker_factor(irls_weights=w).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import gtsam
except ImportError:  # pragma: no cover
    gtsam = None

from src.backend.factors import MarkerMeasurementFactor, make_gtsam_marker_factor
from src.baselines.baselines import NISAdaptiveScale, cauchy_weight, dcs_weight, huber_weight
# from src.baselines import baselines as bl

NO_IRLS_HEADS = ("gaussian", "gaussian_beta", "mse_fixed")
KERNELS = ("huber", "dcs", "cauchy")
_DEFAULT_PARAM = {"huber": 1.345, "dcs": 1.0, "cauchy": 1.0}


# --------------------------------------------------------------------------- kernels
def check_kernel(robust_kernel: Optional[str]) -> None:
    if robust_kernel is not None and robust_kernel not in KERNELS:
        raise ValueError(f"unknown robust_kernel '{robust_kernel}', expected one of {KERNELS}")


def kernel_weight(r_white, kernel: str, param: Optional[float] = None) -> np.ndarray:
    p = _DEFAULT_PARAM[kernel] if param is None else float(param)
    r = np.asarray(r_white, dtype=np.float64)
    if kernel == "huber":
        return huber_weight(r, p)
    if kernel == "dcs":
        return dcs_weight(r, p)
    if kernel == "cauchy":
        return cauchy_weight(r, p)
    raise ValueError(kernel)


def irls_weights(helper, r_white, robust_kernel: Optional[str] = None,
                 kernel_param: Optional[float] = None) -> np.ndarray:
    """Kernel weights if a kernel is requested (they replace the head's own weights), else the head's."""
    if robust_kernel is None:
        return helper.compute_irls_weight(r_white)
    return kernel_weight(r_white, robust_kernel, kernel_param)


def needs_irls(mode: str, head_type: str, robust_kernel: Optional[str] = None) -> bool:
    return robust_kernel is not None or (mode == "B" and head_type not in NO_IRLS_HEADS)


# --------------------------------------------------------------------------- entries / helpers
def entry_from_det(pose_key: int, landmark_key: int, det: Dict[str, Any], frame: int) -> Dict[str, Any]:
    return dict(
        pose_key=pose_key, landmark_key=landmark_key, frame=int(frame),
        z=np.array([det["azimuth"], det["elevation"], det["rho"]], dtype=np.float64),
        scale=np.array([det["scale_azimuth"], det["scale_elevation"], det["scale_rho"]], dtype=np.float64),
        nu=np.array([det.get("nu_azimuth", 3.0), det.get("nu_elevation", 3.0), det.get("nu_rho", 3.0)],
                    dtype=np.float64),
    )


def _build_helpers(entries: List[Dict[str, Any]], mode: str, head_type: str,
                   sigma_mult: Optional[np.ndarray] = None) -> List[MarkerMeasurementFactor]:
    """Native scale is multiplied by sigma_mult (all heads' effective sigma is linear in the native scale)."""
    out = []
    for i, e in enumerate(entries):
        m = 1.0 if sigma_mult is None else float(sigma_mult[i])
        out.append(MarkerMeasurementFactor(
            pose_key=e["pose_key"], landmark_key=e["landmark_key"], measurement=e["z"],
            scale=e["scale"] * m, mode=mode, head_type=head_type, nu=e["nu"]))
    return out


def _whitened(helper, estimate) -> np.ndarray:
    r, _, _ = helper.evaluate_residual(estimate.atPose3(helper.pose_key).matrix(),
                                       estimate.atPoint3(helper.landmark_key))
    return r


def _nis_sigma_multipliers(base_helpers, estimate, entries, window: int) -> np.ndarray:
    """Causal (frame-ordered) windowed NIS matching -> per-factor sigma multiplier sqrt(scale_t)."""
    order = np.argsort([e["frame"] for e in entries], kind="stable")
    ada = NISAdaptiveScale(window=window)
    mult = np.ones(len(entries))
    for k in order:
        mult[k] = np.sqrt(ada.scale)          # scale known BEFORE seeing this factor (causal)
        r = _whitened(base_helpers[k], estimate)
        ada.update(float(r @ r), 3)
    return mult


# --------------------------------------------------------------------------- solver
def solve_marker_graph(
    base_graph,
    init_values,
    entries: List[Dict[str, Any]],
    mode: str,
    head_type: str,
    robust_kernel: Optional[str] = None,
    kernel_param: Optional[float] = None,
    adaptive_R: bool = False,
    n_irls: int = 5,
    n_adapt: int = 2,
    adapt_window: int = 30,
    lm_params=None,
) -> Tuple[Any, Any, List[MarkerMeasurementFactor], Dict[str, float]]:
    """Batch LM with IRLS (head weights or robust kernel) and optional adaptive-R passes.

    Returns (estimate, last_graph, helpers_used, diagnostics). `helpers_used` and `last_graph` are what
    residual_metrics / pose_covariances should consume (they carry the final adapted sigmas)."""
    if gtsam is None:
        raise RuntimeError("GTSAM is required.")
    check_kernel(robust_kernel)
    params = lm_params if lm_params is not None else gtsam.LevenbergMarquardtParams()
    use_irls = needs_irls(mode, head_type, robust_kernel)
    n_iter = n_irls if use_irls else 1
    n_passes = n_adapt if (adaptive_R and entries) else 1

    base_helpers = _build_helpers(entries, mode, head_type)
    helpers = base_helpers
    estimate = gtsam.Values(init_values)
    graph = gtsam.NonlinearFactorGraph(base_graph)
    mult = np.ones(len(entries))

    for p in range(n_passes):
        helpers = base_helpers if p == 0 else _build_helpers(entries, mode, head_type, mult)
        weights = [np.ones(3) for _ in helpers]
        for it in range(n_iter):
            graph = gtsam.NonlinearFactorGraph(base_graph)
            for h, w in zip(helpers, weights):
                graph.add(make_gtsam_marker_factor(h, irls_weights=w))
            estimate = gtsam.LevenbergMarquardtOptimizer(graph, estimate, params).optimize()
            if use_irls and it < n_iter - 1:
                weights = [irls_weights(h, _whitened(h, estimate), robust_kernel, kernel_param) for h in helpers]
        if adaptive_R and p < n_passes - 1:
            mult = _nis_sigma_multipliers(base_helpers, estimate, entries, adapt_window)

    diag: Dict[str, float] = {}
    if adaptive_R and len(entries):
        diag.update(adaptive_mult_mean=float(np.mean(mult)), adaptive_mult_max=float(np.max(mult)))
    return estimate, graph, helpers, diag
