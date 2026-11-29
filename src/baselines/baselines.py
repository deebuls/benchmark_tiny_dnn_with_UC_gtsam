"""
Baseline observation-noise models for the marker benchmark.

Every function maps  detections_by_frame -> detections_by_frame  by rewriting the
`scale_*` fields of each detection dict, so the factor-graph back-end stays unchanged.

Baselines (protocol section 8):
  * fixed R (per backbone, tuned on validation)         -> fit_fixed_sigma / apply_fixed
  * hand-crafted R(range, off-axis angle)               -> fit_handcrafted / apply_handcrafted
  * oracle per-stratum R (upper bound, uses test GT)    -> apply_oracle_stratum
  * robust kernels on fixed R (Huber / Cauchy / DCS)    -> *_weight (hook into IRLS in the factor)
  * innovation-adaptive R                               -> NISAdaptiveScale (hook into the back-end)
  * classical fiducial detector (AprilTag / ArUco)      -> detect_fiducial
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCALE_KEYS = ("scale_azimuth", "scale_elevation", "scale_rho")
NU_KEYS = ("nu_azimuth", "nu_elevation", "nu_rho")
SIGMA_FLOOR = 1e-4

Detections = List[List[dict]]
Match = Dict[Tuple[int, int], dict]  # (frame, det_index) -> gt measurement dict


# --------------------------------------------------------------------------- helpers
def _wrap(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def theta_of(az: float, el: float) -> float:
    """Off-axis bearing angle of a detection (radians)."""
    return float(np.arccos(np.clip(np.cos(az) * np.cos(el), -1.0, 1.0)))


def _with_scale(d: dict, sigma) -> dict:
    out = dict(d)
    for k, s in zip(SCALE_KEYS, sigma):
        out[k] = float(max(s, SIGMA_FLOOR))
    return out


def load_meas_gt(path) -> Dict[int, List[dict]]:
    """meas_gt.jsonl -> {frame_idx: [gt measurement dicts]}."""
    by_frame: Dict[int, List[dict]] = {}
    p = Path(path)
    if not p.exists():
        return by_frame
    with open(p, "r") as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                by_frame.setdefault(int(it["frame_idx"]), []).append(it)
    return by_frame


def match_to_gt(dets: Detections, gt_by_frame: Dict[int, List[dict]], max_px: float = 25.0) -> Match:
    """Match detections to GT measurements per frame.
    Uses marker_id when both sides have it, otherwise nearest pixel_center within max_px."""
    matches: Match = {}
    for f, frame_dets in enumerate(dets):
        gts = gt_by_frame.get(f, [])
        used = set()
        for k, d in enumerate(frame_dets):
            best, best_dist = None, max_px
            for j, g in enumerate(gts):
                if j in used:
                    continue
                if "marker_id" in d and "marker_id" in g:
                    if int(d["marker_id"]) != int(g["marker_id"]):
                        continue
                    dist = 0.0
                else:
                    dist = float(np.hypot(*(np.asarray(d["pixel_center"], float)
                                            - np.asarray(g["pixel_center"], float))))
                if dist <= best_dist:
                    best, best_dist = j, dist
            if best is not None:
                used.add(best)
                matches[(f, k)] = gts[best]
    return matches


def residuals_and_features(dets: Detections, matches: Match):
    """Returns residuals [n,3] (det - gt, azimuth wrapped), and per-detection range and off-axis angle."""
    res, rho, th = [], [], []
    for (f, k), g in matches.items():
        d = dets[f][k]
        res.append([_wrap(d["azimuth"] - g["azimuth"]),
                    d["elevation"] - g["elevation"],
                    d["rho"] - g["rho"]])
        rho.append(d["rho"])
        th.append(theta_of(d["azimuth"], d["elevation"]))
    return np.asarray(res, float).reshape(-1, 3), np.asarray(rho, float), np.asarray(th, float)


# --------------------------------------------------------------------------- fixed R
def fit_fixed_sigma(res: np.ndarray) -> np.ndarray:
    if len(res) == 0:
        raise ValueError("no matched detections to fit sigma on")
    return np.maximum(np.sqrt(np.mean(res ** 2, axis=0)), SIGMA_FLOOR)


def apply_fixed(dets: Detections, sigma) -> Detections:
    return [[_with_scale(d, sigma) for d in fr] for fr in dets]


def scale_by(dets: Detections, temperature) -> Detections:
    """Post-hoc calibration: multiply each native scale by a per-dimension temperature."""
    T = np.asarray(temperature, float) * np.ones(3)
    return [[_with_scale(d, [d[k] * t for k, t in zip(SCALE_KEYS, T)]) for d in fr] for fr in dets]


# --------------------------------------------------------------------------- hand-crafted R(range, angle)
def fit_handcrafted(res: np.ndarray, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """sigma_i = c0 + c1*rho + c2*theta, fit by least squares on |residual| / sqrt(2/pi)."""
    X = np.stack([np.ones_like(rho), rho, theta], axis=1)
    coefs = []
    for i in range(3):
        y = np.abs(res[:, i]) / np.sqrt(2.0 / np.pi)
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        coefs.append(c)
    return np.asarray(coefs)  # [3, 3]


def apply_handcrafted(dets: Detections, coefs: np.ndarray) -> Detections:
    out = []
    for fr in dets:
        row = []
        for d in fr:
            x = np.array([1.0, d["rho"], theta_of(d["azimuth"], d["elevation"])])
            row.append(_with_scale(d, coefs @ x))
        out.append(row)
    return out


# --------------------------------------------------------------------------- oracle per-stratum R
def apply_oracle_stratum(dets: Detections, gt_by_frame, n_rho: int = 4, n_theta: int = 3,
                         min_count: int = 10, fp_sigma: float = 1.0) -> Detections:
    """UPPER BOUND ONLY: uses test-set GT. Empirical residual RMS per (range x angle) bin.
    Unmatched detections (false positives) get a huge sigma, since an oracle knows they are wrong."""
    matches = match_to_gt(dets, gt_by_frame)
    res, rho, th = residuals_and_features(dets, matches)
    glob = fit_fixed_sigma(res)
    qr = np.quantile(rho, np.linspace(0, 1, n_rho + 1)[1:-1])
    qt = np.quantile(th, np.linspace(0, 1, n_theta + 1)[1:-1])
    br, bt = np.digitize(rho, qr), np.digitize(th, qt)
    table = {}
    for i in range(n_rho):
        for j in range(n_theta):
            m = (br == i) & (bt == j)
            table[(i, j)] = fit_fixed_sigma(res[m]) if m.sum() >= min_count else glob
    out = []
    for f, fr in enumerate(dets):
        row = []
        for k, d in enumerate(fr):
            if (f, k) in matches:
                i = int(np.digitize(d["rho"], qr))
                j = int(np.digitize(theta_of(d["azimuth"], d["elevation"]), qt))
                row.append(_with_scale(d, table[(i, j)]))
            else:
                row.append(_with_scale(d, np.full(3, fp_sigma)))
        out.append(row)
    return out


# --------------------------------------------------------------------------- robust kernel IRLS weights
# Hook these into MarkerMeasurementFactor.compute_irls_weight (applied to the whitened residual).
def huber_weight(r_white: np.ndarray, k: float = 1.345) -> np.ndarray:
    a = np.abs(r_white)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))


def cauchy_weight(r_white: np.ndarray, c: float = 1.0) -> np.ndarray:
    return 1.0 / (1.0 + (r_white / c) ** 2)


def dcs_weight(r_white: np.ndarray, phi: float = 1.0) -> np.ndarray:
    """Dynamic covariance scaling (Agarwal et al.): s = min(1, 2*phi/(phi + r^2)), IRLS weight s^2."""
    s = np.minimum(1.0, 2.0 * phi / (phi + r_white ** 2))
    return s ** 2


# --------------------------------------------------------------------------- innovation-adaptive R
class NISAdaptiveScale:
    """Windowed NIS-matching scale for R: R_t = scale_t * R0, with scale_t ~ mean(NIS)/dof (clipped).
    The back-end must call update(nis, dof) after each measurement update and multiply the next R by .scale."""

    def __init__(self, window: int = 30, lo: float = 0.25, hi: float = 4.0, alpha: float = 0.2):
        self.window, self.lo, self.hi, self.alpha = window, lo, hi, alpha
        self.buf: List[float] = []
        self.scale = 1.0

    def update(self, nis: float, dof: int) -> float:
        self.buf.append(float(nis) / max(dof, 1))
        self.buf = self.buf[-self.window:]
        target = float(np.clip(np.mean(self.buf), self.lo, self.hi))
        self.scale = (1 - self.alpha) * self.scale + self.alpha * target
        return self.scale


# --------------------------------------------------------------------------- classical fiducial detector
def detect_fiducial(img_bgr, K, dist, marker_size_m: float,
                    dictionary: str = "DICT_APRILTAG_36h11") -> List[dict]:
    """Classical detector -> detections in the same dict format (azimuth, elevation, rho).
    WARNING: the az/el convention below (az = atan2(x, z), el = atan2(-y, hypot(x, z)), camera x right,
    y down, z forward) must match compute_measurement_and_jacobians. Verify against meas_gt on a few frames.
    Requires OpenCV >= 4.7 (cv2.aruco.ArucoDetector)."""
    import cv2
    aruco = cv2.aruco
    det = aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, dictionary)),
                              aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(img_bgr)
    out: List[dict] = []
    if ids is None:
        return out
    s = marker_size_m / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
    for c, mid in zip(corners, ids.ravel()):
        pts = c.reshape(4, 2).astype(np.float32)
        ok, _, tvec = cv2.solvePnP(obj, pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        x, y, z = tvec.ravel()
        out.append({
            "marker_id": int(mid),
            "pixel_center": pts.mean(0).tolist(),
            "azimuth": float(np.arctan2(x, z)),
            "elevation": float(np.arctan2(-y, np.hypot(x, z))),
            "rho": float(np.linalg.norm(tvec)),
        })
    return out
