"""slam
Factor-Graph Back-End Runner: Known Map Localization and SLAM.
Integrates GTSAM factor graph optimization (Levenberg-Marquardt),
custom robust weighting loops (Mode A and Mode B), optional robust kernels / adaptive R
(see src/backend/robust.py), and evaluation metrics (ATE, RPE, NEES).
"""

import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

# Safe GTSAM imports
try:
    import gtsam
    from gtsam import symbol
except ImportError:
    gtsam = None

from src.backend.association import DataAssociator
from src.backend.robust import solve_marker_graph, check_kernel, entry_from_det
# NOTE: move slam_metrics.py to src/backend/metrics.py and update this import if you like
from src.backend.slam_metrics import (trajectory_metrics, pose_covariances, nees_metrics,
                          residual_metrics, print_metrics)
# The real unknown-map implementation lives in slam_unkown.py (the old stub here was removed).
# Re-exported so `from src.backend.slam import run_slam_unknown_map` keeps working.
from src.backend.slam_unkown import run_slam_unknown_map, _oracle_matches  # noqa: F401


def run_localization_known_map(
    poses_gt: np.ndarray,
    odometry_poses: np.ndarray,
    odometry_covs: np.ndarray,
    detections_by_frame: List[List[Dict[str, Any]]],
    map_landmarks: Dict[int, np.ndarray],
    mode: str = "B",
    head_type: str = "student_t",
    oracle: bool = False,
    gts_by_frame: Optional[List[List[Dict[str, Any]]]] = None,
    compute_nees: bool = True,
    rpe_deltas: Tuple[int, ...] = (1, 10),
    robust_kernel: Optional[str] = None,
    kernel_param: Optional[float] = None,
    adaptive_R: bool = False,
) -> Dict[str, Any]:
    """
    Runs factor-graph localization with a known landmark map.
    Returns estimated trajectory and ATE (Absolute Trajectory Error).

    oracle=True uses GT marker ids and REQUIRES gts_by_frame (each item needs 'marker_id' and
    'pixel_center'); each detection is matched to its nearest GT marker within 20 px. Previously a missing
    gts_by_frame silently fell back to gated association; that now raises.

    robust_kernel ("huber" | "dcs" | "cauchy"), kernel_param and adaptive_R: see src/backend/robust.py.
    """
    if gtsam is None:
        raise RuntimeError("GTSAM is required for run_localization_known_map.")
    if oracle and gts_by_frame is None:
        raise ValueError("oracle=True requires gts_by_frame.")
    check_kernel(robust_kernel)

    t_start = time.perf_counter()
    N = len(poses_gt)
    associator = DataAssociator(head_type=head_type)

    initial_estimate = gtsam.Values()

    odom_poses_world = np.zeros_like(poses_gt)
    odom_poses_world[0] = poses_gt[0].copy()
    for i in range(N - 1):
        odom_poses_world[i + 1] = odom_poses_world[i] @ odometry_poses[i]

    num_accepted_associations = 0
    unique_landmarks_to_add = set()
    factors_info = []

    for f_idx in range(N):
        dets = detections_by_frame[f_idx]
        if not dets:
            continue

        if oracle:
            for d_idx, lm_id in _oracle_matches(dets, gts_by_frame[f_idx]):
                if lm_id in map_landmarks:
                    factors_info.append((f_idx, lm_id, dets[d_idx]))
                    unique_landmarks_to_add.add(lm_id)
                    num_accepted_associations += 1
        else:
            # Use accumulated odometry pose rather than ground truth
            matches = associator.associate_known_map(dets, odom_poses_world[f_idx], map_landmarks)
            for d_idx, lm_id in matches:
                if lm_id in map_landmarks:
                    factors_info.append((f_idx, lm_id, dets[d_idx]))
                    unique_landmarks_to_add.add(lm_id)
                    num_accepted_associations += 1

    # Marker observation entries (the solver builds the factor wrappers, incl. adapted sigmas)
    entries = [
        entry_from_det(symbol("x", f_idx), symbol("l", lm_id), det, f_idx)
        for f_idx, lm_id, det in factors_info
    ]

    # Base graph (prior + landmark priors + odometry)
    base_graph = gtsam.NonlinearFactorGraph()
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01]))
    T0 = gtsam.Pose3(gtsam.Rot3(poses_gt[0][:3, :3]), gtsam.Point3(poses_gt[0][:3, 3]))
    base_graph.add(gtsam.PriorFactorPose3(symbol("x", 0), T0, prior_noise))
    initial_estimate.insert(symbol("x", 0), T0)

    lm_noise = gtsam.noiseModel.Isotropic.Sigma(3, 0.005)   # map accuracy
    for lm_id in sorted(unique_landmarks_to_add):
        p = map_landmarks[lm_id]
        key = symbol("l", lm_id)
        initial_estimate.insert(key, gtsam.Point3(*map(float, p)))
        base_graph.add(gtsam.PriorFactorPoint3(key, gtsam.Point3(*map(float, p)), lm_noise))
    curr_pose = poses_gt[0].copy()
    for i in range(N - 1):
        rel_T = odometry_poses[i]
        curr_pose = curr_pose @ rel_T
        pose_val = gtsam.Pose3(gtsam.Rot3(curr_pose[:3, :3]), gtsam.Point3(curr_pose[:3, 3]))
        initial_estimate.insert(symbol("x", i + 1), pose_val)

        odom_noise = gtsam.noiseModel.Gaussian.Covariance(odometry_covs[i])
        rel_pose3 = gtsam.Pose3(gtsam.Rot3(rel_T[:3, :3]), gtsam.Point3(rel_T[:3, 3]))
        base_graph.add(gtsam.BetweenFactorPose3(symbol("x", i), symbol("x", i + 1), rel_pose3, odom_noise))

    # IRLS (head weights in Mode B, or robust kernel) and optional adaptive-R passes
    result, iter_graph, marker_helpers, solver_diag = solve_marker_graph(
        base_graph, initial_estimate, entries, mode, head_type,
        robust_kernel=robust_kernel, kernel_param=kernel_param, adaptive_R=adaptive_R,
    )

    # Extract estimated poses
    est_poses = np.zeros((N, 4, 4), dtype=np.float64)
    for i in range(N):
        p_opt = result.atPose3(symbol('x', i))
        est_poses[i, :3, :3] = p_opt.rotation().matrix()
        est_poses[i, :3, 3] = p_opt.translation()

    # ---- Metrics -------------------------------------------------------------
    metrics = trajectory_metrics(est_poses, poses_gt, rpe_deltas=rpe_deltas,
                                 baseline=odom_poses_world)   # baseline = odometry-only dead reckoning
    metrics.update(residual_metrics(marker_helpers, result))
    if compute_nees:
        covs = pose_covariances(iter_graph, result, N, symbol)
        metrics.update(nees_metrics(est_poses, poses_gt, covs))
        metrics["pose_covariances"] = covs

    return {
        **metrics,   # ate_rmse, ate_aligned_rmse, ate_rot_deg_rmse, rpe_*, drift_percent, anees*, ...
        **solver_diag,
        "max_error": metrics["ate_max"],   # backwards compatible key
        "accepted_associations": num_accepted_associations,
        "num_landmarks_used": len(unique_landmarks_to_add),
        "num_frames": N,
        "estimated_poses": est_poses,
        "runtime_s": time.perf_counter() - t_start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Factor Graph Localization / SLAM")
    parser.add_argument("--data_dir", type=str, default="data/blender/room1_medium_nominal")
    parser.add_argument("--mode", type=str, default="B", choices=["A", "B"])
    parser.add_argument("--head", type=str, default="student_t")
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint model_final.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--robust_kernel", type=str, default=None, choices=[None, "huber", "dcs", "cauchy"])
    parser.add_argument("--kernel_param", type=float, default=None)
    parser.add_argument("--adaptive_R", action="store_true")
    args = parser.parse_args()

    p_data = Path(args.data_dir)
    poses_gt = np.load(str(p_data / "poses_gt.npy"))
    odom = np.load(str(p_data / "odometry.npz"))
    markers_gt = np.load(str(p_data / "markers_gt.npy"))

    map_landmarks = {int(m[0]): m[1:] for m in markers_gt}
    N = len(poses_gt)

    # GT measurements per frame (needed for oracle association)
    gts_by_frame: List[List[Dict[str, Any]]] = [[] for _ in range(N)]
    meas_gt_file = p_data / "meas_gt.jsonl"
    if meas_gt_file.exists():
        with open(meas_gt_file, "r") as f:
            for line in f:
                item = json.loads(line)
                if item["frame_idx"] < N:
                    gts_by_frame[item["frame_idx"]].append(item)

    # Determine checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        cand = Path(f"checkpoints/{args.backbone}_{args.head}_seed{args.seed}/model_final.pt")
        if cand.exists():
            ckpt_path = str(cand)

    # Run inference if checkpoint and images exist
    img_files = sorted((p_data / "images").glob("*.jpg"))
    detections_by_frame = [[] for _ in range(N)]

    if ckpt_path and Path(ckpt_path).exists() and img_files and len(img_files) >= N:
        import torch
        import cv2
        from src.models.model import MarkerModel
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {ckpt_path} for backend localization...")
        model = MarkerModel(backbone_type=args.backbone, head_type=args.head).to(dev)
        state = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(state, strict=False)
        model.eval()

        with torch.no_grad():
            for i in range(N):
                img_bgr = cv2.imread(str(img_files[i]))
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                t_img = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).to(dev)
                dets = model.predict(t_img, score_threshold=0.3)[0]
                detections_by_frame[i] = dets
    else:
        print("Using simulated / ground truth observation detections...")
        for f_idx, items in enumerate(gts_by_frame):
            for item in items:
                detections_by_frame[f_idx].append({
                    "pixel_center": item["pixel_center"],
                    "azimuth": float(item["azimuth"]),
                    "elevation": float(item["elevation"]),
                    "rho": float(item["rho"]),
                    "scale_azimuth": 0.02,
                    "scale_elevation": 0.02,
                    "scale_rho": 0.05,
                    "nu_azimuth": 3.0,
                    "nu_elevation": 3.0,
                    "nu_rho": 3.0,
                })

    res = run_localization_known_map(
        poses_gt, odom["relative_poses"], odom["covariances"],
        detections_by_frame, map_landmarks, mode=args.mode, head_type=args.head, oracle=args.oracle,
        gts_by_frame=gts_by_frame if args.oracle else None,
        robust_kernel=args.robust_kernel, kernel_param=args.kernel_param, adaptive_R=args.adaptive_R,
    )
    print_metrics(res, f"Localization (Backbone: {args.backbone}, Head: {args.head}, Mode: {args.mode})")
    print(f"  Accepted associations       : {res.get('accepted_associations', 0)}")
    print(f"  Landmarks used / frames     : {res.get('num_landmarks_used', 0)} / {res.get('num_frames', N)}")
