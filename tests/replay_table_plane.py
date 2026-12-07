"""Replay a TWIN_RECORD_DIR recording through twin_depot.table_plane and compare it with the recorded PnP.

The table plane is taken from the steadiest cube's median PnP pose in the window (camera must be fixed there),
standing in for the base marker.

    python tests/replay_table_plane.py data/vision/jitter-rec1 50 90 green [overlay.jpg]
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twin_depot import table_plane  # noqa: E402


def load(rec, r):
    img = cv2.imread(str(rec / r["file"]), cv2.IMREAD_REDUCED_COLOR_2 if r["reduced"] else cv2.IMREAD_COLOR)
    s = 0.5 if r["reduced"] else 1.0
    ests = [dict(e, box=[v * s for v in e["box"]], pnp_xyz=e["camera_xyz"]) for e in r["estimates"]]
    return img, np.array(r["k"]), ests


def fit_plane(rec, win, plane0):
    """Stand-in for the base marker on a recording: the plane on which every cube's resting silhouette
    matches best (tilt about two axes plus offset), starting from the PnP-derived plane."""
    from scipy.optimize import minimize

    n0, d0 = plane0
    u1 = np.cross(n0, [1.0, 0, 0]); u1 /= np.linalg.norm(u1)
    u2 = np.cross(n0, u1)
    samples = [load(rec, r) for r in win[:: max(1, len(win) // 25)]]
    saved = table_plane.MIN_IOU, table_plane.AREA_RATIO, table_plane.LIFTED_MM
    table_plane.MIN_IOU, table_plane.AREA_RATIO, table_plane.LIFTED_MM = 0.0, (0, 1e9), 1e9

    def plane_of(p):
        n = n0 + p[0] * u1 + p[1] * u2
        return n / np.linalg.norm(n), d0 + 100 * p[2]

    def cost(p):
        pl, ious = plane_of(p), []
        for img, k, ests in samples:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            for e in ests:
                fit = table_plane.fit_resting(e, hsv, k, None, pl)
                ious.append(fit.get("table_iou", 0.0) if fit else 0.0)
        return -np.mean(ious)

    res = minimize(cost, np.zeros(3), method="Nelder-Mead",
                   options={"initial_simplex": [[0, 0, 0], [0.08, 0, 0], [0, 0.08, 0], [0, 0, 0.2]], "maxiter": 120})
    table_plane.MIN_IOU, table_plane.AREA_RATIO, table_plane.LIFTED_MM = saved
    plane = plane_of(res.x)
    tilt = np.degrees(np.arccos(np.clip(plane[0] @ n0, -1, 1)))
    print(f"silhouette-fitted plane: mean IoU {-cost(np.zeros(3)):.3f} -> {-res.fun:.3f}, "
          f"normal moved {tilt:.1f} deg, offset {plane[1] - d0:+.1f} mm")
    return plane


def main(rec, t_lo, t_hi, plane_color, overlay=None):
    rows = [json.loads(line) for line in open(rec / "frames.jsonl", encoding="utf-8")]
    t0 = rows[0]["stamp"]
    win = [r for r in rows if t_lo <= r["stamp"] - t0 <= t_hi and r["estimates"]]
    poses = np.array([e["camera_pose"] for r in win for e in r["estimates"] if e["color"] == plane_color])
    c_ref = np.median(poses[:, :3, 3], 0)
    rot = poses[np.argmin(np.linalg.norm(poses[:, :3, 3] - c_ref, axis=1)), :3, :3]
    view = -c_ref / np.linalg.norm(c_ref)
    axis = rot[:, int(np.argmax(np.abs(rot.T @ view)))]
    n = axis if axis @ view > 0 else -axis
    plane = (n, float(n @ c_ref))
    if "--fit-plane" in sys.argv:
        plane = fit_plane(rec, win, plane)

    out, times, shown = {}, [], 0
    tiles = []
    for r in win:
        reduced = r["reduced"]
        img = cv2.imread(str(rec / r["file"]), cv2.IMREAD_REDUCED_COLOR_2 if reduced else cv2.IMREAD_COLOR)
        k = np.array(r["k"])
        s = 0.5 if reduced else 1.0
        ests = []
        for e in r["estimates"]:
            e = dict(e)
            e["box"] = [v * s for v in e["box"]]
            e["pnp_xyz"] = e["camera_xyz"]
            ests.append(e)
        t = time.perf_counter()
        table_plane.apply(ests, img, k, r["dist"], plane)
        times.append((time.perf_counter() - t) * 1000 / len(ests))
        for e in ests:
            o = out.setdefault(e["color"], {"pnp": [], "plane": [], "iou": [], "fit": 0, "n": 0})
            o["n"] += 1
            o["pnp"].append(e["pnp_xyz"])
            if e.get("table_fit") is True:
                o["fit"] += 1
                o["plane"].append(e["camera_xyz"])
                o["iou"].append(e["table_iou"])
        if overlay and shown < 6 and int(r["stamp"] * 2) % 13 == 0:
            vis = img.copy()
            for e in ests:
                if e.get("table_fit"):
                    hull = cv2.convexHull(np.float32(e["pixels"])).astype(np.int32)
                    cv2.polylines(vis, [hull], True, (255, 0, 255), 1, cv2.LINE_AA)
            xs = [e["box"][0] for e in ests]; ys = [e["box"][1] for e in ests]
            x0, y0 = int(max(0, min(xs) - 30)), int(max(0, min(ys) - 30))
            crop = vis[y0:y0 + 160, x0:x0 + 220]
            tiles.append(cv2.resize(crop, (440, 320), interpolation=cv2.INTER_NEAREST))
            shown += 1
    if overlay and tiles:
        cv2.imwrite(str(overlay), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - 2, 3)]))
    print(f"plane normal {np.round(n, 3)}; {np.mean(times):.2f} ms per cube (p95 {np.percentile(times, 95):.2f})")
    for color, o in out.items():
        print(f"{color}: plane fit used on {o['fit']}/{o['n']} frames, IoU median {np.median(o['iou']):.2f}")
        for name in ("pnp", "plane"):
            a = np.array(o[name])
            med = np.median(a, 0)
            p95 = np.percentile(np.linalg.norm(a - med, axis=1), 95)
            print(f"  {name:6s} std {np.round(a.std(0), 2)}  p95 {p95:6.2f} mm  median {np.round(med, 1)}")


if __name__ == "__main__":
    a = sys.argv
    main(Path(a[1]), float(a[2]), float(a[3]), a[4], Path(a[5]) if len(a) > 5 else None)
