"""Measure where the small base markers were actually stuck, from live frames of the running workcell.

One marker is the anchor (its pose on the base is given). Every other marker lies flat on a known face of the
base, so only its x, y and heading on that face are unknown. Over all captured frames the solver adjusts those,
together with one camera pose per frame, until every detected corner reprojects onto its pixel. Moving the
phone between a few viewpoints during the capture makes the result much firmer; a fixed phone works too.

    python calibrate_base_markers.py --anchor 1 -7.9 0 70.5 1.0 --frames 60 --apply

writes base-markers-calibrated.json and, with --apply, sends it to the workcell.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from twin_depot.base_marker import base_from_marker, validate  # noqa: E402
from twin_depot.cube_pose import camera_matrix  # noqa: E402


def call(path, body=None):
    port, token = json.loads((ROOT / "data/vision/active-workcell.json").read_text())
    data = None if body is None else json.dumps(body).encode()
    req = Request(f"http://127.0.0.1:{port}{path}", data=data,
                  headers={"X-Pair": token, "Content-Type": "application/json"})
    with urlopen(req, timeout=5) as r:
        return json.load(r)


def capture(n, timeout):
    frames, last, end = [], None, time.monotonic() + timeout
    while len(frames) < n and time.monotonic() < end:
        s = call("/state")
        m = s.get("base_marker") or {}
        if s.get("seq") != last and m.get("seen") and m.get("all_corners"):
            last = s.get("seq")
            frames.append({i: np.array(c) for i, c in zip(m["seen_ids"], m["all_corners"])})
            print(f"\r  frame {len(frames)}/{n}: markers {m['seen_ids']}   ", end="", flush=True)
        time.sleep(0.05)
    print()
    return frames


def local_corners(side):
    h = side / 2
    return np.float64([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]])


def marker_pose(x, y, z, heading):
    return base_from_marker({"center_mm": [x, y, z], "heading_deg": heading})


def solve(frames, markers, anchor_id, k, dist):
    free = [m for m in markers if m["id"] != anchor_id]
    by_id = {m["id"]: m for m in markers}
    corners = {m["id"]: local_corners(m["side_mm"]) for m in markers}

    def base_points(params):
        pts = {anchor_id: None}
        for j, m in enumerate(free):
            x, y, yaw = params[3 * j: 3 * j + 3]
            t = marker_pose(x, y, m["center_mm"][2], yaw)
            pts[m["id"]] = corners[m["id"]] @ t[:3, :3].T + t[:3, 3]
        a = by_id[anchor_id]
        t = marker_pose(*a["center_mm"], a["heading_deg"])
        pts[anchor_id] = corners[anchor_id] @ t[:3, :3].T + t[:3, 3]
        return pts

    x0 = np.concatenate([[m["center_mm"][0], m["center_mm"][1], m["heading_deg"]] for m in free])
    cams = []
    pts0 = base_points(x0)
    for f in frames:                                   # initial camera pose per frame from what it sees
        ids = sorted(f)
        obj = np.vstack([pts0[i] for i in ids]); img = np.vstack([f[i] for i in ids])
        ok, r, t = cv2.solvePnP(obj, img, k, dist, flags=cv2.SOLVEPNP_SQPNP)
        cams.append(np.r_[r.ravel(), t.ravel()])
    n_free = len(x0)

    def residuals(p):
        pts = base_points(p[:n_free])
        out = []
        for f, cam in zip(frames, p[n_free:].reshape(-1, 6)):
            for i, img in f.items():
                proj = cv2.projectPoints(pts[i], cam[:3], cam[3:], k, dist)[0].reshape(-1, 2)
                out.append((proj - img).ravel())
        return np.concatenate(out)

    res = least_squares(residuals, np.r_[x0, np.concatenate(cams)], loss="huber", f_scale=1.0)
    r = res.fun.reshape(-1, 2)
    jac = res.jac
    try:  # rough 1-sigma of the marker parameters from the Gauss-Newton normal matrix
        cov = np.linalg.pinv(jac.T @ jac) * np.mean(res.fun ** 2)
        sigma = np.sqrt(np.clip(np.diag(cov)[:n_free], 0, None))
    except np.linalg.LinAlgError:
        sigma = np.full(n_free, np.nan)
    out = []
    for j, m in enumerate(free):
        x, y, yaw = res.x[3 * j: 3 * j + 3]
        out.append({**m, "center_mm": [round(x, 1), round(y, 1), m["center_mm"][2]], "heading_deg": round(yaw, 2),
                    "_sigma": [round(v, 2) for v in sigma[3 * j: 3 * j + 3]]})
    return out, float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=Path, default=ROOT / "base-markers-so101.json")
    ap.add_argument("--anchor", nargs=5, metavar=("ID", "X", "Y", "Z", "HEADING"), required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    params = validate(json.loads(a.set.read_text(encoding="utf-8")))
    anchor_id = int(a.anchor[0])
    markers = [dict(m) for m in params["markers"]]
    for m in markers:
        if m["id"] == anchor_id:
            m["center_mm"] = [float(v) for v in a.anchor[1:4]]
            m["heading_deg"] = float(a.anchor[4])
    cfg = json.loads((ROOT / "data/vision/workcell.json").read_text(encoding="utf-8"))
    intr = cfg["intrinsics"]
    w, h = intr["image_size"]
    k, dist = camera_matrix((h, w), intr)
    if (call("/state").get("frame_mode")) != "base":
        call("/frame-mode", {"mode": "base", "pipeline": "fast"})
    print(f"capturing {a.frames} frames (move the phone slowly between a few viewpoints if you can) ...")
    frames = capture(a.frames, a.timeout)
    seen = sorted({i for f in frames for i in f})
    print("markers seen:", {i: sum(i in f for f in frames) for i in seen}, "frames")
    frames = [f for f in frames if anchor_id in f and len(f) >= 2]
    missing = [m["id"] for m in markers if m["id"] not in seen]
    if len(frames) < 5 or missing:
        print(f"not enough: {len(frames)} frames with the anchor and another marker; never seen: {missing}")
        return 1
    solved, rms = solve(frames, [m for m in markers if m["id"] in seen], anchor_id, k, dist)
    print(f"reprojection RMS {rms:.2f} px over {len(frames)} frames")
    final = [m for m in markers if m["id"] == anchor_id] + [{k_: v for k_, v in m.items() if not k_.startswith("_")}
                                                           for m in solved]
    for m in solved:
        print(f"  ID {m['id']}: centre {m['center_mm']}, heading {m['heading_deg']} deg   (1-sigma x/y/heading {m['_sigma']})")
    out = {"dictionary": params["dictionary"], "markers": sorted(final, key=lambda m: m["id"])}
    (ROOT / "base-markers-calibrated.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written base-markers-calibrated.json")
    if a.apply:
        print("applied:", call("/base-marker", out)["ok"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
