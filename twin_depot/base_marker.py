"""Locate the robot base from one ArUco marker fixed to it, with the calibrated camera.

The marker lies flat, printed face up, rigidly attached to the robot base. The operator describes it once in the
robot base frame (the MuJoCo world frame of ``so101_new_calib.xml``: origin on the underside of the base plate,
+X the way the arm faces, +Y to its left, +Z up, millimetres): the centre of the marker and where its printed top
points. The marker frame is OpenCV's: origin at the centre, +X along the printed top edge from left to right,
+Y down the printed left edge, +Z through the back of the sheet.

Transforms are rigid 4x4 matrices in millimetres, named ``<to>_from_<from>``::

    camera_from_marker   solved from the four corners with the intrinsics (OpenCV camera: X right, Y down, Z forward)
    base_from_marker     built from the four numbers
    camera_from_base     = camera_from_marker @ inv(base_from_marker): what the 3-D scene and the cube poses need

Camera and base both stand still while the station is used, so the solved pose is averaged over the last frames
and the last estimate is held through short occlusions.
"""

from __future__ import annotations

import collections
import io
import math
import os

import cv2
import numpy as np

DICTIONARIES = {"4X4_50": "DICT_4X4_50", "5X5_50": "DICT_5X5_50", "6X6_250": "DICT_6X6_250",
                "36h11": "DICT_APRILTAG_36h11"}
DEFAULTS = {"dictionary": "5X5_50", "id": 0, "side_mm": 50.0, "center_mm": [-80.0, 0.0, 0.0], "heading_deg": 0.0}
# Footprint of the SO-101 base plate in the base frame, from the official model. It is drawn over the camera image
# so that the entered numbers can be checked against the real arm.
BASE_PLATE_MM = np.float32([[-22.4, -55.5, 0.0], [64.6, -55.5, 0.0], [64.6, 55.5, 0.0], [-22.4, 55.5, 0.0]])
AXIS_MM = 80.0
SMOOTH_FRAMES = 15
MOVED_MM, MOVED_DEG = 40.0, 15.0
# Locate once: with the phone on a stand the base never moves in the picture, so after LOCK_FRAMES agreeing
# sightings the pose is frozen and occlusions can no longer disturb it. A camera that really moved shows up as
# RELOCK_FRAMES consecutive sightings away from the frozen pose (RELOCK_MM / RELOCK_DEG), which starts over.
# TWIN_MARKER_LOCK=0 restores the continuous, smoothed tracking (a hand-held phone).
LOCK = os.environ.get("TWIN_MARKER_LOCK", "1") != "0"
LOCK_FRAMES = 30
LOCK_SPREAD_MM, LOCK_SPREAD_DEG = 4.0, 1.0   # floors: the inlier gate widens with the measured per-frame noise
LOCK_INLIERS = 0.6                           # share of the window that must agree
LOCK_MAX_ERROR_PX = 1.5
RELOCK_FRAMES, RELOCK_MM, RELOCK_DEG = 8, 8.0, 2.0
FULL_SCAN_EVERY = 5  # frames between whole-frame searches while some configured marker is not in view
RELOCK_PX = 8.0   # mean distance of the seen corners from where the locked pose puts them, for a moved camera


def dictionary(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARIES[name]))


def _number(value, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}需要是数字")
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{label}应在 {low:g}–{high:g} 之间")
    return number


def validate(raw) -> dict:
    """Check the operator's marker description; returns it normalised or raises ValueError with a readable message."""
    if not isinstance(raw, dict):
        raise ValueError("底座码参数需要是 JSON 对象")
    name = raw.get("dictionary", DEFAULTS["dictionary"])
    if name not in DICTIONARIES:
        raise ValueError("请选择 4X4_50、5X5_50、6X6_250 或 36h11 字典")
    marker_id = raw.get("id", DEFAULTS["id"])
    if isinstance(marker_id, bool) or not isinstance(marker_id, int) or not 0 <= marker_id < len(dictionary(name).bytesList):
        raise ValueError(f"这个字典里的码 ID 应是 0–{len(dictionary(name).bytesList) - 1} 的整数")
    side = _number(raw.get("side_mm", DEFAULTS["side_mm"]), "码的边长（mm）", 15, 300)
    center = raw.get("center_mm", DEFAULTS["center_mm"])
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        raise ValueError("码中心需要三个坐标分量（X、Y、Z），单位 mm")
    center = [_number(value, label, -3000, 3000)
              for value, label in zip(center, ("码中心 X", "码中心 Y", "码中心 Z"), strict=True)]
    heading = _number(raw.get("heading_deg", DEFAULTS["heading_deg"]), "码的朝向（°）", -360, 360)
    out = {"dictionary": name, "id": marker_id, "side_mm": side, "center_mm": center, "heading_deg": heading}
    if raw.get("markers"):
        # Several markers fixed on the base, solved together: their spread, not their size, sets the accuracy.
        if not isinstance(raw["markers"], list) or len(raw["markers"]) > 12:
            raise ValueError("markers 需要是最多 12 个码的列表")
        markers = [validate({**{k: v for k, v in item.items() if k != "markers"}, "dictionary": name})
                   for item in raw["markers"] if isinstance(item, dict)]
        if len({m["id"] for m in markers}) != len(markers) or len(markers) != len(raw["markers"]):
            raise ValueError("每个码需要一个不同的 ID")
        out = {**{k: markers[0][k] for k in ("id", "side_mm", "center_mm", "heading_deg")}, "dictionary": name,
               "markers": [{k: m[k] for k in ("id", "side_mm", "center_mm", "heading_deg")} for m in markers]}
    return out


def marker_list(params: dict) -> list[dict]:
    """The markers a description stands for: its ``markers`` list, or the single marker it describes."""
    return params.get("markers") or [{k: params[k] for k in ("id", "side_mm", "center_mm", "heading_deg")}]


def base_from_marker(params: dict) -> np.ndarray:
    """Marker frame -> robot base frame, in OpenCV's marker convention: the origin at the centre of the marker,
    +X along its printed top edge from left to right, +Y down its printed left edge, and +Z through the back of
    the sheet (away from a camera that reads it). A marker lying face up therefore has its +Z pointing down, and
    ``heading_deg`` is where its printed top points, counter-clockwise from the base +X."""
    theta = math.radians(params["heading_deg"] - 90.0)
    turn = [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]]
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(turn) @ np.diag([1.0, -1.0, -1.0])
    transform[:3, 3] = params["center_mm"]
    return transform


def _angle(rotation: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0))))


def _orthonormal(rotation: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rotation)
    return u @ vt


class Locator:
    """Finds the marker in each frame and keeps a steadied ``camera_from_base``."""

    def __init__(self, params: dict):
        self.params = params
        self.pose: np.ndarray | None = None
        self._corners: np.ndarray | None = None  # last seen corners, full-resolution pixels: the next search window
        self._window: collections.deque = collections.deque(maxlen=SMOOTH_FRAMES)
        self.locked = False
        self._samples: list[np.ndarray] = []      # sightings collected towards the lock
        self._away = 0                             # consecutive sightings away from the locked pose
        self._agree = 0                            # sightings that agree, towards the lock
        self._sample_ids: frozenset = frozenset()  # the marker set the gathered sightings were made of
        self._lock_ids: frozenset = frozenset()    # ... and the set the lock was made of
        self._stale = 0                            # sightings skipped for showing fewer markers
        self._noise_mm, self._noise_deg = 0.0, 0.0  # per-sighting scatter measured when it locked
        # Per marker id: its corners in its own frame (OpenCV order: top-left, top-right, bottom-right,
        # bottom-left), the same corners in the base frame, and base_from_marker.
        self._seen_ids: set[int] = set()
        self._frame_no = 0
        self._targets = {}
        for item in marker_list(params):
            half = item["side_mm"] / 2
            local = np.float64([[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]])
            b_m = base_from_marker(item)
            self._targets[int(item["id"])] = (local, local @ b_m[:3, :3].T + b_m[:3, 3], b_m)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.cornerRefinementWinSize = 5
        self._detector = cv2.aruco.ArucoDetector(dictionary(params["dictionary"]), parameters)

    def _pick(self, gray: np.ndarray, offset: tuple[int, int]) -> dict[int, np.ndarray]:
        corners, ids, _ = self._detector.detectMarkers(gray)
        found: dict[int, np.ndarray] = {}
        if ids is not None:
            for points, marker_id in zip(corners, ids.ravel(), strict=True):
                if int(marker_id) in self._targets:
                    quad = points.reshape(4, 2).astype(np.float64) + np.float64(offset)
                    best = found.get(int(marker_id))
                    if best is None or cv2.contourArea(quad.astype(np.float32)) > cv2.contourArea(best.astype(np.float32)):
                        found[int(marker_id)] = quad
        return found

    def _search(self, gray: np.ndarray) -> dict[int, np.ndarray]:
        found: dict[int, np.ndarray] = {}
        if self._corners is not None:
            # The base and the camera stand still: look around the last corners first, which is far cheaper than
            # scanning the whole frame, and fall back to the full frame when fewer markers turn up there.
            x, y, width, height = cv2.boundingRect(self._corners.astype(np.float32))
            margin = max(24, round(0.6 * max(width, height)))
            rows, columns = gray.shape[:2]
            x0, y0, x1, y1 = max(0, x - margin), max(0, y - margin), min(columns, x + width + margin), min(rows, y + height + margin)
            if x1 > x0 and y1 > y0:
                found = self._pick(gray[y0:y1, x0:x1], (x0, y0))
        # Scan the whole frame when the window lost a marker it had, and every few frames while any configured
        # marker is missing (one hidden by the arm earlier may be back somewhere outside the window).
        self._frame_no += 1
        if (len(found) < max(1, len(self._seen_ids))
                or (len(found) < len(self._targets) and self._frame_no % FULL_SCAN_EVERY == 0)):
            whole = self._pick(gray, (0, 0))
            if len(whole) > len(found):
                found = whole
        if found:
            self._seen_ids = set(found)
            self._corners = np.vstack(list(found.values()))
        else:
            self._corners = None
        return found

    def _offer(self, transform: np.ndarray) -> None:
        if self.pose is not None and len(self._window) >= 3:
            change = np.linalg.inv(self.pose) @ transform
            if np.linalg.norm(change[:3, 3]) > MOVED_MM or _angle(change[:3, :3]) > MOVED_DEG:
                self._window.clear()  # the camera or the base was moved: do not average two different poses
        self._window.append(transform)
        self.pose = np.eye(4)
        self.pose[:3, :3] = _orthonormal(np.mean([t[:3, :3] for t in self._window], axis=0))
        self.pose[:3, 3] = np.mean([t[:3, 3] for t in self._window], axis=0)

    def _offer_locked(self, transform: np.ndarray, error_px: float, ids=frozenset(), drift_px=None) -> None:
        """Locate-once mode: gather sightings, freeze the robust mean of those that agree, and only start over when
        the camera has evidently moved. The agreement gate adapts to the detection noise (a small or oblique
        marker scatters by a centimetre from frame to frame; thirty averaged sightings still pin it to ~2 mm).

        With several markers only sightings of the fullest set build the lock: a frame where the arm hides some
        of them gives a much rougher pose (one small marker alone is off by centimetres). Once locked, a moved
        camera is judged in pixels (``drift_px``: how far the corners in view lie from where the locked pose
        projects them), which holds however few markers are in view."""
        ids = frozenset(ids)
        if self.locked:
            if drift_px is not None:
                moved = drift_px > RELOCK_PX
            else:
                change = np.linalg.inv(self.pose) @ transform
                moved = (np.linalg.norm(change[:3, 3]) > max(RELOCK_MM, 3 * self._noise_mm)
                         or _angle(change[:3, :3]) > max(RELOCK_DEG, 3 * self._noise_deg))
            self._away = self._away + 1 if moved else 0
            if self._away >= RELOCK_FRAMES:      # a real move, not one odd frame: locate again from here
                self.locked, self._samples, self._away = False, [], 0
                self._sample_ids, self._lock_ids = frozenset(), frozenset()
            else:
                return
        if error_px > LOCK_MAX_ERROR_PX:
            return
        if ids != self._sample_ids:
            fuller = len(ids) > len(self._sample_ids) or ids > self._sample_ids
            self._stale += 1
            if not (fuller or not self._samples or self._stale > 4 * LOCK_FRAMES):
                return                           # fewer markers than the sightings gathered so far: skip it
            self._samples, self._sample_ids, self._agree = [], ids, 0
        self._stale = 0
        self._samples.append(transform)
        if self.pose is None or len(self._samples) < 3:
            self.pose = transform.copy()         # a provisional pose while the lock is being gathered
        samples = self._samples[-2 * LOCK_FRAMES:]
        centre = np.median([t[:3, 3] for t in samples], axis=0)
        reference = samples[int(np.argmin([np.linalg.norm(t[:3, 3] - centre) for t in samples]))]
        dist_mm = np.array([np.linalg.norm(t[:3, 3] - centre) for t in samples])
        dist_deg = np.array([_angle(reference[:3, :3].T @ t[:3, :3]) for t in samples])
        gate_mm = max(LOCK_SPREAD_MM, 2.5 * float(np.median(dist_mm)))
        gate_deg = max(LOCK_SPREAD_DEG, 2.5 * float(np.median(dist_deg)))
        agree = [t for t, a, b in zip(samples, dist_mm, dist_deg) if a <= gate_mm and b <= gate_deg] or [reference]
        pose = np.eye(4)
        pose[:3, :3] = _orthonormal(np.mean([t[:3, :3] for t in agree], axis=0))
        pose[:3, 3] = np.mean([t[:3, 3] for t in agree], axis=0)
        self.pose = pose
        self._agree = len(agree)
        if len(agree) >= LOCK_FRAMES and len(agree) >= LOCK_INLIERS * len(samples):
            self.locked, self._samples, self._lock_ids = True, [], self._sample_ids
            self._noise_mm, self._noise_deg = gate_mm / 2.5, gate_deg / 2.5
        elif len(self._samples) > 4 * LOCK_FRAMES:  # never settles (camera moving): keep the latest only
            self._samples = self._samples[-LOCK_FRAMES:]

    def locate(self, image: np.ndarray, k: np.ndarray, dist) -> dict:
        """Locate the base in a full-resolution frame given the matching intrinsics."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners = self._search(gray)
        held = not corners
        error_px = None
        if not held:
            ids = sorted(corners)
            image_pts = np.vstack([corners[i] for i in ids])
            base_pts = np.vstack([self._targets[i][1] for i in ids])
            try:
                if len(ids) == 1:                 # a single planar marker: IPPE in its own frame
                    local, _, b_m = self._targets[ids[0]]
                    ok, rvec, tvec = cv2.solvePnP(local, image_pts, k, dist, flags=cv2.SOLVEPNP_IPPE)
                    if ok:
                        rvec, tvec = cv2.solvePnPRefineLM(local, image_pts, k, dist, rvec, tvec)
                        c_m = np.eye(4)
                        c_m[:3, :3], c_m[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
                        c_b = c_m @ np.linalg.inv(b_m)
                elif np.ptp(base_pts[:, 2]) < 0.5:   # several markers on one horizontal face: planar IPPE
                    z0 = float(base_pts[0, 2])
                    flat = base_pts - [0.0, 0.0, z0]
                    ok, rvec, tvec = cv2.solvePnP(flat, image_pts, k, dist, flags=cv2.SOLVEPNP_IPPE)
                    if ok:
                        rvec, tvec = cv2.solvePnPRefineLM(flat, image_pts, k, dist, rvec, tvec)
                        c_b = np.eye(4)
                        c_b[:3, :3] = cv2.Rodrigues(rvec)[0]
                        c_b[:3, 3] = tvec.ravel() - c_b[:3, :3] @ [0.0, 0.0, z0]
                else:                             # markers at several heights: every corner in one 3-D solve
                    ok, rvec, tvec = cv2.solvePnP(base_pts, image_pts, k, dist, flags=cv2.SOLVEPNP_SQPNP)
                    if ok:
                        rvec, tvec = cv2.solvePnPRefineLM(base_pts, image_pts, k, dist, rvec, tvec)
                        c_b = np.eye(4)
                        c_b[:3, :3], c_b[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            except cv2.error:
                ok = False
            held = not ok
            if ok:
                cam = base_pts @ c_b[:3, :3].T + c_b[:3, 3]
                projected, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), k, dist)
                error_px = float(np.linalg.norm(projected.reshape(-1, 2) - image_pts, axis=1).mean())
                if LOCK:
                    drift = None
                    if self.locked:                # where the locked pose puts the corners seen now
                        locked_cam = base_pts @ self.pose[:3, :3].T + self.pose[:3, 3]
                        expected, _ = cv2.projectPoints(locked_cam, np.zeros(3), np.zeros(3), k, dist)
                        drift = float(np.linalg.norm(expected.reshape(-1, 2) - image_pts, axis=1).mean())
                    self._offer_locked(c_b, error_px, ids, drift)
                else:
                    self._offer(c_b)
        first = None if held else corners[sorted(corners)[0]]
        result = dict(seen=not held, held=held and self.pose is not None, corners=None if held else first.tolist(),
                      all_corners=None if held else [corners[i].tolist() for i in sorted(corners)],
                      seen_ids=[] if held else sorted(corners),
                      error_px=None if held or error_px is None else round(error_px, 2),
                      camera_from_base=None if self.pose is None else self.pose.tolist(),
                      locked=self.locked, lock_progress=None if not LOCK or self.locked
                      else min(LOCK_FRAMES, self._agree) / LOCK_FRAMES)
        return result

    def project(self, points, k: np.ndarray, dist, scale: float = 1.0) -> np.ndarray:
        """Base-frame points (N x 3, mm) -> pixels of a preview that may be scaled down from the calibrated size."""
        pose = self.pose if self.pose is not None else np.eye(4)
        camera = np.asarray(points, np.float64).reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
        pixels, _ = cv2.projectPoints(camera.reshape(1, -1, 3), np.zeros(3), np.zeros(3), k, dist)
        return pixels.reshape(-1, 2) * scale


def draw(image: np.ndarray, result: dict, locator: Locator, k: np.ndarray, dist, scale: float = 1.0) -> None:
    """Outline the marker, and draw the robot base frame and plate where the current estimate puts them."""
    for quad in result.get("all_corners") or ([result["corners"]] if result.get("corners") else []):
        corners = np.int32(np.rint(np.asarray(quad) * scale))
        color = (60, 200, 255) if result["seen"] else (150, 150, 150)
        cv2.polylines(image, [corners], True, color, 2, cv2.LINE_AA)
        cv2.circle(image, tuple(corners[0]), 4, color, -1, cv2.LINE_AA)  # the printed top-left corner
    if result.get("camera_from_base") is None:
        return
    origin = np.zeros(3)
    for axis, color in enumerate(((70, 70, 245), (90, 200, 90), (250, 170, 60))):  # BGR: +X red, +Y green, +Z blue
        ends = np.rint(locator.project(np.vstack((origin, np.eye(3)[axis] * AXIS_MM)), k, dist, scale)).astype(int)
        cv2.line(image, tuple(ends[0]), tuple(ends[1]), color, 2, cv2.LINE_AA)
    plate = np.rint(locator.project(BASE_PLATE_MM, k, dist, scale)).astype(np.int32)
    cv2.polylines(image, [plate], True, (245, 245, 245), 1, cv2.LINE_AA)


def marker_bitmap(params: dict, cell_px: int = 40) -> bytes:
    """The marker as a crisp black-and-white PNG for showing on a screen: exactly ``cell_px`` pixels per module
    and a white margin one module wide, so that the picture is a valid marker on its own.

    A screen has no known physical size, and the page that shows it (``base_marker_screen.html``) adds a much
    wider white margin that a picture viewer cannot crop away.
    """
    stamp = dictionary(params["dictionary"])
    # The dictionary's own size counts the data modules; the drawn marker adds a one-module black border.
    modules = stamp.markerSize + 2
    marker = cv2.aruco.generateImageMarker(stamp, params["id"], modules * cell_px)
    sheet = np.full(((modules + 2) * cell_px, (modules + 2) * cell_px), 255, np.uint8)
    sheet[cell_px:-cell_px, cell_px:-cell_px] = marker
    ok, png = cv2.imencode(".png", sheet)
    if not ok or not np.isin(sheet, (0, 255)).all():
        raise RuntimeError("could not draw the marker")
    return png.tobytes()


def marker_png(params: dict, dpi: int = 300) -> bytes:
    """A print-ready PNG: the marker at its true size at the given DPI, a white quiet zone and a caption."""
    from PIL import Image, ImageDraw, ImageFont

    side = max(64, round(params["side_mm"] / 25.4 * dpi))
    margin, caption = round(side * 0.3), round(side * 0.26)
    marker = cv2.aruco.generateImageMarker(dictionary(params["dictionary"]), params["id"], side)
    sheet = Image.new("RGB", (side + 2 * margin, side + 2 * margin + caption), "white")
    sheet.paste(Image.fromarray(marker).convert("RGB"), (margin, margin))
    draw = ImageDraw.Draw(sheet)
    text = f"ArUco {params['dictionary']}  ID {params['id']}  {params['side_mm']:g} mm   (top edge up)"
    size = max(12, round(caption * 0.5))
    font = ImageFont.load_default(size=size)
    while size > 10 and draw.textlength(text, font=font) > side:  # keep the caption within the marker's width
        size -= 2
        font = ImageFont.load_default(size=size)
    draw.text((margin, side + margin + round(caption * 0.35)), text, fill="black", font=font)
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG", dpi=(dpi, dpi))
    return buffer.getvalue()
