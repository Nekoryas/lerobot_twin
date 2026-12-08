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

Camera and base both stand still while the station is used, so the pose is located once per camera connection
(see LOCK below) and held through any occlusion; several markers may be seen in turn rather than together.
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
# Locate once: the base is clamped before the camera is connected and the phone stands still on its mount, so every
# marker keeps its place in the picture for the whole connection. Each marker therefore gathers its own sightings
# (its four corner pixels) whenever it happens to be in view; the markers need not be seen together. Once each has
# MARKER_FRAMES agreeing sightings, the averaged corners of all of them are solved together and the pose is frozen:
# occlusion by the arm can no longer disturb it. A marker still unseen after LOCK_FALLBACK frames does not hold the
# lock back; it is folded in as soon as it has been seen enough.
# A camera that really moved shows up as RELOCK_FRAMES consecutive sightings RELOCK_PX away (in pixels, which is
# right however few markers are in view), which starts over. TWIN_MARKER_LOCK=0 restores per-frame tracking.
LOCK = os.environ.get("TWIN_MARKER_LOCK", "1") != "0"
MARKER_FRAMES = 10           # agreeing sightings of one marker before it counts
LOCK_FRAMES = MARKER_FRAMES  # frames to lock when every marker is in view
LOCK_FALLBACK = 45           # frames with some marker in view, after which the lock goes ahead without unseen ones
LOCK_INLIERS = 0.6           # share of a marker's recent sightings that must agree
MARKER_GATE_PX = 1.0         # floor of the agreement gate: mean corner distance from the marker's median corners
RELOCK_FRAMES = 8
RELOCK_PX = 8.0              # mean distance of the seen corners from where they belong, for a moved camera
FULL_SCAN_EVERY = 5          # frames between whole-frame searches while some configured marker is not in view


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


def _place(centre) -> str:
    """Where a marker sits on the SO-101 base, in words: the top cap or one of the wings (+Y is the arm's left)."""
    if centre[2] > 40.0:
        return "顶面"
    return "左翼" if centre[1] > 0 else "右翼"


class Locator:
    """Finds the marker in each frame and keeps a steadied ``camera_from_base``."""

    def __init__(self, params: dict):
        self.params = params
        self.pose: np.ndarray | None = None
        self._corners: np.ndarray | None = None  # last seen corners, full-resolution pixels: the next search window
        self._window: collections.deque = collections.deque(maxlen=SMOOTH_FRAMES)
        self.locked = False
        self._obs: dict[int, list[np.ndarray]] = {}  # per marker: its recent corner sightings (4 x 2 pixels)
        self._sightings = 0                        # frames with some marker in view since the last start
        self._away = 0                             # consecutive sightings off where the markers belong
        self._lock_ids: frozenset = frozenset()    # the markers the lock was solved from
        self.lock_error_px: float | None = None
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

    def reset(self) -> None:
        """Forget the lock and every sighting: a new camera connection means the phone was placed again."""
        self.locked, self.pose, self._corners = False, None, None
        self._obs, self._sightings, self._away = {}, 0, 0
        self._lock_ids, self.lock_error_px = frozenset(), None
        self._window.clear()
        self._seen_ids = set()

    def _agreeing(self, marker_id: int) -> tuple[int, np.ndarray | None]:
        """How many recent sightings of one marker agree, and their mean corners."""
        obs = self._obs.get(marker_id)
        if not obs:
            return 0, None
        quads = np.asarray(obs[-2 * MARKER_FRAMES:])
        median = np.median(quads, axis=0)
        spread = np.linalg.norm(quads - median, axis=2).mean(axis=1)
        gate = max(MARKER_GATE_PX, 2.5 * float(np.median(spread)))
        inliers = quads[spread <= gate]
        if len(inliers) < LOCK_INLIERS * len(quads):
            return 0, median
        return len(inliers), inliers.mean(axis=0)

    def _ready(self) -> dict[int, np.ndarray]:
        out = {}
        for marker_id in self._targets:
            count, quad = self._agreeing(marker_id)
            if count >= MARKER_FRAMES:
                out[marker_id] = quad
        return out

    def _solve(self, quads: dict[int, np.ndarray], k, dist) -> tuple[np.ndarray | None, float | None]:
        """camera_from_base from the corners of the given markers, and the mean reprojection error in pixels."""
        ids = sorted(quads)
        image_pts = np.vstack([quads[i] for i in ids])
        base_pts = np.vstack([self._targets[i][1] for i in ids])
        c_b = None
        try:
            if len(ids) == 1:                     # a single planar marker: IPPE in its own frame
                local, _, b_m = self._targets[ids[0]]
                ok, rvec, tvec = cv2.solvePnP(local, image_pts, k, dist, flags=cv2.SOLVEPNP_IPPE)
                if ok:
                    rvec, tvec = cv2.solvePnPRefineLM(local, image_pts, k, dist, rvec, tvec)
                    c_m = np.eye(4)
                    c_m[:3, :3], c_m[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
                    c_b = c_m @ np.linalg.inv(b_m)
            elif np.ptp(base_pts[:, 2]) < 0.5:       # several markers on one horizontal face: planar IPPE
                z0 = float(base_pts[0, 2])
                flat = base_pts - [0.0, 0.0, z0]
                ok, rvec, tvec = cv2.solvePnP(flat, image_pts, k, dist, flags=cv2.SOLVEPNP_IPPE)
                if ok:
                    rvec, tvec = cv2.solvePnPRefineLM(flat, image_pts, k, dist, rvec, tvec)
                    c_b = np.eye(4)
                    c_b[:3, :3] = cv2.Rodrigues(rvec)[0]
                    c_b[:3, 3] = tvec.ravel() - c_b[:3, :3] @ [0.0, 0.0, z0]
            else:                                 # markers at several heights: every corner in one 3-D solve
                ok, rvec, tvec = cv2.solvePnP(base_pts, image_pts, k, dist, flags=cv2.SOLVEPNP_SQPNP)
                if ok:
                    rvec, tvec = cv2.solvePnPRefineLM(base_pts, image_pts, k, dist, rvec, tvec)
                    c_b = np.eye(4)
                    c_b[:3, :3], c_b[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        except cv2.error:
            c_b = None
        if c_b is None:
            return None, None
        return c_b, self._reprojection(c_b, ids, image_pts, k, dist)

    def _reprojection(self, c_b, ids, image_pts, k, dist) -> float:
        base_pts = np.vstack([self._targets[i][1] for i in ids])
        cam = base_pts @ c_b[:3, :3].T + c_b[:3, 3]
        projected, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), k, dist)
        return float(np.linalg.norm(projected.reshape(-1, 2) - image_pts, axis=1).mean())

    def _gather(self, corners: dict[int, np.ndarray], k, dist) -> None:
        """Locate-once mode, one frame with markers in view: keep their corners, lock, or notice a moved camera."""
        ids = sorted(corners)
        image_pts = np.vstack([corners[i] for i in ids])
        if self.locked:                          # where the locked pose puts the corners seen now
            off = self._reprojection(self.pose, ids, image_pts, k, dist)
        else:                                    # how far they lie from the same markers' gathered corners
            gaps = [float(np.linalg.norm(corners[i] - np.median(self._obs[i][-2 * MARKER_FRAMES:], axis=0),
                                         axis=1).mean()) for i in ids if len(self._obs.get(i, ())) >= 3]
            off = max(gaps) if gaps else 0.0
        if off > RELOCK_PX:
            self._away += 1
            if self._away < RELOCK_FRAMES:
                return                           # one odd frame (a hand at a corner): not kept
            self.reset()                         # the camera was moved: start over from here
        self._away = 0
        for i in ids:
            self._obs.setdefault(i, []).append(corners[i])
            del self._obs[i][:-2 * MARKER_FRAMES]
        self._sightings += 1
        ready = self._ready()
        if self.locked:
            if set(ready) > self._lock_ids:      # a marker unseen at lock time has now been seen enough
                self._lock(ready, k, dist)
            return
        if ready and (len(ready) == len(self._targets) or self._sightings >= LOCK_FALLBACK):
            self._lock(ready, k, dist)
            return
        provisional = {i: np.median(q[-2 * MARKER_FRAMES:], axis=0) for i, q in self._obs.items() if len(q) >= 3}
        pose, _ = self._solve(provisional or corners, k, dist)
        if pose is not None:
            self.pose = pose                     # a provisional pose while the lock is being gathered

    def _lock(self, ready: dict[int, np.ndarray], k, dist) -> None:
        pose, error = self._solve(ready, k, dist)
        if pose is not None:
            self.pose, self.locked, self._lock_ids, self.lock_error_px = pose, True, frozenset(ready), error

    def progress(self) -> list[dict]:
        """Per configured marker: agreeing sightings so far, whether it is ready, and where it sits on the base."""
        out = []
        for marker_id, (_, base_pts, _) in sorted(self._targets.items()):
            count, _ = self._agreeing(marker_id)
            out.append(dict(id=marker_id, frames=min(count, MARKER_FRAMES), ready=count >= MARKER_FRAMES,
                            seen=bool(self._obs.get(marker_id)), used=marker_id in self._lock_ids,
                            place=_place(base_pts.mean(axis=0))))
        return out

    def hint(self) -> str | None:
        """What to do so that the missing markers get seen (they are hidden by the arm, not absent)."""
        if len(self._targets) < 2 or (self.locked and len(self._lock_ids) == len(self._targets)):
            return None
        missing = [m for m in self.progress() if not m["seen"]]   # those being gathered only need a moment
        if not missing:
            return None
        places = {m["place"] for m in missing}
        if places == {"左翼"}:
            how = "把机械臂往右翼那边摆，让左翼的码露出来"
        elif places == {"右翼"}:
            how = "把机械臂往左翼那边摆，让右翼的码露出来"
        elif places == {"顶面"}:
            how = "把机械臂抬高或转向一侧，让顶面的码露出来"
        else:
            how = "把机械臂左右摆一摆，让这些码轮流露出来"
        names = "、".join(f"ID {m['id']}（{m['place']}）" for m in missing)
        return f"{'已锁定，还可补上' if self.locked else '还差'} {names}：{how}"

    def locate(self, image: np.ndarray, k: np.ndarray, dist) -> dict:
        """Locate the base in a full-resolution frame given the matching intrinsics."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners = self._search(gray)
        held = not corners
        error_px = None
        if not held:
            c_b, error_px = self._solve(corners, k, dist)
            held = c_b is None
            if c_b is not None:
                if LOCK:
                    self._gather(corners, k, dist)
                else:
                    self._offer(c_b)
        first = None if held else corners[sorted(corners)[0]]
        result = dict(seen=not held, held=held and self.pose is not None, corners=None if held else first.tolist(),
                      all_corners=None if held else [corners[i].tolist() for i in sorted(corners)],
                      seen_ids=[] if held else sorted(corners),
                      error_px=None if held or error_px is None else round(error_px, 2),
                      camera_from_base=None if self.pose is None else self.pose.tolist(),
                      locked=self.locked, lock_progress=None if not LOCK or self.locked else self._progress_share(),
                      lock_error_px=None if self.lock_error_px is None else round(self.lock_error_px, 2),
                      markers=self.progress() if LOCK else None, hint=self.hint() if LOCK else None)
        return result

    def _progress_share(self) -> float:
        """Towards the lock, 0..1: the markers' agreeing sightings, or the wait before going ahead without some."""
        counts = [min(self._agreeing(i)[0], MARKER_FRAMES) / MARKER_FRAMES for i in self._targets]
        share = sum(counts) / len(counts)
        if any(c >= 1 for c in counts):
            share = max(share, min(1.0, self._sightings / LOCK_FALLBACK))
        return min(share, 0.99)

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
