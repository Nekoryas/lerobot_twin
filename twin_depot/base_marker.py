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
    return {"dictionary": name, "id": marker_id, "side_mm": side, "center_mm": center, "heading_deg": heading}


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
        self._marker_from_base = np.linalg.inv(base_from_marker(params))
        half = params["side_mm"] / 2
        # Marker frame corners in the order OpenCV reports them: top-left, top-right, bottom-right, bottom-left.
        self._object = np.float32([[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]])
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.cornerRefinementWinSize = 5
        self._detector = cv2.aruco.ArucoDetector(dictionary(params["dictionary"]), parameters)

    def _pick(self, gray: np.ndarray, offset: tuple[int, int]) -> np.ndarray | None:
        corners, ids, _ = self._detector.detectMarkers(gray)
        best = None
        if ids is not None:
            for points, marker_id in zip(corners, ids.ravel(), strict=True):
                if int(marker_id) == self.params["id"]:
                    found = points.reshape(4, 2).astype(np.float64) + np.float64(offset)
                    if best is None or cv2.contourArea(found) > cv2.contourArea(best):
                        best = found
        return best

    def _search(self, gray: np.ndarray) -> np.ndarray | None:
        found = None
        if self._corners is not None:
            # The base and the camera stand still: look around the last corners first, which is far cheaper than
            # scanning the whole frame, and fall back to the full frame when it is not there.
            x, y, width, height = cv2.boundingRect(self._corners.astype(np.float32))
            margin = max(24, round(0.6 * max(width, height)))
            rows, columns = gray.shape[:2]
            x0, y0, x1, y1 = max(0, x - margin), max(0, y - margin), min(columns, x + width + margin), min(rows, y + height + margin)
            if x1 > x0 and y1 > y0:
                found = self._pick(gray[y0:y1, x0:x1], (x0, y0))
        if found is None:
            found = self._pick(gray, (0, 0))
        self._corners = found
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

    def locate(self, image: np.ndarray, k: np.ndarray, dist) -> dict:
        """Locate the base in a full-resolution frame given the matching intrinsics."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners = self._search(gray)
        held = corners is None
        if not held:
            try:
                ok, rvec, tvec = cv2.solvePnP(self._object, corners, k, dist, flags=cv2.SOLVEPNP_IPPE)
                if ok:
                    rvec, tvec = cv2.solvePnPRefineLM(self._object, corners, k, dist, rvec, tvec)
            except cv2.error:
                ok = False
            held = not ok
            if ok:
                transform = np.eye(4)
                transform[:3, :3], transform[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
                projected, _ = cv2.projectPoints(self._object, rvec, tvec, k, dist)
                self._offer(transform @ self._marker_from_base)
        result = dict(seen=not held, held=held and self.pose is not None, corners=None if held else corners.tolist(),
                      error_px=None if held else round(float(np.linalg.norm(projected.reshape(4, 2) - corners, axis=1).mean()), 2),
                      camera_from_base=None if self.pose is None else self.pose.tolist())
        return result

    def project(self, points, k: np.ndarray, dist, scale: float = 1.0) -> np.ndarray:
        """Base-frame points (N x 3, mm) -> pixels of a preview that may be scaled down from the calibrated size."""
        pose = self.pose if self.pose is not None else np.eye(4)
        camera = np.asarray(points, np.float64).reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
        pixels, _ = cv2.projectPoints(camera.reshape(1, -1, 3), np.zeros(3), np.zeros(3), k, dist)
        return pixels.reshape(-1, 2) * scale


def draw(image: np.ndarray, result: dict, locator: Locator, k: np.ndarray, dist, scale: float = 1.0) -> None:
    """Outline the marker, and draw the robot base frame and plate where the current estimate puts them."""
    if result.get("corners"):
        corners = np.int32(np.rint(np.asarray(result["corners"]) * scale))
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
