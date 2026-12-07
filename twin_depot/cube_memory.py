"""Object permanence for cubes on the table, in the robot base frame.

A cube that rests on the table does not move unless something moves it, so it is remembered until there is
*evidence* that it is gone - never merely because the detector did not report it. Each frame, for every
remembered cube that was not detected, the pixels where it should be are examined:

* mostly covered by the arm model at the live joint angles   -> hidden by the arm: keep (``arm_occluded``)
* still the cube's colour                                    -> a missed detection: re-fit it on the plane
* table (unsaturated) for ``REMOVE_FRAMES`` frames in a row  -> taken away: forget it
* anything else (a hand, a shadow, a tool)                   -> hidden by something unknown: keep (``occluded``)

A cube is gripped when the fingertips are around it and the follower's gripper stalls at about a cube's width
(the cube stops the jaws, the leader keeps squeezing). It then rides with the gripper by forward kinematics and
is put back on the table under the gripper when the jaws open, until a detection confirms where it landed.

Poses are kept in the base frame, so a camera that is moved and relocked (base marker) keeps the memory valid.
"""

from __future__ import annotations

import collections
import itertools
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import table_plane
from .arm_silhouette import jaw_gap_mm
from .cuboid_pnp import CENTRED, HALF

MATCH_MM = 40.0          # a detection this close (base frame) to a remembered cube of its colour is that cube
ARM_COVER = 0.35         # share of the expected silhouette under the arm model that counts as "hidden by the arm"
CUBE_COLOUR = 0.45       # share of the expected silhouette still showing the cube's colour: it is there
TABLE_SHARE = 0.6        # share showing bare, unsaturated table ...
REMOVE_FRAMES = 6        # ... for this many frames in a row: the cube was taken away
GRASP_MM = 25.0          # gripperframe within this distance of the cube centre
GRASP_GAP_MM = (20.0, 35.0)   # jaw gap when stopped by a 29 mm cube (squeeze and compliance included)
RELEASE_GAP_MM = 38.0    # jaws opened past the cube: let go
CLOSING_MM = 8.0         # the gap shrank at least this much within CLOSING_S ...
CLOSING_S = 1.5
STALL_MM, STALL_S = 1.5, 0.25   # ... and then held still: the cube is stopping the jaws
SETTLE_S = 1.0           # after being put down, the fingers still surround it: judge it only after this
HELD_GAP_MM = (18.0, 40.0)    # jaws closed on something (fully closed is ~3 mm, open is > 40 mm)
TOOK_IT_MM, TOOK_IT_S = 50.0, 3.0  # a cube that vanishes while the closed gripper passed this close this recently


@dataclass
class Remembered:
    ident: int
    color: str
    pose: np.ndarray                 # base_from_cube
    state: str = "observed"
    last_seen: float = 0.0
    table_frames: int = 0
    attached: np.ndarray | None = None   # gripper_from_cube while gripped
    settle_until: float = 0.0            # just put down: no verdict on its pixels before this time
    track: dict | None = field(default=None, repr=False)  # this frame's optical track, when observed


def upright(pose: np.ndarray) -> np.ndarray:
    """The same cube standing on the table at its x, y and yaw (base frame: +z up)."""
    r = pose[:3, :3]
    flat = r[:, int(np.argmin(np.abs(r[2])))]   # the cube axis closest to horizontal carries the yaw
    e1 = flat - flat[2] * np.array([0, 0, 1.0])
    e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-6 else np.array([1.0, 0, 0])
    out = np.eye(4)
    out[:3, :3] = np.column_stack([e1, np.cross([0, 0, 1.0], e1), [0, 0, 1.0]])
    out[:3, 3] = [pose[0, 3], pose[1, 3], HALF]
    return out


class CubeMemory:
    def __init__(self, arm_model=None):
        self.arm = arm_model                 # ArmModel, or None: no arm reasoning (no joints published)
        self.cubes: list[Remembered] = []
        self._ids = itertools.count(100000)  # apart from the optical tracker's ids
        self._gaps: collections.deque = collections.deque(maxlen=120)
        self._tcp: collections.deque = collections.deque(maxlen=120)   # (time, gripperframe position, base mm)
        self.debug: dict = {}

    def reset(self):
        self.cubes.clear()
        self._gaps.clear()
        self._tcp.clear()

    def _took_it(self, cube, gripper, gap, now) -> bool:
        """Retrospective grip: the cube is gone from the table, the jaws are closed on something and the gripper
        passed over the cube a moment ago (the stall itself may have been missed between frames)."""
        if gripper is None or gap is None or not HELD_GAP_MM[0] <= gap <= HELD_GAP_MM[1]:
            return False
        if any(c.attached is not None for c in self.cubes):
            return False
        return any(now - t <= TOOK_IT_S and np.linalg.norm(p - cube.pose[:3, 3]) <= TOOK_IT_MM
                   for t, p in self._tcp)

    def _merge_duplicates(self):
        """Two remembered cubes of one colour in one place are one cube: keep the one seen this frame."""
        keep: list[Remembered] = []
        for cube in sorted(self.cubes, key=lambda c: (c.track is None, c.attached is None, c.ident)):
            if any(k.color == cube.color and np.linalg.norm(k.pose[:3, 3] - cube.pose[:3, 3]) < MATCH_MM
                   for k in keep):
                continue
            keep.append(cube)
        self.cubes = keep

    # -- helpers ------------------------------------------------------------------------------------------------
    @staticmethod
    def _silhouette(cam_pose, k, dist, shape):
        px = cv2.projectPoints(CENTRED @ cam_pose[:3, :3].T + cam_pose[:3, 3], np.zeros(3), np.zeros(3), k, dist)[0]
        px = px.reshape(8, 2)
        mask = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.rint(cv2.convexHull(px.astype(np.float32))).astype(np.int32).reshape(-1, 2), 1)
        return mask, px

    def _closing_then_stalled(self, now):
        if len(self._gaps) < 3:
            return False
        recent = [g for t, g in self._gaps if now - t <= STALL_S]
        window = [g for t, g in self._gaps if now - t <= CLOSING_S]
        if len(recent) < 2 or not window:
            return False
        return max(window) - recent[-1] >= CLOSING_MM and max(recent) - min(recent) <= STALL_MM

    def _track(self, cube: Remembered, camera_from_base, k, dist, now):
        cam = camera_from_base @ cube.pose
        px = cv2.projectPoints(CENTRED @ cam[:3, :3].T + cam[:3, 3], np.zeros(3), np.zeros(3), k, dist)[0]
        missing = max(0.0, now - cube.last_seen) * 1000
        return {"track_id": cube.ident, "color": cube.color, "camera_pose": cam.tolist(),
                "camera_xyz": cam[:3, 3].tolist(), "pixels": px.reshape(8, 2).tolist(),
                "source": cube.state, "measurement_index": None,
                "missing_ms": round(missing), "depth_age_ms": round(missing)}

    # -- per frame ----------------------------------------------------------------------------------------------
    def update(self, pose_tracks, estimates, image, k, dist, camera_from_base, arm_q, now):
        """Merge this frame's optical tracks into the memory and return the tracks to display (camera frame)."""
        dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        t_cb = np.asarray(camera_from_base, float)
        t_bc = np.linalg.inv(t_cb)
        gripper, arm_mask = None, None
        if self.arm is not None and arm_q is not None:
            self.arm.set(arm_q)
            gripper = self.arm.gripper_pose()
            self._gaps.append((now, jaw_gap_mm(arm_q[5])))
            self._tcp.append((now, gripper[:3, 3].copy()))
        gap = self._gaps[-1][1] if self._gaps and gripper is not None else None

        # 1. Gripped cubes ride with the gripper; opened jaws put them back on the table.
        for cube in self.cubes:
            if cube.attached is None:
                continue
            if gripper is None:                          # joints stopped: leave it where it was last carried
                cube.attached, cube.state = None, "remembered"
                cube.pose, cube.settle_until = upright(cube.pose), now + SETTLE_S
            elif gap is not None and gap > RELEASE_GAP_MM:
                cube.pose = upright(gripper @ cube.attached)
                cube.attached, cube.state = None, "remembered"
                cube.settle_until = now + SETTLE_S
            else:
                cube.pose, cube.state = gripper @ cube.attached, "grasped"

        # 2. This frame's detections, in the base frame.
        observations = []
        passthrough = []
        for p in pose_tracks:
            if p.get("measurement_index") is None:
                continue                                  # the memory replaces the tracker's own hold/predict
            est = estimates[p["measurement_index"]]
            resting = bool(est.get("table_fit"))
            observations.append((p, t_bc @ np.asarray(p["camera_pose"], float), resting))

        # 3. Associate detections with remembered cubes (greedy, nearest first, same colour).
        pairs = sorted(
            ((np.linalg.norm(pose[:3, 3] - c.pose[:3, 3]), oi, ci)
             for oi, (p, pose, _) in enumerate(observations)
             for ci, c in enumerate(self.cubes) if c.color == p["color"]),
            key=lambda x: x[0])
        used_o, used_c = set(), set()
        for distance, oi, ci in pairs:
            if distance > MATCH_MM or oi in used_o or ci in used_c:
                continue
            used_o.add(oi), used_c.add(ci)
            p, pose, resting = observations[oi]
            cube = self.cubes[ci]
            cube.track = p
            if cube.attached is not None:
                continue                                  # partly seen between the fingers: FK is better
            cube.pose = pose
            cube.state, cube.last_seen, cube.table_frames = "observed", now, 0
        for oi, (p, pose, resting) in enumerate(observations):
            if oi in used_o:
                continue
            if resting:
                self.cubes.append(Remembered(next(self._ids), p["color"], pose, "observed", now, track=p))
            else:
                passthrough.append(p)                     # off the table and not gripped: show, do not remember

        # 4. Remembered cubes that were not detected: look at what is where they should be.
        hsv = None
        for cube in list(self.cubes):
            if cube.attached is not None or cube.track is not None:
                continue
            if now < cube.settle_until:
                cube.state = "remembered"
                continue
            cam = t_cb @ cube.pose
            if cam[2, 3] <= 50:
                continue
            sil, px = self._silhouette(cam, k, dist, image.shape)
            area = int(sil.sum())
            if area < 6:                                  # outside the picture: nothing to judge, keep it
                cube.state = "remembered"
                continue
            if gripper is not None and arm_mask is None:
                arm_mask = self.arm.mask(t_cb, k, dist, image.shape)
            covered = 0.0 if arm_mask is None else float((sil & arm_mask).sum()) / area
            if covered >= ARM_COVER:
                cube.state, cube.table_frames = "arm_occluded", 0
                continue
            if hsv is None:
                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            free = sil.astype(bool) if arm_mask is None else sil.astype(bool) & ~arm_mask.astype(bool)
            free_n = max(1, int(free.sum()))
            colour = float(table_plane.colour_mask(hsv, cube.color)[free].sum()) / free_n
            table = float((hsv[..., 1][free] < 45).sum()) / free_n
            if colour >= CUBE_COLOUR:
                cube.table_frames = 0
                x, y, w, h = cv2.boundingRect(px.astype(np.float32))
                guess = {"color": cube.color, "box": [x, y, w, h], "camera_pose": cam.tolist(),
                         "camera_xyz": cam[:3, 3].tolist()}
                fit = table_plane.fit_resting(guess, hsv, k, dist, table_plane.plane_from_base(t_cb))
                if isinstance(fit, dict) and fit.get("table_fit") is True:
                    cube.pose, cube.last_seen, cube.state = t_bc @ np.asarray(fit["camera_pose"]), now, "refound"
                else:
                    cube.state = "remembered"
            elif table >= TABLE_SHARE and colour < 0.15:
                if self._took_it(cube, gripper, gap, now):
                    held = cube.pose.copy()
                    held[:3, 3] = gripper[:3, 3]          # between the fingertips
                    cube.attached, cube.pose, cube.state = np.linalg.inv(gripper) @ held, held, "grasped"
                    continue
                cube.table_frames += 1
                cube.state = "vanishing"
                if cube.table_frames >= REMOVE_FRAMES:
                    self.cubes.remove(cube)
            else:
                cube.state, cube.table_frames = "occluded", 0

        # 5. Grip: fingertips around a resting cube and the jaws stopped by it.
        if gripper is not None and gap is not None and GRASP_GAP_MM[0] <= gap <= GRASP_GAP_MM[1] \
                and self._closing_then_stalled(now) and not any(c.attached is not None for c in self.cubes):
            near = [(np.linalg.norm(c.pose[:3, 3] - gripper[:3, 3]), c) for c in self.cubes]
            near = [(d, c) for d, c in near if d <= GRASP_MM]
            if near:
                cube = min(near, key=lambda x: x[0])[1]
                cube.attached = np.linalg.inv(gripper) @ cube.pose
                cube.state = "grasped"

        self._merge_duplicates()
        nearest = min((np.linalg.norm(c.pose[:3, 3] - gripper[:3, 3]) for c in self.cubes), default=None)             if gripper is not None else None
        self.debug = {"gap_mm": None if gap is None else round(gap, 1),
                      "tcp_base_mm": None if gripper is None else np.round(gripper[:3, 3], 1).tolist(),
                      # out of the fingers: separates a misplaced base from a misjudged grip depth
                      "finger_axis": None if gripper is None else np.round(gripper[:3, 0], 3).tolist(),
                      "nearest_cube_mm": None if nearest is None else round(float(nearest), 1),
                      "stalled": bool(gripper is not None and self._closing_then_stalled(now)),
                      "gripped": next((c.color for c in self.cubes if c.attached is not None), None)}

        # 6. Output: the optical track where there is one, the memory elsewhere.
        out = []
        for cube in self.cubes:
            if cube.track is not None and cube.attached is None:
                out.append(cube.track)
            else:
                out.append(self._track(cube, t_cb, k, dist, now))
            cube.track = None
        return out + passthrough
