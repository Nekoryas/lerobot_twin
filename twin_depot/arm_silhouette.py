"""The real arm as the camera sees it: forward kinematics of the SO-101 model at the live joint angles.

Used by the cube memory to tell "hidden behind the arm" from "gone", and to carry a gripped cube along:

* ``mask``: the pixels the arm covers (convex hull of every link mesh, so slightly generous),
* ``gripper_pose``: ``base_from_gripper`` at the ``gripperframe`` site, between the fingertips,
* ``jaw_gap_mm``: the fingertip gap for a gripper angle (measured on the model's meshes).
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from .assets import ensure_so101_assets
from .joint_beacon import JOINTS

# Fingertip gap of the model: 2.6 mm at -0.17 rad, 15.8 mm at 0, 29.9 mm at 0.19 rad (nearest mesh points within
# 35 mm of the gripperframe site). Linear in the range that matters for a 29 mm cube.
GAP_AT_ZERO_MM, GAP_MM_PER_RAD = 15.8, 74.0
# The model's gripperframe site sits at the fingertips (+x points out of the fingers). A gripped cube sits deeper
# between the pads: its centre is this far back along -x. Seen on the real arm: with the gripper pointing down,
# the site ends up 10-18 mm below the centre of the cube it holds.
GRIP_DEPTH_MM = 18.0


def jaw_gap_mm(gripper_rad: float) -> float:
    return GAP_AT_ZERO_MM + GAP_MM_PER_RAD * float(gripper_rad)


class ArmModel:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(ensure_so101_assets(verbose=False)))
        self.data = mujoco.MjData(self.model)
        self._qadr = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self._site = self.model.site("gripperframe").id
        # Visual meshes only, each reduced to its convex-hull vertices (in the mesh frame).
        self._geoms = []
        for g in range(self.model.ngeom):
            if self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or self.model.geom_group[g] != 2:
                continue
            mid = self.model.geom_dataid[g]
            start, count = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
            verts = np.asarray(self.model.mesh_vert[start:start + count], float)
            hull = verts[ConvexHull(verts).vertices]
            if len(hull) > 300:  # the hull of an even subset: within a millimetre or so, and ten times cheaper
                hull = hull[np.linspace(0, len(hull) - 1, 300).astype(int)]
            self._geoms.append((g, hull))

    def set(self, q) -> None:
        self.data.qpos[:] = 0
        for adr, value in zip(self._qadr, q, strict=True):
            self.data.qpos[adr] = value
        mujoco.mj_kinematics(self.model, self.data)

    def tip_pose(self) -> np.ndarray:
        """``base_from_gripperframe``: the fingertips, +x pointing out of the fingers (mm)."""
        pose = np.eye(4)
        pose[:3, :3] = self.data.site_xmat[self._site].reshape(3, 3)
        pose[:3, 3] = self.data.site_xpos[self._site] * 1000.0          # model metres -> mm
        return pose

    def gripper_pose(self) -> np.ndarray:
        """Where a gripped cube's centre is: ``GRIP_DEPTH_MM`` back from the fingertips, between the pads."""
        pose = self.tip_pose()
        pose[:3, 3] -= GRIP_DEPTH_MM * pose[:3, 0]
        return pose

    def mask(self, camera_from_base, k, dist, shape) -> np.ndarray:
        """Pixels covered by the arm (after :meth:`set`), at the resolution of ``k``."""
        out = np.zeros(shape[:2], np.uint8)
        t = np.asarray(camera_from_base, float)
        dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        for g, verts in self._geoms:
            world = (verts @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]) * 1000.0
            cam = world @ t[:3, :3].T + t[:3, 3]
            cam = cam[cam[:, 2] > 20]
            if len(cam) < 3:
                continue
            px = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), k, dist)[0].reshape(-1, 2)
            if not np.isfinite(px).all():
                continue
            hull = cv2.convexHull(np.clip(px, -1e4, 1e4).astype(np.float32))
            cv2.fillConvexPoly(out, np.rint(hull).astype(np.int32).reshape(-1, 2), 1)
        return out
