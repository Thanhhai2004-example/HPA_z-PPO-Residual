"""BulletScene: draws N quadrotors side by side and sets their attitudes frame by frame.

PyBullet is used for RENDERING ONLY: no gravity, no stepSimulation, no contacts.
The scene knows nothing about environments or policies - it only receives Euler
angles, so the same class can later display trajectories produced by a
PyBullet physics environment (approach B).

Angle convention
----------------
Trajectories are aerospace Euler angles (phi, theta, psi) in a NED-like body frame:
+phi = right side down, +theta = nose up, +psi = nose turns right (ZYX order).
PyBullet's world/body frame is FLU (x forward, y left, z up), where a positive
rotation about +y pitches the nose DOWN and about +z turns the nose LEFT, so the
display uses (phi, -theta, -psi).  See `aero_to_bullet_quat`.
"""
from __future__ import annotations

import os

import numpy as np
import pybullet as p
import pybullet_data

HERE = os.path.dirname(os.path.abspath(__file__))
QUAD_URDF = os.path.join(HERE, "quad.urdf")
REF_URDF = os.path.join(HERE, "quad_ref.urdf")


def aero_to_bullet_quat(eta):
    """(phi, theta, psi) aerospace -> PyBullet quaternion (x, y, z, w)."""
    phi, theta, psi = (float(v) for v in eta)
    return p.getQuaternionFromEuler([phi, -theta, -psi])


def bullet_quat_to_aero(q):
    r, pi, y = p.getEulerFromQuaternion(q)
    return np.array([r, -pi, -y])


class BulletScene:
    def __init__(self, names, mode="gui", ghost=True, spacing=1.0, height=1.0,
                 width=1280, img_height=720, cam_dist=None, cam_yaw=35.0, cam_pitch=-15.0, fov=40.0):
        assert mode in ("gui", "video")
        self.names, self.mode, self.ghost = list(names), mode, ghost
        self.W, self.H = width, img_height
        self.cid = p.connect(p.GUI if mode == "gui" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        p.setGravity(0, 0, 0, physicsClientId=self.cid)
        if mode == "gui":
            for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_SHADOWS):
                p.configureDebugVisualizer(flag, 0, physicsClientId=self.cid)
        p.loadURDF("plane.urdf", [0, 0, 0], physicsClientId=self.cid)

        n = len(self.names)
        self.target = [0.0, 0.0, height]
        # camera distance so that the row (n * spacing) fills the image width
        tan_h = np.tan(np.deg2rad(fov) / 2) * self.W / self.H
        self.cam = dict(distance=cam_dist or (n * spacing + 0.7) / (2 * tan_h), yaw=cam_yaw, pitch=cam_pitch)
        self.view = p.computeViewMatrixFromYawPitchRoll(self.target, self.cam["distance"], self.cam["yaw"],
                                                        self.cam["pitch"], 0, 2, physicsClientId=self.cid)
        self.proj = p.computeProjectionMatrixFOV(fov, self.W / self.H, 0.05, 50, physicsClientId=self.cid)
        # drones in a row along the camera's horizontal axis -> same size on screen, left to right
        right = np.array(self.view).reshape(4, 4).T[0, :3]
        right[2] = 0.0
        right /= np.linalg.norm(right)
        offs = (np.arange(n) - (n - 1) / 2) * spacing
        self.pos = [np.array(self.target) + o * right for o in offs]
        self.quads, self.refs = [], []
        for i, name in enumerate(self.names):
            # URDF_USE_INERTIA_FROM_FILE: otherwise PyBullet recomputes inertia from collision
            # shapes (none here) and gets 0; Table 3 values matter for a future physics env
            self.quads.append(p.loadURDF(QUAD_URDF, self.pos[i].tolist(), flags=p.URDF_USE_INERTIA_FROM_FILE,
                                         physicsClientId=self.cid))
            if ghost:
                self.refs.append(p.loadURDF(REF_URDF, self.pos[i].tolist(), physicsClientId=self.cid))
        if mode == "gui":
            p.resetDebugVisualizerCamera(self.cam["distance"], self.cam["yaw"], self.cam["pitch"],
                                         self.target, physicsClientId=self.cid)
            for i, name in enumerate(self.names):
                p.addUserDebugText(name, (self.pos[i] + [0, 0, 0.45]).tolist(), [0, 0, 0], 1.4,
                                   physicsClientId=self.cid)
            self.time_id = p.addUserDebugText("t = 0.00 s", [0, 0, height + 0.75], [0, 0, 0], 1.6,
                                              physicsClientId=self.cid)

    # ------------------------------------------------------------------ frame update
    def set_frame(self, t, etas, eta_ref=None):
        """etas: (N, 3) aerospace Euler angles [rad] (already exaggerated if wanted)."""
        for i, q in enumerate(self.quads):
            p.resetBasePositionAndOrientation(q, self.pos[i].tolist(), aero_to_bullet_quat(etas[i]),
                                              physicsClientId=self.cid)
            if self.ghost and eta_ref is not None:
                p.resetBasePositionAndOrientation(self.refs[i], self.pos[i].tolist(), aero_to_bullet_quat(eta_ref),
                                                  physicsClientId=self.cid)
        if self.mode == "gui":
            self.time_id = p.addUserDebugText(f"t = {t:5.2f} s", [0, 0, self.target[2] + 0.75], [0, 0, 0], 1.6,
                                              replaceItemUniqueId=self.time_id, physicsClientId=self.cid)

    def get_attitude(self, i):
        _, q = p.getBasePositionAndOrientation(self.quads[i], physicsClientId=self.cid)
        return bullet_quat_to_aero(q)

    # ------------------------------------------------------------------ video
    def _project(self, xyz):
        V = np.array(self.view).reshape(4, 4).T
        P = np.array(self.proj).reshape(4, 4).T
        c = P @ V @ np.array([*xyz, 1.0])
        ndc = c[:3] / c[3]
        return (ndc[0] + 1) / 2 * self.W, (1 - ndc[1]) / 2 * self.H

    def capture(self, t=None, extra_lines=()):
        """RGB frame (H, W, 3) uint8 with name labels and time drawn by Pillow."""
        from PIL import Image, ImageDraw, ImageFont
        img = p.getCameraImage(self.W, self.H, self.view, self.proj, shadow=0,
                               lightDirection=[1, 1, 3], renderer=p.ER_TINY_RENDERER,
                               physicsClientId=self.cid)[2]
        rgb = np.reshape(np.asarray(img, np.uint8), (self.H, self.W, 4))[:, :, :3]
        im = Image.fromarray(rgb)
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("arial.ttf", 26)
            small = ImageFont.truetype("arial.ttf", 18)
        except OSError:
            font = small = ImageFont.load_default()
        for i, name in enumerate(self.names):
            x, y = self._project(self.pos[i] + [0, 0, 0.5])
            w = d.textlength(name, font=font)
            d.text((x - w / 2, y), name, fill=(0, 0, 0), font=font)
        if t is not None:
            d.text((20, 16), f"t = {t:5.2f} s", fill=(0, 0, 0), font=font)
        for k, line in enumerate(extra_lines):
            d.text((20, self.H - 28 * (len(extra_lines) - k) - 8), line, fill=(40, 40, 40), font=small)
        return np.asarray(im)

    def close(self):
        p.disconnect(physicsClientId=self.cid)
