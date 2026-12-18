"""Datasets returning (past, future) bird's-eye-view (BEV) occupancy grids, shape (T, H, W).

SyntheticBEV  : a small driving world with three difficulty levels. Everything is rendered in the EGO frame,
                so a moving ego vehicle makes the static world move in the grid, like real LiDAR data.
                difficulty 0: objects move straight, ego stands still.
                difficulty 1: + ego moves and turns, objects accelerate and turn, static objects.
                difficulty 2: + noisy inputs (dropped cells, false hits) and objects that appear later.
NuScenesBEV   : the same kind of grids from real LiDAR sweeps (nuScenes-mini), with ego-motion compensation.
                NOTE: written against the devkit API but NOT yet tested on real data - test and fix it yourself.
"""
import numpy as np, torch
from torch.utils.data import Dataset

class SyntheticBEV(Dataset):
    def __init__(self, n=600, size=64, past=4, future=3, difficulty=1, seed=0):
        self.n, self.size, self.past, self.future, self.difficulty = n, size, past, future, difficulty
        self.seeds = np.random.default_rng(seed).integers(0, 1 << 30, n)
        self.cell = 0.5                                            # metres per cell, grid covers size*cell metres
    def __len__(self): return self.n

    def _render(self, pts, half, grid):
        # pts: (N,2) object centres in ego frame (metres, x right, y forward), half: (N,2) half extents
        s = self.size
        for (x, y), (hx, hy) in zip(pts, half):
            c0, c1 = int((x - hx) / self.cell + s / 2), int((x + hx) / self.cell + s / 2)
            r0, r1 = int((y - hy) / self.cell + s / 2), int((y + hy) / self.cell + s / 2)
            c0, c1, r0, r1 = max(c0, 0), min(c1 + 1, s), max(r0, 0), min(r1 + 1, s)
            if c0 < c1 and r0 < r1: grid[r0:r1, c0:c1] = 1

    def __getitem__(self, i):
        r = np.random.default_rng(self.seeds[i]); T = self.past + self.future; d = self.difficulty; dt = 0.5
        ext = self.size * self.cell / 2
        # ego motion (world frame)
        ego_v = r.uniform(2, 8) if d >= 1 else 0.0
        ego_yaw_rate = r.uniform(-0.15, 0.15) if d >= 1 else 0.0
        ego_p, ego_yaw = np.zeros(2), 0.0
        # dynamic objects: position, speed, heading, accel, turn rate
        nd = r.integers(3, 7)
        pos = r.uniform(-ext * 0.8, ext * 0.8, (nd, 2)); spd = r.uniform(0, 6, nd); head = r.uniform(0, 2 * np.pi, nd)
        acc = r.uniform(-1, 1, nd) if d >= 1 else np.zeros(nd); turn = r.uniform(-0.25, 0.25, nd) if d >= 1 else np.zeros(nd)
        half_d = r.uniform(0.8, 2.2, (nd, 2))
        # static objects (parked cars, walls)
        ns = r.integers(2, 6) if d >= 1 else 0
        spos = r.uniform(-ext * 0.9, ext * 0.9, (ns, 2)); half_s = r.uniform(1.0, 3.0, (ns, 2))
        appear = r.integers(0, T, nd) if d >= 2 else np.zeros(nd, int)       # frame at which an object becomes visible
        clean = np.zeros((T, self.size, self.size), np.float32)
        for t in range(T):
            ca, sa = np.cos(-ego_yaw), np.sin(-ego_yaw)
            R = np.array([[ca, -sa], [sa, ca]])
            vis = appear <= t
            if vis.any(): self._render(((pos[vis] - ego_p) @ R.T), half_d[vis], clean[t])
            if ns: self._render(((spos - ego_p) @ R.T), half_s, clean[t])
            # advance the world one step
            spd = np.clip(spd + acc * dt, 0, 10); head = head + turn * dt
            pos = pos + np.stack([np.cos(head), np.sin(head)], 1) * spd[:, None] * dt
            ego_p = ego_p + np.array([np.sin(ego_yaw), np.cos(ego_yaw)]) * ego_v * dt; ego_yaw += ego_yaw_rate * dt
        inp = clean[:self.past].copy()
        if d >= 2:                                                  # sensor noise on the inputs only
            drop = r.random(inp.shape) < 0.15; fp = r.random(inp.shape) < 0.004
            inp = np.where(drop, 0, inp); inp = np.maximum(inp, fp.astype(np.float32))
        return torch.from_numpy(inp), torch.from_numpy(clean[self.past:])

class NuScenesBEV(Dataset):
    """Real LiDAR -> BEV occupancy with ego-motion compensation into the frame of the last past sample.
    Needs: pip install nuscenes-devkit pyquaternion, and nuScenes-mini on disk. Train/val split by SCENE (see scene_ids)."""
    def __init__(self, dataroot, version="v1.0-mini", size=128, extent=40.0, past=4, future=3, scenes=None):
        from nuscenes.nuscenes import NuScenes
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        self.size, self.extent, self.past, self.future = size, extent, past, future
        self.samples, self.scene_of = [], []
        for k, sc in enumerate(self.nusc.scene):
            if scenes is not None and k not in scenes: continue
            toks, t = [], sc["first_sample_token"]
            while t: toks.append(t); t = self.nusc.get("sample", t)["next"]
            for s in range(len(toks) - past - future + 1): self.samples.append(toks[s:s + past + future]); self.scene_of.append(k)
    @staticmethod
    def _T(rec):                                                    # 4x4 transform from a pose/calibration record
        from pyquaternion import Quaternion
        T = np.eye(4); T[:3, :3] = Quaternion(rec["rotation"]).rotation_matrix; T[:3, 3] = rec["translation"]; return T
    def _points(self, token):
        from nuscenes.utils.data_classes import LidarPointCloud
        sd = self.nusc.get("sample_data", self.nusc.get("sample", token)["data"]["LIDAR_TOP"])
        pc = LidarPointCloud.from_file(f"{self.nusc.dataroot}/{sd['filename']}").points[:3]           # sensor frame
        sensor_to_ego = self._T(self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]))
        ego_to_world = self._T(self.nusc.get("ego_pose", sd["ego_pose_token"]))
        return pc, ego_to_world @ sensor_to_ego                       # points, sensor->world
    def _grid(self, pc, sensor_to_world, world_to_ref):
        h = np.vstack([pc, np.ones((1, pc.shape[1]))]); p = (world_to_ref @ sensor_to_world @ h)[:2].T
        keep = (np.abs(p) < self.extent).all(1); p = p[keep]
        idx = ((p + self.extent) / (2 * self.extent) * self.size).astype(int).clip(0, self.size - 1)
        g = np.zeros((self.size, self.size), np.float32); g[idx[:, 1], idx[:, 0]] = 1; return g
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        toks = self.samples[i]; ref_tok = toks[self.past - 1]                      # reference = last past frame
        sd = self.nusc.get("sample_data", self.nusc.get("sample", ref_tok)["data"]["LIDAR_TOP"])
        ref_ego_to_world = self._T(self.nusc.get("ego_pose", sd["ego_pose_token"]))
        world_to_ref = np.linalg.inv(ref_ego_to_world)
        gs = []
        for t in toks:
            pc, s2w = self._points(t); gs.append(self._grid(pc, s2w, world_to_ref))
        g = torch.from_numpy(np.stack(gs)); return g[:self.past], g[self.past:]
