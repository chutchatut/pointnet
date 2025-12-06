import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

csv_path = "data/ModelNet40/metadata_modelnet40.csv"
meta = pd.read_csv(csv_path)
le = LabelEncoder().fit(meta['class'].tolist())


def _sample_random(pts, num_points):
    n = pts.shape[0]
    if n >= num_points:
        idx = np.random.choice(n, num_points, replace=False)
    else:
        pad_idx = np.random.choice(n, num_points - n, replace=True)
        idx = np.concatenate([np.arange(n), pad_idx])
    return pts[idx]


def _sample_fps(pts, num_points):
    N = pts.shape[0]
    if N <= num_points:
        return _sample_random(pts, num_points)

    chosen = np.zeros(num_points, dtype=np.int32)
    chosen[0] = np.random.randint(N)

    d = np.full(N, np.inf)
    last = pts[chosen[0]]

    for i in range(1, num_points):
        d = np.minimum(d, np.linalg.norm(pts - last, axis=1))
        next_idx = np.argmax(d)
        chosen[i] = next_idx
        last = pts[next_idx]

    return pts[chosen]


def _sample_uniform_grid(pts, num_points, resolution=32):
    """
    resolution: number of grid subdivisions per axis.
    Effective quantization = bounding-box / resolution
    """

    # normalize bounding box to [0,1]^3 for stable bins
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    rng = maxs - mins
    rng[rng == 0] = 1e-5  # avoid division by zero

    normed = (pts - mins) / rng
    voxel_idx = np.floor(normed * resolution).astype(np.int32)
    voxel_idx = np.clip(voxel_idx, 0, resolution - 1)

    # map voxel -> representative point index
    # using first point per voxel
    uniq, inv = np.unique(voxel_idx, axis=0, return_index=True)
    kept = pts[inv]  # one point per voxel

    n = kept.shape[0]

    if n >= num_points:
        # subsample voxels
        idx = np.random.choice(n, num_points, replace=False)
        return kept[idx]
    else:
        # pad by repeating
        pad_idx = np.random.choice(n, num_points - n, replace=True)
        idx = np.concatenate([np.arange(n), pad_idx])
        return kept[idx]


class ModelNet40Dataset(Dataset):
    """
    ModelNet40 dataset loader from metadata CSV.
    - CSV columns: 'object_path', 'class', 'split'
    - Each 'object_path' points to a .off file
    """

    def __init__(self, split="train", normalize=True, augment=False, num_points=1024, sampling='random'):
        self.meta = meta[meta.split == split].reset_index(drop=True)
        self.root = Path(csv_path).parent
        self.normalize = normalize
        self.augment = augment
        self.num_points = num_points  # << fixed number of vertices
        assert sampling in ["random", "fps", "grid"]
        match sampling:
            case "random":
                self.sampler = _sample_random
            case "fps":
                self.sampler = _sample_fps
            case "grid":
                self.sampler = _sample_uniform_grid
            case _:
                raise Exception(f"Unknown sampling method: {sampling}")

    def __len__(self):
        return len(self.meta)

    def _load_off(self, path: Path):
        """Load a .off file -> Nx3 numpy array"""
        with open(path, "r") as f:
            first_line = f.readline().strip()
            if not first_line.startswith("OFF"):
                raise ValueError(f"Invalid OFF header: {path}")

            if len(first_line) > 3:
                counts = first_line[3:].strip()
                n_verts, _, _ = map(int, counts.split())
            else:
                n_verts, _, _ = map(int, f.readline().strip().split())

            verts = [list(map(float, f.readline().strip().split()))
                     for _ in range(n_verts)]

        return np.array(verts, dtype=np.float32)

    def _normalize(self, pts):
        """Zero-center and scale to unit sphere"""
        pts = pts - np.mean(pts, axis=0)
        scale = np.max(np.linalg.norm(pts, axis=1))
        pts = pts / scale
        return pts

    def _augment(self, pts):
        """Random z-rotation + Gaussian jitter"""
        theta = np.random.uniform(0, 2 * np.pi)
        rot = np.array([[np.cos(theta), -np.sin(theta), 0],
                        [np.sin(theta),  np.cos(theta), 0],
                        [0, 0, 1]])
        pts = pts @ rot.T
        pts += np.clip(0.01 * np.random.randn(*pts.shape), -0.05, 0.05)
        return pts

    def _sample_points(self, pts):
        """Sample or pad to fixed number of points"""
        n = pts.shape[0]
        if n >= self.num_points:
            idx = np.random.choice(n, self.num_points, replace=False)
        else:
            # pad by repeating random points
            pad_idx = np.random.choice(n, self.num_points - n, replace=True)
            idx = np.concatenate([np.arange(n), pad_idx])
        return pts[idx]

    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        path = self.root / row["object_path"]
        label = le.transform([row["class"]])

        pts = self._load_off(path)

        if self.normalize:
            pts = self._normalize(pts)
        if self.augment:
            pts = self._augment(pts)

        pts = self.sampler(pts, self.num_points)

        pts = torch.from_numpy(pts.T).float()  # (3, num_points)
        label = torch.tensor(label, dtype=torch.long)
        return pts, label
