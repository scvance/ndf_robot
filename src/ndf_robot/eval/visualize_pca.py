#!/usr/bin/env python3
import argparse
import torch
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path
from tqdm import tqdm

from ndf_robot.model.vnn_occupancy_net_pointnet_dgcnn import VNNOccNet  # adjust import path if needed


# ---------------------- Utils ----------------------

def load_mesh_as_pc(mesh_path, n_points=10000):
    """Load mesh and uniformly sample points on its surface."""
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangles():
        raise RuntimeError(f"{mesh_path} is not a valid mesh file.")
    mesh.compute_vertex_normals()
    # pcd = mesh.sample_points_poisson_disk(n_points)
    pcd = mesh.sample_points_uniformly(number_of_points=n_points)

    pts = np.asarray(pcd.points, dtype=np.float32)
    return pts


def sample_near_surface(points, n_samples=5000, noise_std=0.002):
    """Sample query points near surface by adding Gaussian noise."""
    idx = np.random.choice(points.shape[0], n_samples)
    noisy = points[idx] + np.random.randn(n_samples, 3) * noise_std
    return noisy.astype(np.float32)


def normalize_pc(pc):
    """Center and scale to unit sphere."""
    pc = pc - pc.mean(0, keepdims=True)
    scale = np.max(np.linalg.norm(pc, axis=1))
    return pc / scale


# ---------------------- Main ----------------------

@torch.no_grad()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print(f"Loading model checkpoint from {args.checkpoint}")
    model = VNNOccNet(
        latent_dim=args.latent_dim,
        model_type=args.model_type,
        return_features=True,
        scaling=args.scaling
    ).to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    all_features = []
    mesh_pointclouds = []
    mesh_querypoints = []

    # Load each mesh
    for mesh_path in args.meshes:
        print(f"→ Processing {mesh_path}")
        pc = load_mesh_as_pc(mesh_path, n_points=args.surface_points)
        # pc = normalize_pc(pc)

        q = sample_near_surface(pc, n_samples=args.query_points, noise_std=args.noise_std)

        # To tensors
        input_dict = {
            "point_cloud": torch.from_numpy(pc[None]).to(device),
            "coords": torch.from_numpy(q[None]).to(device)
        }

        # Inference
        z = model.extract_latent(input_dict)
        feats = model.forward_latent(z, input_dict["coords"])  # (1, N, D)
        feats_np = feats.squeeze(0).cpu().numpy()

        mesh_pointclouds.append(pc)
        mesh_querypoints.append(q)
        all_features.append(feats_np)

    # Concatenate all features for shared PCA
    all_feats_np = np.concatenate(all_features, axis=0)
    print(f"Running PCA on {all_feats_np.shape[0]} points of dim {all_feats_np.shape[1]}")
    pca = PCA(n_components=3)
    pca_feats = pca.fit_transform(all_feats_np)

    # Split back per mesh
    split_sizes = [f.shape[0] for f in all_features]
    pca_split = np.split(pca_feats, np.cumsum(split_sizes)[:-1])

    # ---------------------- Visualization ----------------------
    fig = plt.figure(figsize=(len(mesh_pointclouds) * 4, 4))
    for i, (mesh_path, q, pca_feat) in enumerate(zip(args.meshes, mesh_querypoints, pca_split)):
        ax = fig.add_subplot(1, len(mesh_pointclouds), i + 1, projection="3d")
        colors = (pca_feat - pca_feat.min(0)) / (np.ptp(pca_feat, 0) + 1e-8)
        # temporarily set all colors to black
        # colors = np.zeros_like(colors)
        ax.scatter(q[:, 0], q[:, 1], q[:, 2], c=colors, s=1)
        ax.set_box_aspect([1, 1, 1])
        ax.set_title(Path(mesh_path).stem)
        ax.set_axis_off()
        ax.view_init(elev=30, azim=45)

    plt.tight_layout()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    print(f"Saved PCA feature visualization to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize VNNOccNet feature PCA near surface.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--meshes", type=str, nargs="+", required=True)
    parser.add_argument("--output", type=str, default="feature_pca.png")
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--model_type", type=str, default="pointnet", choices=["pointnet", "dgcnn"])
    parser.add_argument("--scaling", type=float, default=10.0)
    parser.add_argument("--surface_points", type=int, default=10000)
    parser.add_argument("--query_points", type=int, default=10000)
    parser.add_argument("--noise_std", type=float, default=0.000)
    args = parser.parse_args()
    main(args)
