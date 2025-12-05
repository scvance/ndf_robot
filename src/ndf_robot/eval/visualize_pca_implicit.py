
import argparse
import torch
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path

from isaaclab.app import AppLauncher

launcher = AppLauncher({
    "headless": True,       # run headless
    "device": "cuda:0",     # optional
    # include any other AppLauncher options you care about
})
simulation_app = launcher.app

from ndf_robot.model.ndf_compat_implicit_ndf import NDFCompatImplicitSDF  # normalization + feature decode wrapper


# ---------------------- Utils ----------------------

def load_mesh_as_pc(mesh_path, n_points=10000):
    """Load mesh and uniformly sample points on its surface."""
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangles():
        raise RuntimeError(f"{mesh_path} is not a valid mesh file.")
    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=n_points)
    pts = np.asarray(pcd.points, dtype=np.float32)
    return pts


def sample_near_surface(points, n_samples=5000, noise_std=0.002):
    """Sample query points near surface by adding Gaussian noise."""
    idx = np.random.choice(points.shape[0], n_samples)
    noisy = points[idx] + np.random.randn(n_samples, 3).astype(np.float32) * noise_std
    return noisy.astype(np.float32)


# ---------------------- Main ----------------------

@torch.no_grad()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    # Build wrapper+model from checkpoint (pure PyTorch; no Omniverse)
    wrapper = NDFCompatImplicitSDF.from_checkpoint(args.checkpoint, device=device)

    all_features = []
    mesh_pointclouds = []
    mesh_querypoints = []

    for mesh_path in args.meshes:
        print(f"→ Processing {mesh_path}")
        # 1) surface point cloud (acts as the "scene_pc" for normalization + latent)
        pc = load_mesh_as_pc(mesh_path, n_points=args.surface_points).astype(np.float32)

        # 2) queries near surface (in the same object frame)
        q = sample_near_surface(pc, n_samples=args.query_points, noise_std=args.noise_std).astype(np.float32)

        # 3) set per-episode/socket normalization from surface pc
        n = min(pc.shape[0], 1024)
        perm = np.random.permutation(n)
        pc_perm = pc[:n][perm]
        wrapper.set_socket_pointclouds(torch.from_numpy(pc_perm).to(device))

        # 4) get per-query features (wrapper handles normalization + forward)
        feats = wrapper._decode_features_chunked(
            env_id=0,
            X_socket_local=torch.from_numpy(q[None]).to(device),  # (1,Q,3)
            chunk=args.chunk_size,
        )  # (Q, Df)

        feats = torch.nn.functional.normalize(feats, dim=-1)
        feats_np = feats.cpu().numpy()

        mesh_pointclouds.append(pc)
        mesh_querypoints.append(q)
        all_features.append(feats_np)

    # Concatenate all features for shared PCA
    all_feats_np = np.concatenate(all_features, axis=0)
    print(f"PCA on {all_feats_np.shape[0]} points of dim {all_feats_np.shape[1]}")
    pca = PCA(n_components=3)
    pca_feats = pca.fit_transform(all_feats_np)

    # Split back per mesh
    split_sizes = [f.shape[0] for f in all_features]
    pca_split = np.split(pca_feats, np.cumsum(split_sizes)[:-1])

    # ---------------------- Visualization ----------------------
    import math
    import matplotlib
    matplotlib.use("Agg")  # ensure headless save

    n_mesh = len(mesh_pointclouds)
    n_cols = n_mesh
    fig = plt.figure(figsize=(max(1, n_cols) * 4, 4))
    for i, (mesh_path, q, pca_feat) in enumerate(zip(args.meshes, mesh_querypoints, pca_split)):
        ax = fig.add_subplot(1, n_cols, i + 1, projection="3d")
        colors = (pca_feat - pca_feat.min(0)) / (np.ptp(pca_feat, 0) + 1e-8)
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
    parser = argparse.ArgumentParser(description="Visualize ImplicitNDF features (PCA) near surface.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--meshes", type=str, nargs="+", required=True)
    parser.add_argument("--output", type=str, default="feature_pca_implicitndf.png")
    parser.add_argument("--surface_points", type=int, default=10000, help="points sampled on mesh surface")
    parser.add_argument("--query_points", type=int, default=10000, help="query points near surface")
    parser.add_argument("--noise_std", type=float, default=0.0001, help="Gaussian noise std for near-surface sampling")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--chunk_size", type=int, default=16384, help="feature decoding batch size")
    args = parser.parse_args()
    main(args)
