#!/usr/bin/env python3
import argparse
import torch
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path
from ndf_robot.model.vnn_occupancy_net_pointnet_dgcnn import VNNOccNet  # adjust import path if needed


# ---------------------- Utils ----------------------

def load_mesh_as_pc(mesh_path, n_points=10000):
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangles():
        raise RuntimeError(f"{mesh_path} is not a valid mesh file.")
    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_poisson_disk(n_points)
    return np.asarray(pcd.points, dtype=np.float32)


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

    # Load meshes
    print(f"→ Loading socket mesh: {args.socket_mesh}")
    socket_pc = load_mesh_as_pc(args.socket_mesh, n_points=args.surface_points)
    socket_pc = normalize_pc(socket_pc)

    print(f"→ Loading peg mesh: {args.peg_mesh}")
    peg_pc = load_mesh_as_pc(args.peg_mesh, n_points=args.query_points)
    peg_pc = normalize_pc(peg_pc)

    # Compute bounding boxes to align peg above socket
    socket_min, socket_max = socket_pc.min(0), socket_pc.max(0)
    peg_min, peg_max = peg_pc.min(0), peg_pc.max(0)
    socket_center_xy = (socket_min[:2] + socket_max[:2]) / 2
    peg_center_xy = (peg_min[:2] + peg_max[:2]) / 2
    height_offset = (socket_max[2] - socket_min[2]) * 1.8  # lift peg 20% above socket

    # Align peg XY to socket XY and lift above in Z
    peg_pc[:, :2] -= peg_center_xy - socket_center_xy
    peg_pc[:, 2] += height_offset

    # Encode socket only
    input_socket = {"point_cloud": torch.from_numpy(socket_pc[None]).to(device)}
    z = model.extract_latent(input_socket)

    # Evaluate features on peg query points
    input_query = {"coords": torch.from_numpy(peg_pc[None]).to(device)}
    feats = model.forward_latent(z, input_query["coords"])
    feats_np = feats.squeeze(0).cpu().numpy()

    # PCA → RGB
    pca = PCA(n_components=3)
    pca_feats = pca.fit_transform(feats_np)
    RGB = (pca_feats - pca_feats.min(0)) / (np.ptp(pca_feats, 0) + 1e-8)

    # Optional: map to Inferno colormap
    from matplotlib import cm
    intensity = np.linalg.norm(RGB, axis=1)
    intensity = (intensity - intensity.min()) / (intensity.max() - intensity.min())
    inferno = cm.get_cmap("inferno")
    RGB_inferno = inferno(intensity)[:, :3]

    # ---------------------- Visualization ----------------------
    print("Visualizing peg ABOVE socket...")

    pc_socket = o3d.geometry.PointCloud()
    pc_socket.points = o3d.utility.Vector3dVector(socket_pc)
    pc_socket.colors = o3d.utility.Vector3dVector(np.zeros_like(socket_pc))  # black

    pc_peg = o3d.geometry.PointCloud()
    # shift the peg points slightly upwards for better visibility
    peg_pc[:, 2] += 1.0
    pc_peg.points = o3d.utility.Vector3dVector(peg_pc)
    pc_peg.colors = o3d.utility.Vector3dVector(RGB_inferno)

    o3d.visualization.draw_geometries([pc_peg])

    # Save 2D figure too
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    # ax.scatter(socket_pc[:, 0], socket_pc[:, 1], socket_pc[:, 2], c="black", s=0.5)
    ax.scatter(peg_pc[:, 0], peg_pc[:, 1], peg_pc[:, 2], c=RGB_inferno, s=0.5)
    ax.set_title("Peg query features above socket")
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(args.output, dpi=300)
    print(f"Saved 2D visualization to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize VNNOccNet peg query points above socket.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--socket_mesh", type=str, required=True)
    parser.add_argument("--peg_mesh", type=str, required=True)
    parser.add_argument("--output", type=str, default="peg_new_socket.png")
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--model_type", type=str, default="pointnet", choices=["pointnet", "dgcnn"])
    parser.add_argument("--scaling", type=float, default=10.0)
    parser.add_argument("--surface_points", type=int, default=10000)
    parser.add_argument("--query_points", type=int, default=10000)
    args = parser.parse_args()
    main(args)
