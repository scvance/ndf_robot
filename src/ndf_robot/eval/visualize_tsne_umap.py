import argparse
import torch
import numpy as np
import open3d as o3d
from pathlib import Path
from sklearn.decomposition import PCA
from isaaclab.app import AppLauncher

# ---------------- IsaacLab app (must stay first) ----------------
def build_app(headless: bool, device: str):
    launcher = AppLauncher({
        "headless": headless,     # set False to pop windows
        "device": device,         # e.g., "cuda:0"
    })
    return launcher.app

# ---------------------- Utils ----------------------
def load_mesh_as_pc(mesh_path, n_points=10000):
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangles():
        raise RuntimeError(f"{mesh_path} is not a valid mesh file.")
    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=n_points)
    return np.asarray(pcd.points, dtype=np.float32)

def sample_near_surface(points, n_samples=5000, noise_std=0.002):
    idx = np.random.choice(points.shape[0], n_samples)
    noisy = points[idx] + np.random.randn(n_samples, 3).astype(np.float32) * noise_std
    return noisy.astype(np.float32)

def normalize_colors(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.min(0)) / (np.ptp(x, 0) + 1e-8)

def make_side_by_side_scene(query_splits, color_splits, titles=None, spacing=0.15, point_size=2.0):
    """
    Create a list of Open3D geometries where each mesh's query cloud is centered
    and translated along +X by i*spacing. Colors are per-point.
    """
    geoms = []
    x_offset = 0.0
    for i, (q, c) in enumerate(zip(query_splits, color_splits)):
        # center each cloud for comparable layout
        qc = q - q.mean(axis=0, keepdims=True)
        qc[:, 0] += x_offset

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(qc.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(c.astype(np.float64))
        geoms.append(pcd)

        # optional: small text billboard using coordinate frame + translation cues
        x_offset += spacing

    # point size (RenderOption) will be set at draw time
    return geoms

def draw_geoms(geoms, title, point_size=2.0):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=900, visible=True)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.point_size = float(point_size)
    opt.background_color = np.array([1, 1, 1])  # white bg helps color contrast
    ctr = vis.get_view_control()
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_front([0.0, 0.0, -1.0])
    # focus on all geometry
    vis.poll_events()
    vis.update_renderer()
    bbox = o3d.geometry.AxisAlignedBoundingBox.create_from_points(
        o3d.utility.Vector3dVector(np.concatenate([np.asarray(g.points) for g in geoms], axis=0))
    )
    ctr.set_lookat(bbox.get_center())
    ctr.set_zoom(0.8)
    # stay open interactively
    vis.run()
    vis.destroy_window()

# ---------------------- Main ----------------------
@torch.no_grad()
def main(args):
    # Isaac app must be created first
    _app = build_app(headless=True, device=args.device)

    from ndf_robot.model.ndf_compat_implicit_ndf import NDFCompatImplicitSDF
    device = torch.device("cuda" if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    wrapper = NDFCompatImplicitSDF.from_checkpoint(args.checkpoint, device=device)

    all_features = []
    mesh_querypoints = []

    # --------- Load meshes, sample queries, extract features ----------
    for mesh_path in args.meshes:
        print(f"→ Processing {mesh_path}")
        pc = load_mesh_as_pc(mesh_path, n_points=args.surface_points)
        q = sample_near_surface(pc, n_samples=args.query_points, noise_std=args.noise_std)

        # set normalization from a subset of the surface pc
        n = min(pc.shape[0], 1024)
        perm = np.random.permutation(n)
        wrapper.set_socket_pointclouds(torch.from_numpy(pc[:n][perm]).to(device))

        feats = wrapper._decode_features_chunked(
            env_id=0,
            X_socket_local=torch.from_numpy(q[None]).to(device),  # (1, Q, 3)
            chunk=args.chunk_size,
        )
        feats = torch.nn.functional.normalize(feats, dim=-1).cpu().numpy()  # (Q, D)

        mesh_querypoints.append(q)
        all_features.append(feats)

    # Concatenate for a single embedding fit
    all_feats_np = np.concatenate(all_features, axis=0)
    print(f"Embedding {all_feats_np.shape[0]} points of dim {all_feats_np.shape[1]}")
    split_sizes = [f.shape[0] for f in all_features]
    split_cums = np.cumsum(split_sizes)[:-1]

    # --------- PCA (for COLOR only) over all features ----------
    print("Running PCA (3D colors)...")
    pca = PCA(n_components=3)
    pca_feats = pca.fit_transform(all_feats_np)
    print("Explained variance ratio:", pca.explained_variance_ratio_)
    colors_pca_all = normalize_colors(pca_feats)
    colors_pca_splits = np.split(colors_pca_all, split_cums, axis=0)

    # Scene: query coordinates, colored by PCA
    geoms_pca = make_side_by_side_scene(mesh_querypoints, colors_pca_splits,
                                        spacing=args.spacing, point_size=args.point_size)
    draw_geoms(geoms_pca, "Query Points — colored by PCA(features)", point_size=args.point_size)

    # --------- t-SNE (optional) ----------
    if args.tsne:
        print("Running t-SNE (3D colors)...")
        from sklearn.manifold import TSNE
        n = all_feats_np.shape[0]
        use_feats = all_feats_np
        # optional safety subsample for very large n
        if args.tsne_max_points > 0 and n > args.tsne_max_points:
            sel = np.random.choice(n, args.tsne_max_points, replace=False)
            use_feats = all_feats_np[sel]
            # we still need colors for all points; fit a small t-SNE then train a kNN regressor to map?
            # Simpler: warn and color only the selected subset; but side-by-side expects full splits.
            # So if subsampling, we disable splits and show one combined cloud.
            tsne = TSNE(n_components=3, perplexity=args.tsne_perplexity,
                        learning_rate='auto', init='random', random_state=42)
            ts = tsne.fit_transform(use_feats)
            ts_colors = normalize_colors(ts)
            # build a single combined cloud of the same subsample of queries
            # map selection indices back to per-mesh query coords
            # Build cumulative sizes to slice:
            cum_sizes = np.cumsum([0] + split_sizes)
            pts_sel = []
            cols_sel = []
            for i in range(len(split_sizes)):
                start, end = cum_sizes[i], cum_sizes[i+1]
                mask_i = (sel >= start) & (sel < end)
                idxs_i = sel[mask_i] - start
                if idxs_i.size == 0:
                    continue
                pts_sel.append(mesh_querypoints[i][idxs_i])
                cols_sel.append(ts_colors[mask_i])
            geoms_tsne = make_side_by_side_scene(pts_sel, cols_sel,
                                                 spacing=args.spacing, point_size=args.point_size)
        else:
            tsne = TSNE(n_components=3, perplexity=args.tsne_perplexity,
                        learning_rate='auto', init='random', random_state=42)
            ts = tsne.fit_transform(use_feats)
            ts_colors_all = normalize_colors(ts)
            ts_colors_splits = np.split(ts_colors_all, split_cums, axis=0)
            geoms_tsne = make_side_by_side_scene(mesh_querypoints, ts_colors_splits,
                                                 spacing=args.spacing, point_size=args.point_size)
        draw_geoms(geoms_tsne, "Query Points — colored by t-SNE(features)", point_size=args.point_size)

    # --------- UMAP (optional) ----------
    if args.umap:
        print("Running UMAP (3D colors)...")
        import umap
        reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=args.umap_neighbors, min_dist=args.umap_min_dist)
        um = reducer.fit_transform(all_feats_np)
        um_colors_all = normalize_colors(um)
        um_colors_splits = np.split(um_colors_all, split_cums, axis=0)
        geoms_umap = make_side_by_side_scene(mesh_querypoints, um_colors_splits,
                                             spacing=args.spacing, point_size=args.point_size)
        draw_geoms(geoms_umap, "Query Points — colored by UMAP(features)", point_size=args.point_size)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Side-by-side query visualization colored by PCA/t-SNE/UMAP of features.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--meshes", type=str, nargs="+", required=True)
    parser.add_argument("--surface_points", type=int, default=10000)
    parser.add_argument("--query_points", type=int, default=10000)
    parser.add_argument("--noise_std", type=float, default=0.0001)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--chunk_size", type=int, default=16384)
    parser.add_argument("--headless", action="store_true", help="Run Isaac app headless. Leave OFF to pop Open3D windows.")
    parser.add_argument("--tsne", action="store_true", help="Show t-SNE colored scene.")
    parser.add_argument("--tsne_perplexity", type=float, default=30.0)
    parser.add_argument("--tsne_max_points", type=int, default=0, help="If >0, subsample to this many points for t-SNE coloring.")
    parser.add_argument("--umap", action="store_true", help="Show UMAP colored scene.")
    parser.add_argument("--umap_neighbors", type=int, default=15)
    parser.add_argument("--umap_min_dist", type=float, default=0.1)
    parser.add_argument("--spacing", type=float, default=0.15, help="X-translation between meshes for side-by-side layout.")
    parser.add_argument("--point_size", type=float, default=2.0)
    args = parser.parse_args()
    main(args)
