#!/usr/bin/env python3
import argparse
from pathlib import Path

import open3d as o3d
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ndf_robot.model.vnn_occupancy_net_pointnet_dgcnn import (
    VNNOccNet,
    VNNOccSDFNet,
)  # adjust import path if needed
from ndf_robot.model.implicit_ndf import ImplicitNDFTorch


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


def sample_around_mesh(points, n_samples=5000, expand=0.25):
    """Sample query points uniformly in an expanded bounding box around the mesh."""
    mn = points.min(axis=0)
    mx = points.max(axis=0)
    center = (mn + mx) / 2.0
    extent = (mx - mn)
    # expand box a bit so queries go outside the surface
    span = (1.0 + expand) * extent
    lo = center - span / 2.0
    hi = center + span / 2.0
    q = np.random.uniform(lo, hi, size=(n_samples, 3)).astype(np.float32)
    return q


def normalize_colors(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.min(0)) / (np.ptp(x, 0) + 1e-8)


def make_side_by_side_scene(mesh_splits, query_splits, color_splits, spacing=0.15):
    """
    Create a list of Open3D geometries where each mesh's query cloud is centered
    and translated along +X by i*spacing. Colors are per-point for queries; mesh
    points are drawn in a neutral gray.
    """
    geoms = []
    x_offset = 0.0
    mesh_color = np.array([0.6, 0.6, 0.6], dtype=np.float64)

    for mesh_pts, q_pts, c in zip(mesh_splits, query_splits, color_splits):
        # center both the mesh points and query cloud with the SAME shift
        mesh_center = mesh_pts.mean(axis=0, keepdims=True)
        mesh_c = mesh_pts - mesh_center
        qc = q_pts - mesh_center

        mesh_c[:, 0] += x_offset
        qc[:, 0] += x_offset

        mesh_pcd = o3d.geometry.PointCloud()
        mesh_pcd.points = o3d.utility.Vector3dVector(mesh_c.astype(np.float64))
        mesh_pcd.colors = o3d.utility.Vector3dVector(
            np.repeat(mesh_color[None], mesh_c.shape[0], axis=0)
        )

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(qc.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(c.astype(np.float64))

        geoms.append(mesh_pcd)
        geoms.append(pcd)

        x_offset += spacing

    return geoms


def draw_geoms(geoms, title, point_size=2.0, screenshot_path=None):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=900, visible=True)

    for g in geoms:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.point_size = float(point_size)
    opt.background_color = np.array([1.0, 1.0, 1.0])  # white background

    ctr = vis.get_view_control()
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_front([0.0, 0.0, -1.0])

    # focus on all geometry
    vis.poll_events()
    vis.update_renderer()
    all_points = np.concatenate([np.asarray(g.points) for g in geoms], axis=0)
    bbox = o3d.geometry.AxisAlignedBoundingBox.create_from_points(
        o3d.utility.Vector3dVector(all_points)
    )
    ctr.set_lookat(bbox.get_center())
    ctr.set_zoom(0.8)

    # optional screenshot of initial view
    if screenshot_path is not None:
        screenshot_path = str(screenshot_path)
        vis.capture_screen_image(screenshot_path, do_render=True)
        print(f"Saved screenshot to {screenshot_path}")

    vis.run()
    vis.destroy_window()


def _topk_indices_desc(values: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the top-k largest values, sorted by value desc."""
    if k <= 0:
        return np.array([], dtype=np.int64)
    if values.shape[0] <= k:
        return np.argsort(values)[::-1]
    part = np.argpartition(values, -k)[-k:]
    # keep indices sorted by score descending
    return part[np.argsort(values[part])[::-1]]


def build_offset_point_clouds(mesh_splits, query_splits, color_splits, feature_splits, spacing=0.15):
    """
    Build mesh + query point clouds laid out side-by-side while keeping metadata
    to enable interactive picking/highlighting.
    """
    mesh_entries = []
    query_entries = []
    x_offset = 0.0
    mesh_color = np.array([0.6, 0.6, 0.6], dtype=np.float64)

    for i, (mesh_pts, q_pts, cols, feats) in enumerate(
        zip(mesh_splits, query_splits, color_splits, feature_splits)
    ):
        mesh_center = mesh_pts.mean(axis=0, keepdims=True)
        mesh_c = mesh_pts - mesh_center
        qc = q_pts - mesh_center

        mesh_c[:, 0] += x_offset
        qc[:, 0] += x_offset

        mesh_pcd = o3d.geometry.PointCloud()
        mesh_pcd.points = o3d.utility.Vector3dVector(mesh_c.astype(np.float64))
        mesh_pcd.colors = o3d.utility.Vector3dVector(
            np.repeat(mesh_color[None], mesh_c.shape[0], axis=0)
        )

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(qc.astype(np.float64))
        cols64 = cols.astype(np.float64)
        pcd.colors = o3d.utility.Vector3dVector(cols64)

        mesh_entries.append((f"mesh_{i}", mesh_pcd))
        query_entries.append(
            {
                "name": f"queries_{i}",
                "geom": pcd,
                "base_colors": cols64,
                "features": feats,
                "mesh_idx": i,
            }
        )

        x_offset += spacing

    return mesh_entries, query_entries


def launch_similarity_viewer(mesh_entries, query_entries, point_size=2.0, top_k=5) -> bool:
    """
    Interactive Open3D viewer that lets the user click a query point and
    highlights the top-K most similar descriptor matches on each mesh.
    """
    try:
        import open3d.visualization.gui as gui
        import open3d.visualization.rendering as rendering
    except Exception as exc:
        print(f"Open3D GUI is not available ({exc}); skipping interactive viewer.")
        return False

    if not hasattr(o3d.visualization, "O3DVisualizer"):
        print("Open3D build missing O3DVisualizer; skipping interactive viewer.")
        return False

    app = gui.Application.instance
    app.initialize()
    vis = o3d.visualization.O3DVisualizer(
        "Query Points — click to see descriptor neighbors",
        1280,
        900,
    )
    vis.show_settings = False
    # Open3D API changed signatures across versions; try a few options.
    try:
        vis.set_background([1.0, 1.0, 1.0, 1.0])
    except TypeError:
        try:
            vis.set_background(np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64), None)
        except TypeError:
            try:
                vis.set_background_color([1.0, 1.0, 1.0, 1.0])
            except Exception:
                print("Warning: could not set background color; using default.")

    def make_material():
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = float(point_size)
        return mat

    materials = {}
    for name, geom in mesh_entries:
        materials[name] = make_material()
        vis.add_geometry(name, geom, materials[name])

    name_to_query = {}
    for qe in query_entries:
        qe["active_colors"] = qe["base_colors"].copy()
        materials[qe["name"]] = make_material()
        vis.add_geometry(qe["name"], qe["geom"], materials[qe["name"]])
        name_to_query[qe["name"]] = qe

    vis.reset_camera_to_default()

    selected_color = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    neighbor_color = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    def _apply_highlight(selected_mesh_idx, selected_idx, topk_lookup):
        for qe in query_entries:
            # start from all black for clarity
            colors = np.zeros_like(qe["base_colors"])
            mesh_idx = qe["mesh_idx"]
            neigh_idxs = topk_lookup.get(mesh_idx, [])
            if neigh_idxs.size > 0:
                colors[neigh_idxs] = neighbor_color
            if mesh_idx == selected_mesh_idx and selected_idx is not None:
                colors[selected_idx] = selected_color
            qe["active_colors"] = colors
            qe["geom"].colors = o3d.utility.Vector3dVector(colors)

    def highlight(selected_mesh_idx, selected_idx, topk_lookup):
        _apply_highlight(selected_mesh_idx, selected_idx, topk_lookup)
        for qe in query_entries:
            vis.remove_geometry(qe["name"])
            vis.add_geometry(qe["name"], qe["geom"], materials[qe["name"]])
        vis.post_redraw()

    def on_picked(pick):
        if pick is None:
            return
        q_info = name_to_query.get(pick.geometry_name)
        if q_info is None:
            return
        idx = pick.primitive_id
        if idx < 0 or idx >= q_info["features"].shape[0]:
            print(f"Clicked invalid point id {idx} on {pick.geometry_name}")
            return

        query_feat = q_info["features"][idx]
        topk_lookup = {}
        print(f"\nPicked mesh {q_info['mesh_idx']} point {idx} ({pick.geometry_name})")
        for qe in query_entries:
            sims = qe["features"] @ query_feat
            topk_idx = _topk_indices_desc(sims, top_k)
            topk_lookup[qe["mesh_idx"]] = topk_idx
            sims_str = ", ".join(
                f"{i}:{s:.3f}" for i, s in zip(topk_idx.tolist(), sims[topk_idx].tolist())
            )
            print(f"  → mesh {qe['mesh_idx']} top-{min(top_k, sims.shape[0])}: {sims_str}")

        highlight(q_info["mesh_idx"], idx, topk_lookup)

    if hasattr(vis, "set_on_picked"):
        vis.set_on_picked(on_picked)
    elif hasattr(vis, "set_on_mouse"):
        def on_mouse(event):
            try:
                import open3d.visualization.gui as gui
            except Exception:
                return False

            if event.type != gui.MouseEvent.Type.BUTTON_DOWN:
                return False
            if event.button != gui.MouseButton.LEFT:
                return False

            # Try a few pick function signatures to support multiple Open3D versions.
            pick_result = None
            for picker in (
                lambda: vis.scene.pick(vis.view, event.x, event.y),
                lambda: vis.scene.pick(event.x, event.y),
                lambda: vis.scene.scene.pick(vis.scene.view, event.x, event.y),
            ):
                try:
                    pick_result = picker()
                    break
                except Exception:
                    continue

            if pick_result is None:
                return False

            # Extract geometry name and primitive id robustly across versions.
            geom_name = getattr(pick_result, "geometry_name", None)
            if geom_name is None:
                gid = getattr(pick_result, "object_id", None)
                if gid is not None and hasattr(vis.scene, "get_geometry_name"):
                    try:
                        geom_name = vis.scene.get_geometry_name(gid)
                    except Exception:
                        geom_name = None
            prim_id = getattr(pick_result, "primitive_id", -1)

            class PickWrapper:
                def __init__(self, geometry_name, primitive_id):
                    self.geometry_name = geometry_name
                    self.primitive_id = primitive_id

            if geom_name is None or prim_id < 0:
                return False
            on_picked(PickWrapper(geom_name, prim_id))
            return True

        vis.set_on_mouse(on_mouse)
    else:
        print("Open3D visualizer lacks picking callbacks; trying fallback picker.")
        return _fallback_picker(
            mesh_entries,
            query_entries,
            point_size,
            top_k,
            selected_color,
            neighbor_color,
            _apply_highlight,
        )

    app.add_window(vis)
    app.run()
    return True


def _fallback_picker(
    mesh_entries,
    query_entries,
    point_size,
    top_k,
    selected_color,
    neighbor_color,
    apply_highlight_fn,
):
    """
    Fallback interactive picker using VisualizerWithEditing (SHIFT+click) when
    O3DVisualizer callbacks are unavailable.
    """
    if len(query_entries) == 0:
        print("No query points to pick from; skipping interactive mode.")
        return False

    # Combine all query point clouds into one geometry for picking; keep mapping.
    combined_pts = []
    combined_cols = []
    mapping = []  # global idx -> (mesh_idx, local_idx)
    for qe in query_entries:
        pts = np.asarray(qe["geom"].points)
        combined_pts.append(pts)
        combined_cols.append(qe["base_colors"])
        mapping.extend([(qe["mesh_idx"], i) for i in range(pts.shape[0])])

    combined_pts = np.concatenate(combined_pts, axis=0)
    combined_cols = np.concatenate(combined_cols, axis=0)
    mapping = np.array(mapping, dtype=np.int64)

    combined_pcd = o3d.geometry.PointCloud()
    combined_pcd.points = o3d.utility.Vector3dVector(combined_pts)
    combined_pcd.colors = o3d.utility.Vector3dVector(combined_cols.astype(np.float64))

    geoms_all = [g for _, g in mesh_entries] + [qe["geom"] for qe in query_entries]

    print("Interactive picking fallback: SHIFT+Left-click a point, then close the pick window.")
    print("Close without picking to exit.")

    while True:
        vis = o3d.visualization.VisualizerWithEditing()
        vis.create_window(window_name="Pick a query point")
        vis.add_geometry(combined_pcd)
        vis.run()
        vis.destroy_window()

        picked = vis.get_picked_points()
        if not picked:
            print("No pick made; exiting interactive mode.")
            break

        pid = picked[0]
        if pid < 0 or pid >= mapping.shape[0]:
            print(f"Picked invalid id {pid}; try again.")
            continue

        mesh_idx, local_idx = mapping[pid]
        q_info = next((qe for qe in query_entries if qe["mesh_idx"] == mesh_idx), None)
        if q_info is None:
            print("Could not resolve picked mesh; skipping.")
            continue

        query_feat = q_info["features"][local_idx]
        topk_lookup = {}
        print(f"\nPicked mesh {mesh_idx} point {local_idx}")
        for qe in query_entries:
            sims = qe["features"] @ query_feat
            topk_idx = _topk_indices_desc(sims, top_k)
            topk_lookup[qe["mesh_idx"]] = topk_idx
            sims_str = ", ".join(
                f"{i}:{s:.3f}" for i, s in zip(topk_idx.tolist(), sims[topk_idx].tolist())
            )
            print(f"  → mesh {qe['mesh_idx']} top-{min(top_k, sims.shape[0])}: {sims_str}")

        apply_highlight_fn(mesh_idx, local_idx, topk_lookup)
        draw_geoms(
            geoms_all,
            "Top-K descriptor matches",
            point_size=point_size,
        )

    return True


# ---------------------- Main ----------------------

@torch.no_grad()
def main(args):
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --------- Load model ----------
    print(f"Loading model checkpoint from {args.checkpoint}")
    if args.implicit:
        cfg = {
            "lr": args.lr,
            "latent_dim": args.latent_dim,
            "acts": "all",
            "ndf_normalize_feat": True,
            "lndf_k": 40,
            "ds_ratio": 1.0,
            "ds_method": "farthest",
            "so2_inv_const": 0.0,
            "early_fusion": True,
            "scene_norm_mode": "none",
            "scaling": float(args.scaling),
            "multi_head": False,
            "predict_occ": True,
            "predict_sdf": False,
            "predict_grad": False,
            "grad_equivariant": False,
            "apply_sigmoid_to_occ": False,
            "train_occ": True,
            "sdf_grad_loss_w": 0.0,
            "sdf_trunc": 0.0,
            "contact_thres": 0.0,
            "contact_margin_loss_w": 0.0,
            "assume_bbox_count": 4096,
        }
        model = ImplicitNDFTorch(cfg).to(device)
    else:
        if args.use_sdf:
            model = VNNOccSDFNet(
                latent_dim=args.latent_dim,
                model_type=args.model_type,
                return_features=True,
                scaling=args.scaling,
            ).to(device)
        else:
            model = VNNOccNet(
                latent_dim=args.latent_dim,
                model_type=args.model_type,
                return_features=True,
                scaling=args.scaling,
            ).to(device)

    # Robust state-dict loader (handles DDP "module." prefix and wrapped {"model": ...} checkpoints)
    state = torch.load(args.checkpoint, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state_dict = state["model"]
    else:
        state_dict = state

    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    load_res = model.load_state_dict(state_dict, strict=not args.allow_state_mismatch)
    if hasattr(load_res, "missing_keys") and (load_res.missing_keys or load_res.unexpected_keys):
        print(
            "[Checkpoint] missing keys:", load_res.missing_keys,
            "unexpected keys:", load_res.unexpected_keys,
        )
    model.eval()

    all_features = []
    mesh_pointclouds = []
    mesh_querypoints = []

    # --------- Load meshes, sample queries, normalize, extract features ----------
    for mesh_path in args.meshes:
        print(f"→ Processing {mesh_path}")
        pc = load_mesh_as_pc(mesh_path, n_points=args.surface_points)   # (P, 3) in world units

        # sample queries in the *same* (unnormalized) frame
        q_near = sample_near_surface(pc, n_samples=args.query_points_surface, noise_std=args.noise_std)
        if args.query_points_around > 0:
            q_around = sample_around_mesh(pc, n_samples=args.query_points_around, expand=args.around_expand)
            q = np.concatenate([q_near, q_around], axis=0)
        else:
            q = q_near

        # ---- mean-center both pc and q with the same center; optional radius scaling ----
        center = pc.mean(0, keepdims=True)            # (1, 3)
        pc_centered = pc - center                     # (P, 3)
        q_centered = q - center                       # (Q, 3)

        if args.normalize_scale:
            scale = np.max(np.linalg.norm(pc_centered, axis=1))  # scalar radius
            if scale <= 0:
                raise RuntimeError(f"Degenerate mesh scale for {mesh_path}")
            pc_proc = pc_centered / scale                 # (P, 3)
            q_proc = q_centered / scale                   # (Q, 3)
        else:
            pc_proc = pc_centered
            q_proc = q_centered

        # Subsample point cloud for the model (default 1024 points). Always give the
        # NDF a single mesh worth of points.
        replace_pc = pc_proc.shape[0] < args.pc_points
        idx_pc = np.random.choice(pc_proc.shape[0], args.pc_points, replace=replace_pc)
        pc_model = pc_proc[idx_pc]

        # To tensors (normalized coords)
        pc_t = torch.from_numpy(pc_model[None]).to(device)   # (1, P, 3)

        # Inference: single query at a time (chunk=1) to mirror NDF usage
        feats_list = []
        q_t = torch.from_numpy(q_proc).to(device)  # (Q, 3)
        if args.implicit:
            z, _ = model.extract_scene_latent({"scene_pc": pc_t})
        else:
            z = model.extract_latent({"point_cloud": pc_t})

        for start in range(0, q_t.shape[0], args.query_chunk):
            end = min(start + args.query_chunk, q_t.shape[0])
            coords = q_t[start:end].unsqueeze(0)  # (1, chunk, 3)
            if args.implicit:
                f = model.forward_descriptor(z, coords)
            else:
                f = model.forward_latent(z, coords)

            # Handle dict outputs that carry features
            if isinstance(f, dict):
                f = f.get("features", None)
            # Some implementations return (occ, features)
            if isinstance(f, (list, tuple)) and len(f) >= 2:
                f = f[1]
            if f is None:
                raise RuntimeError("Could not extract features from model output.")

            feats_list.append(f.squeeze(0))  # (chunk, D)
        feats = torch.cat(feats_list, dim=0)
        feats = F.normalize(feats, dim=-1)                     # L2-normalize
        feats_np = feats.cpu().numpy()

        mesh_pointclouds.append(pc_model)    # mean-centered mesh samples for viz
        mesh_querypoints.append(q_proc)      # mean-centered queries for viz
        all_features.append(feats_np)

    # Concatenate all features for shared PCA
    all_feats_np = np.concatenate(all_features, axis=0)
    print(f"Running PCA on {all_feats_np.shape[0]} points of dim {all_feats_np.shape[1]}")

    # Normalize all features jointly before PCA so the shared projection is comparable
    scaler = StandardScaler()
    all_feats_np = scaler.fit_transform(all_feats_np)

    pca = PCA(n_components=3)
    pca_feats = pca.fit_transform(all_feats_np)

    # Split back per mesh
    split_sizes = [f.shape[0] for f in all_features]
    split_cums = np.cumsum(split_sizes)[:-1]
    colors_pca_all = normalize_colors(pca_feats)
    colors_pca_splits = np.split(colors_pca_all, split_cums, axis=0)

    # --------- Open3D visualization: PCA colors ----------
    mesh_entries, query_entries = build_offset_point_clouds(
        mesh_pointclouds,
        mesh_querypoints,
        colors_pca_splits,
        all_features,
        spacing=args.spacing,
    )
    geoms_pca = [g for _, g in mesh_entries] + [qe["geom"] for qe in query_entries]

    screenshot_path = Path(args.output) if args.output is not None else None
    viewer_started = False
    if not args.no_interactive:
        viewer_started = launch_similarity_viewer(
            mesh_entries,
            query_entries,
            point_size=args.point_size,
            top_k=args.top_k,
        )

    if args.no_interactive or not viewer_started or screenshot_path is not None:
        draw_geoms(
            geoms_pca,
            "Query Points — colored by PCA(features)",
            point_size=args.point_size,
            screenshot_path=screenshot_path,
        )

    # --------- t-SNE (optional) ----------
    if args.tsne:
        print("Running t-SNE (3D colors)...")
        from sklearn.manifold import TSNE

        n = all_feats_np.shape[0]
        use_feats = all_feats_np
        if args.tsne_max_points > 0 and n > args.tsne_max_points:
            sel = np.random.choice(n, args.tsne_max_points, replace=False)
            use_feats = all_feats_np[sel]

            tsne = TSNE(
                n_components=3,
                perplexity=args.tsne_perplexity,
                learning_rate="auto",
                init="random",
                random_state=42,
            )
            ts = tsne.fit_transform(use_feats)
            ts_colors = normalize_colors(ts)

            # map selection indices back to per-mesh query coords
            cum_sizes = np.cumsum([0] + split_sizes)
            pts_sel = []
            mesh_sel = []
            cols_sel = []
            for i in range(len(split_sizes)):
                start, end = cum_sizes[i], cum_sizes[i + 1]
                mask_i = (sel >= start) & (sel < end)
                idxs_i = sel[mask_i] - start
                if idxs_i.size == 0:
                    continue
                pts_sel.append(mesh_querypoints[i][idxs_i])
                mesh_sel.append(mesh_pointclouds[i])
                cols_sel.append(ts_colors[mask_i])

            geoms_tsne = make_side_by_side_scene(
                mesh_sel, pts_sel, cols_sel, spacing=args.spacing
            )
        else:
            tsne = TSNE(
                n_components=3,
                perplexity=args.tsne_perplexity,
                learning_rate="auto",
                init="random",
                random_state=42,
            )
            ts = tsne.fit_transform(use_feats)
            ts_colors_all = normalize_colors(ts)
            ts_colors_splits = np.split(ts_colors_all, split_cums, axis=0)
            geoms_tsne = make_side_by_side_scene(
                mesh_pointclouds, mesh_querypoints, ts_colors_splits, spacing=args.spacing
            )

        draw_geoms(
            geoms_tsne,
            "Query Points — colored by t-SNE(features)",
            point_size=args.point_size,
        )

    # --------- UMAP (optional) ----------
    if args.umap:
        print("Running UMAP (3D colors)...")
        import umap

        reducer = umap.UMAP(
            n_components=3,
            random_state=42,
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
        )
        um = reducer.fit_transform(all_feats_np)
        um_colors_all = normalize_colors(um)
        um_colors_splits = np.split(um_colors_all, split_cums, axis=0)
        geoms_umap = make_side_by_side_scene(
            mesh_pointclouds, mesh_querypoints, um_colors_splits, spacing=args.spacing
        )
        draw_geoms(
            geoms_umap,
            "Query Points — colored by UMAP(features)",
            point_size=args.point_size,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize VNNOccNet feature PCA/t-SNE/UMAP near surface with Open3D."
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--meshes", type=str, nargs="+", required=True)
    parser.add_argument(
        "--expect_two",
        action="store_true",
        help="If set, assert exactly two meshes are provided.",
    )

    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument(
        "--model_type", type=str, default="pointnet", choices=["pointnet", "dgcnn"]
    )
    parser.add_argument(
        "--scaling",
        type=float,
        default=100.0,
        help="Internal model scaling applied to pc/queries (match training defaults).",
    )
    parser.add_argument("--surface_points", type=int, default=10000)
    parser.add_argument("--pc_points", type=int, default=1024,
                        help="Number of points to feed into the model per mesh (subsampled).")
    parser.add_argument("--query_points_surface", type=int, default=10000,
                        help="Number of near-surface noisy samples per mesh.")
    parser.add_argument("--query_points_around", type=int, default=0,
                        help="Number of uniform samples in expanded bbox per mesh (0 disables).")
    parser.add_argument("--noise_std", type=float, default=0.000)
    parser.add_argument("--around_expand", type=float, default=0.25,
                        help="Bounding-box expansion ratio for around-mesh samples.")
    parser.add_argument("--query_chunk", type=int, default=1,
                        help="How many query points to pass per forward; 1 matches single-query usage.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for repeatable sampling.")
    parser.add_argument(
        "--disable_scale_normalization",
        dest="normalize_scale",
        action="store_false",
        help="By default meshes are mean-centered then normalized to unit radius; set to disable scaling.",
    )
    parser.set_defaults(normalize_scale=False)
    parser.add_argument("--use_sdf", action="store_true")
    parser.add_argument("--implicit", action="store_true", help="Use ImplicitNDFTorch instead of VNNOccNet.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Only used to populate implicit config; not for eval.")
    parser.add_argument(
        "--allow_state_mismatch",
        action="store_true",
        help="Allow missing/unexpected keys when loading checkpoint (otherwise we raise).",
    )

    # Open3D / viz options
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional PNG path; saves a screenshot of the PCA view.",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        default=0.15,
        help="X-translation between meshes for side-by-side layout.",
    )
    parser.add_argument("--point_size", type=float, default=2.0)
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Show this many descriptor-nearest neighbors per mesh when clicking a point.",
    )
    parser.add_argument(
        "--no_interactive",
        action="store_true",
        help="Disable the interactive similarity viewer (useful on headless systems).",
    )

    # Optional extra embeddings
    parser.add_argument(
        "--tsne", action="store_true", help="Also show t-SNE-colored scene."
    )
    parser.add_argument("--tsne_perplexity", type=float, default=30.0)
    parser.add_argument(
        "--tsne_max_points",
        type=int,
        default=0,
        help="If >0, subsample to this many points for t-SNE coloring.",
    )

    parser.add_argument(
        "--umap", action="store_true", help="Also show UMAP-colored scene."
    )
    parser.add_argument("--umap_neighbors", type=int, default=15)
    parser.add_argument("--umap_min_dist", type=float, default=0.1)

    args = parser.parse_args()
    if args.expect_two and len(args.meshes) != 2:
        raise ValueError(f"--expect_two set but got {len(args.meshes)} meshes")
    main(args)
