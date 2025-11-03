import os
import os.path as osp
import argparse
import numpy as np
import trimesh
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, Dict, Any

# ----------------------------- Mesh utilities -----------------------------

def load_mesh(stl_path: str) -> trimesh.Trimesh:
    """
    Load an STL mesh as a Trimesh.Trimesh. If the file is a Scene,
    it will be merged into a single mesh.
    """
    mesh = trimesh.load(stl_path, force='mesh')
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    # Ensure normals and winding info are available
    if not mesh.is_winding_consistent:
        mesh = mesh.copy()
        mesh.fix_normals()
    return mesh

def center_mesh(mesh: trimesh.Trimesh) -> Tuple[trimesh.Trimesh, np.ndarray]:
    """Translate mesh so its vertex centroid is at the origin."""
    mesh = mesh.copy()
    centroid = mesh.vertices.mean(axis=0)
    mesh.vertices -= centroid
    return mesh, centroid

def normalize_mesh_scale(mesh: trimesh.Trimesh, target_size: float = 1.0) -> Tuple[trimesh.Trimesh, float]:
    """
    Uniformly scale the mesh so its largest AABB side length equals target_size.
    Returns the scaled mesh and the scalar scale factor applied.
    """
    mesh = mesh.copy()
    bounds = mesh.bounds
    current_size = float((bounds[1] - bounds[0]).max())
    scale = 1.0
    if current_size > 0:
        scale = target_size / current_size
        mesh.apply_scale(scale)
    return mesh, scale

# ----------------------------- Sampling -----------------------------

def sample_surface_points(mesh: trimesh.Trimesh, n_points: int) -> np.ndarray:
    """Uniformly sample points on the surface of the mesh."""
    pts, _ = trimesh.sample.sample_surface(mesh, n_points)
    return pts.astype(np.float32)

def sample_near_surface(mesh: trimesh.Trimesh, n_points: int, noise_std_frac: float = 0.005) -> np.ndarray:
    """
    Sample points on the surface and add small Gaussian noise.
    noise_std_frac is relative to the mesh's max AABB extent.
    """
    aabb_extent = float((mesh.bounds[1] - mesh.bounds[0]).max())
    sigma = max(1e-8, noise_std_frac * aabb_extent)
    base = sample_surface_points(mesh, n_points)
    noise = np.random.normal(loc=0.0, scale=sigma, size=base.shape).astype(np.float32)
    return (base + noise).astype(np.float32)

def sample_in_aabb(mesh: trimesh.Trimesh, n_points: int, padding: float = 0.1) -> np.ndarray:
    """
    Uniformly sample points in an axis-aligned bounding box around the mesh.
    padding is a fraction of each AABB side length.
    """
    # breakpoint()
    bmin, bmax = mesh.bounds
    extent = (bmax - bmin)
    pad = padding * extent
    low = (bmin - pad).astype(np.float32)
    high = (bmax + pad).astype(np.float32)
    pts = np.random.uniform(low, high, size=(n_points, 3)).astype(np.float32)
    return pts

def sample_in_aabb_bounds(bounds: np.ndarray, n_points: int, padding: float = 0.1) -> np.ndarray:
    """
    Uniformly sample points in an AABB given bounds [[min],[max]].
    padding is a fraction of each side length.
    """
    bmin = bounds[0].astype(np.float32)
    bmax = bounds[1].astype(np.float32)
    extent = (bmax - bmin).astype(np.float32)

    # if any side is zero (flat mesh), pad a tiny epsilon so uniform() works
    extent = np.where(extent <= 0.0, 1e-6, extent)

    pad = (padding * extent).astype(np.float32)
    low = (bmin - pad).astype(np.float32)
    high = (bmax + pad).astype(np.float32)

    return np.random.uniform(low, high, size=(n_points, 3)).astype(np.float32)

def safe_bounds(mesh: trimesh.Trimesh) -> np.ndarray:
    """
    Return [[xmin,ymin,zmin],[xmax,ymax,zmax]] as float32.
    Falls back to vertex min/max if mesh.bounds is missing/invalid.
    """
    b = getattr(mesh, "bounds", None)
    if b is None or not np.all(np.isfinite(b)):
        V = getattr(mesh, "vertices", None)
        if V is None or len(V) == 0:
            raise ValueError("Mesh has no vertices; cannot compute bounds.")
        bmin = np.min(V, axis=0)
        bmax = np.max(V, axis=0)
        b = np.stack([bmin, bmax], axis=0)
    return b.astype(np.float32)

# ----------------------------- Occupancy -----------------------------

def occupancy_signed_distance(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """
    Use signed distance to determine occupancy: inside => 1.0, outside => 0.0.
    Negative distance is "inside" for watertight meshes.
    """
    try:
        # trimesh.proximity.signed_distance can be faster and more robust if rtree available
        from trimesh.proximity import signed_distance
        sd = signed_distance(mesh, points)  # shape: (N,)
        return (sd <= 0.0).astype(np.float32)
    except Exception:
        # Fallback to contains (requires watertight; can be slower)
        mask = mesh.contains(points)
        return mask.astype(np.float32)

# ----------------------------- Per-file processing -----------------------------

def process_stl_file(
    stl_path: str,
    n_box_points: int = 1024,
    n_near_surface_points: int = 3072,
    center: bool = True,
    normalize: bool = False,
    target_size: float = 1.0,
    aabb_padding: float = 0.1,
    near_noise_std_frac: float = 0.005,
) -> Dict[str, Any]:
    mesh = load_mesh(stl_path)            # triangulated & concatenated if scene
    centroid = np.zeros(3, dtype=np.float32)
    if center:
        mesh, centroid = center_mesh(mesh)
        centroid = centroid.astype(np.float32)

    scale = 1.0
    if normalize:
        mesh, scale = normalize_mesh_scale(mesh, target_size)
        scale = float(scale)

    bounds = safe_bounds(mesh)            # cache robust bounds

    point_cloud_full = sample_surface_points(mesh, n_points=5000)

    return {
        "mesh_proc": mesh,                # triangulated, centered/normalized mesh
        "point_cloud_full": point_cloud_full,
        "centroid": centroid,
        "scale": np.float32(scale),
        "bounds": bounds,
        "stl_stem": Path(stl_path).stem,
    }


# ----------------------------- Dataset generator -----------------------------

def generate_dataset_from_stls(
    stl_dir: str,
    save_dir: str,
    samples_per_object: int = 1,
    n_box_points: int = 1024,
    n_near_surface_points: int = 3072,
    center: bool = True,
    normalize: bool = False,
    target_size: float = 1.0,
    aabb_padding: float = 0.1,
    near_noise_std_frac: float = 0.005,
    test_split: float = 0.2,   # 80/20 by default
    seed: int = 42,
):
    os.makedirs(save_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    stl_files = sorted(list(Path(stl_dir).glob("*.stl")) + list(Path(stl_dir).glob("*.STL")))
    if len(stl_files) == 0:
        raise ValueError(f"No STL files found in {stl_dir}")

    print(f"Found {len(stl_files)} STL files")

    # 80/20 split (by default)
    n_test = int(round(len(stl_files) * test_split))
    rng.shuffle(stl_files)
    test_objects = stl_files[:n_test]
    train_objects = stl_files[n_test:]
    print(f"Train objects: {len(train_objects)}")
    print(f"Test objects: {len(test_objects)}")

    with open(osp.join(save_dir, "train_object_split.txt"), "w") as f:
        f.write("\n".join([p.stem for p in train_objects]))
    with open(osp.join(save_dir, "test_object_split.txt"), "w") as f:
        f.write("\n".join([p.stem for p in test_objects]))

    global_idx = 0
    for split_name, objects in (("train", train_objects), ("test", test_objects)):
        for obj_idx, stl_path in enumerate(tqdm(objects, desc=f"Processing {split_name}")):
            try:
                # One base processing per object (deterministic geometry)
                base = process_stl_file(
                    str(stl_path),
                    n_box_points=n_box_points,
                    n_near_surface_points=n_near_surface_points,
                    center=center,
                    normalize=normalize,
                    target_size=target_size,
                    aabb_padding=aabb_padding,
                    near_noise_std_frac=near_noise_std_frac,
                )
            except Exception as e:
                print(f"[WARN] Skipping {stl_path} due to error: {e}")
                continue

            # Generate multiple stochastic samples per object (re-draw points)
            # Generate multiple stochastic samples per object (re-draw points)
            for s in range(samples_per_object):
                # Reuse cached bounds and processed mesh
                bounds = base["bounds"]
                mesh_proc = base["mesh_proc"]

                # 1024 from padded AABB (no mesh object required)
                bbox_points = sample_in_aabb_bounds(bounds, n_box_points, padding=aabb_padding)

                # 3072 near-surface: sample on surface of triangulated mesh + gaussian noise
                near_surface_points = sample_near_surface(
                    mesh_proc,
                    n_near_surface_points,
                    noise_std_frac=near_noise_std_frac
                )

                # Occupancy with the same processed mesh (center/normalize applied exactly once)
                bbox_occ = occupancy_signed_distance(mesh_proc, bbox_points)
                near_surface_occ = occupancy_signed_distance(mesh_proc, near_surface_points)
                save_path = osp.join(save_dir, f"{split_name}_{base['stl_stem']}_{s}_{global_idx}.npz")
                np.savez_compressed(
                    save_path,
                    stl_stem=base["stl_stem"],
                    point_cloud_full=base["point_cloud_full"],
                    centroid=base["centroid"],
                    scale=base["scale"],
                    bounds=bounds,
                    bbox_points=bbox_points,
                    bbox_occ=bbox_occ,
                    near_surface_points=near_surface_points,
                    near_surface_occ=near_surface_occ,
                )
                global_idx += 1


    print("\nDone.")
    print(f"Total samples saved: {global_idx}")
    print(f"Output directory: {save_dir}")

# ----------------------------- CLI -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate occupancy dataset from STL meshes (no cameras/rotations).")
    parser.add_argument("--stl_dir", type=str, required=True, help="Directory containing STL files")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save .npz samples")
    parser.add_argument("--samples_per_object", type=int, default=1, help="Number of stochastic samples per object")
    parser.add_argument("--n_box_points", type=int, default=1024, help="Uniform points from padded AABB")
    parser.add_argument("--n_near_surface_points", type=int, default=3072, help="Points sampled on surface + noise")
    parser.add_argument("--aabb_padding", type=float, default=0.10, help="Padding fraction for AABB sampling region")
    parser.add_argument("--near_noise_std_frac", type=float, default=0.005, help="Noise std as fraction of max AABB extent")
    parser.add_argument("--center", action="store_true", help="Center meshes by subtracting vertex centroid")
    parser.add_argument("--normalize", action="store_true", help="Normalize mesh scale to target_size")
    parser.add_argument("--target_size", type=float, default=1.0, help="Target AABB size when --normalize is used")
    parser.add_argument("--test_split", type=float, default=0.20, help="Fraction of objects for test split (default 0.20)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    generate_dataset_from_stls(
        stl_dir=args.stl_dir,
        save_dir=args.save_dir,
        samples_per_object=args.samples_per_object,
        n_box_points=args.n_box_points,
        n_near_surface_points=args.n_near_surface_points,
        center=args.center,
        normalize=args.normalize,
        target_size=args.target_size,
        aabb_padding=args.aabb_padding,
        near_noise_std_frac=args.near_noise_std_frac,
        test_split=args.test_split,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
