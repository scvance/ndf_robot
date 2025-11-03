# ndf_traj_rewrite.py
import os
import h5py
import numpy as np
import torch
from typing import Optional, Tuple

from ndf_robot.model.vnn_occupancy_net_pointnet_dgcnn import VNNOccNet


# ----------------------------- SE(3) utils (wxyz) -----------------------------

def quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    q = q.astype(np.float32)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]
    ], dtype=np.float32)

def world_to_socket(points_world: np.ndarray, socket_pose_w: np.ndarray) -> np.ndarray:
    """
    points_world: (N,3) ; socket_pose_w: (7,) [pos(3), quat(wxyz)]
    returns (N,3) in socket-local frame
    """
    t = socket_pose_w[:3].astype(np.float32)
    R = quat_wxyz_to_R(socket_pose_w[3:].astype(np.float32))
    Pw = points_world.astype(np.float32)
    return (R.T @ (Pw - t).T).T


# ----------------------------- Model load -----------------------------

def build_vnnocc_model(ckpt_path: str, device: str = "cuda") -> torch.nn.Module:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
        cfg = ckpt.get("cfg", {})
    else:
        state_dict, cfg = ckpt, {}

    model = VNNOccNet(
        latent_dim=int(cfg.get("latent_dim", 256)),
        model_type=cfg.get("model_type", "pointnet"),
        sigmoid=bool(cfg.get("sigmoid", True)),
        return_features=True,
        acts=cfg.get("acts", "all"),
        scaling=float(cfg.get("scaling", 10.0)),
    ).to(device)

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"✅ Loaded VNNOccNet: {ckpt_path}")
    return model


# ----------------------------- Feature path (matches runtime) -----------------------------

@torch.no_grad()
def encode_step_features(
    model: torch.nn.Module,
    socket_pc_local: torch.Tensor,    # (N,3) float32 on device
    plug_queries_local: torch.Tensor, # (Q,3) float32 on device
    z_cached: Optional[torch.Tensor] = None,
    chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      z     : (1,D)
      feats : (Q,Df) L2-normalized
    Uses extract_latent (unless z_cached provided) and forward_latent chunked. No external scaling.
    """
    device = next(model.parameters()).device
    if z_cached is None:
        z = model.extract_latent({"point_cloud": socket_pc_local.unsqueeze(0).to(device)})  # (1,D)
    else:
        z = z_cached

    Q = plug_queries_local.shape[0]
    out = []
    for a in range(0, Q, chunk):
        b = min(a + chunk, Q)
        coords = plug_queries_local[a:b, :].unsqueeze(0).to(device)   # (1,q,3)
        f = model.forward_latent(z, coords)                            # (1,q,Df)
        out.append(f[0])
    feats = torch.cat(out, dim=0)
    feats = torch.nn.functional.normalize(feats, dim=-1)
    feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return z, feats


# ----------------------------- H5 helpers -----------------------------

def _copy_all(source: h5py.File, target: h5py.File):
    def _copy(name, obj):
        if isinstance(obj, h5py.Group):
            target.create_group(name)
            for k, v in obj.items():
                _copy(f"{name}/{k}", v)
        elif isinstance(obj, h5py.Dataset):
            compression = getattr(obj, "compression", None)
            target.create_dataset(name, data=obj[...], compression=compression)
        if hasattr(obj, "attrs"):
            for a, v in obj.attrs.items():
                target[name].attrs[a] = v
    for a, v in source.attrs.items():
        target.attrs[a] = v
    for name, obj in source.items():
        _copy(name, obj)


# ----------------------------- Main rewrite -----------------------------

def rewrite_h5_vnnocc(
    h5_in: str,
    ckpt_path: str,
    h5_out: Optional[str] = None,
    device: str = "cuda",
    step_subsample: int = 10,
    max_steps: Optional[int] = 1200,
    assume_socket_static: bool = True,   # if True, compute one z per episode from const/socket_pc_local
):
    """
    Adds VNNOccNet feature trajectories consistent with runtime (socket-local everything, no external scaling).
    Writes:
      /episode_X/ndf_traj : (T, Q, Df)
      /episode_X/z_traj   : (T, D) if not static; else (1, D)
    """
    if not os.path.exists(h5_in):
        raise FileNotFoundError(h5_in)

    dev = torch.device(device)
    model = build_vnnocc_model(ckpt_path, device)

    out_path = h5_out or h5_in
    same_file = (out_path == h5_in)

    fin = h5py.File(h5_in, "r")
    try:
        if same_file:
            fin.close()
            fin = h5py.File(h5_in, "r+")
            fout = fin
        else:
            fout = h5py.File(out_path, "w")
            _copy_all(fin, fout)

        episodes = [k for k in fin.keys() if k.startswith("episode_")]
        print(f"Found {len(episodes)} episodes")

        for ep_name in episodes:
            print(f"[episode] {ep_name}")
            ep_in = fin[ep_name]
            ep_out = fout[ep_name]

            # Steps list
            steps = sorted([k for k in ep_in.keys() if k.startswith("step_")],
                           key=lambda s: int(s.split("_")[1]))
            if not steps:
                print("  (no steps)")
                continue
            if max_steps is not None:
                steps = steps[:max_steps]

            # --- socket-local PC (prefer constant) ---
            socket_pc_local_np = None
            if "const" in ep_in and "socket_pc_local" in ep_in["const"]:
                socket_pc_local_np = ep_in["const"]["socket_pc_local"][...].astype(np.float32)   # (Ns,3)
                socket_pc_local_t = torch.from_numpy(socket_pc_local_np).to(dev)
                z_episode = None
                if assume_socket_static:
                    # one latent for the episode
                    z_episode, _ = encode_step_features(
                        model, socket_pc_local_t, plug_queries_local=torch.zeros((1,3), dtype=torch.float32, device=dev),
                        z_cached=None, chunk=1
                    )
            else:
                # No const/local socket PC — we will reconstruct per step from world
                z_episode = None

            traj_feats = []
            traj_latents = []
            wrote_latent_once = False

            for st in steps[::step_subsample]:
                g = ep_in[st]

                # --- socket-local socket PC (step) if not available as const ---
                if socket_pc_local_np is None:
                    if "pc" in g and "socket_world" in g["pc"]:
                        socket_world = g["pc"]["socket_world"][...].astype(np.float32)   # (E, Ns, 3) or (Ns,3)
                        pose = g["traj"]["socket_root_pose_w"][...].astype(np.float32)    # (E,7) or (7,)
                        # handle optional batch dimension E
                        if socket_world.ndim == 3:
                            socket_world = socket_world[0]
                        if pose.ndim == 2:
                            pose = pose[0]
                        socket_pc_local_np = world_to_socket(socket_world, pose)          # (Ns,3)
                        socket_pc_local_t = torch.from_numpy(socket_pc_local_np).to(dev)
                    else:
                        print(f"  step {st}: missing socket point cloud; skipping")
                        continue

                # --- plug queries in socket-local ---
                if "pc" in g and "plug_query_in_fixed" in g["pc"]:
                    X_local = g["pc"]["plug_query_in_fixed"][...].astype(np.float32)      # (E,Q,3) or (Q,3)
                    if X_local.ndim == 3:
                        X_local = X_local[0]
                else:
                    # fallback: world → socket
                    if "pc" not in g or "plug_query_world" not in g["pc"] or "traj" not in g or "socket_root_pose_w" not in g["traj"]:
                        print(f"  step {st}: missing queries; skipping")
                        continue
                    Xw = g["pc"]["plug_query_world"][...].astype(np.float32)              # (E,Q,3) or (Q,3)
                    pose = g["traj"]["socket_root_pose_w"][...].astype(np.float32)        # (E,7) or (7,)
                    if Xw.ndim == 3:
                        Xw = Xw[0]
                    if pose.ndim == 2:
                        pose = pose[0]
                    X_local = world_to_socket(Xw, pose)                                   # (Q,3)

                X_t = torch.from_numpy(X_local).to(dev)

                # --- z + features (no external scaling) ---
                if z_episode is not None:
                    z, feats = encode_step_features(model, socket_pc_local_t, X_t, z_cached=z_episode)
                    # keep only one z if static
                    if not wrote_latent_once:
                        traj_latents.append(z.squeeze(0).detach().cpu().numpy())
                        wrote_latent_once = True
                else:
                    # per-step z
                    z, feats = encode_step_features(model, socket_pc_local_t, X_t, z_cached=None)
                    traj_latents.append(z.squeeze(0).detach().cpu().numpy())

                traj_feats.append(feats.detach().cpu().numpy())

            if not traj_feats:
                print("  (no usable steps after subsample)")
                continue

            feats_traj = np.stack(traj_feats, axis=0)   # (T, Q, Df)

            # If static latent, store a single (1,D); else per-step (T,D)
            if traj_latents:
                z_traj = np.stack(traj_latents, axis=0)
            else:
                z_traj = np.stack([z_episode.squeeze(0).detach().cpu().numpy()], axis=0)

            # overwrite existing
            if "ndf_traj" in ep_out:
                del ep_out["ndf_traj"]
            if "z_traj" in ep_out:
                del ep_out["z_traj"]

            ep_out.create_dataset("ndf_traj", data=feats_traj, compression="gzip")
            ep_out.create_dataset("z_traj", data=z_traj, compression="gzip")
            print(f"  wrote {ep_name}/ndf_traj {feats_traj.shape}, z_traj {z_traj.shape}")

    finally:
        if fin != fout:
            fout.close()
        fin.close()

    print(f"✅ Done. Output: {out_path}")


# ----------------------------- CLI -----------------------------

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Rewrite HDF5 with VNNOccNet features (socket-local, no external scaling).")
    p.add_argument("--h5_in", required=True)
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--h5_out")
    p.add_argument("--device", default="cuda")
    p.add_argument("--step_subsample", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=1200)
    p.add_argument("--assume_socket_static", action="store_true", default=True)
    args = p.parse_args()

    rewrite_h5_vnnocc(
        h5_in=args.h5_in,
        ckpt_path=args.ckpt_path,
        h5_out=args.h5_out,
        device=args.device,
        step_subsample=args.step_subsample,
        max_steps=args.max_steps,
        assume_socket_static=args.assume_socket_static,
    )
