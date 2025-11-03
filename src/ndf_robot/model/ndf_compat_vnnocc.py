import os
from typing import List, Optional, Union, Tuple

import torch
import numpy as np

# Your new model (import path may differ in your repo)
from ndf_robot.model.vnn_occupancy_net_pointnet_dgcnn import VNNOccNet  # <-- adjust to your actual module path

# Isaac Lab math helpers (vectorized transforms)
from isaaclab.utils import math as math_utils


Tensor = torch.Tensor


class NDFCompatVNN:
    """
    Compatibility layer that replaces all legacy NDF calls with VNNOccNet-backed functionality.

    Key invariants:
      - Uses VNNOccNet(return_features=True)
      - Encodes socket geometry via model.extract_latent({'point_cloud': ...})
      - Extracts per-query decoder features via model.forward_latent(z, coords)
      - Always returns L2-normalized features along the last dim
      - Shapes follow your environment conventions

    Public API:
      - from_checkpoint(ckpt_path, device)
      - set_socket_pointclouds(socket_pc)
      - set_plug_queries(plug_query_local)
      - ensure_latent(env_id)         -> z (1, D)
      - step_features(...)            -> (E, Q*Df)
      - features_for_poses(...)       -> (N, Q*Df) for candidate (pos, quat)
      - project_observation(step_feat,(d, seed)) -> (E, d) via fixed Gaussian map
    """

    def __init__(self, model: VNNOccNet, device: Union[str, torch.device] = "cuda"):
        assert isinstance(model, VNNOccNet), "Model must be an instance of VNNOccNet"
        self.model = model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.device = torch.device(device)
        self.latent_cache: dict[int, Tensor] = {}  # env_id -> (1, latent_dim)

        # Geometry references set by the environment:
        #   socket_pc_local : Tensor (N,3)  OR  List[Tensor(N,3)]
        #   plug_query_local: Tensor (Q,3)  OR  List[Tensor(Q,3)]
        self.socket_pc_local: Union[Tensor, List[Tensor]] = None
        self.plug_query_local: Union[Tensor, List[Tensor]] = None

        # Random projection matrix for compressed obs
        self._proj: Optional[Tensor] = None  # (d, K)

    # ---------------------------------------------------------------------
    # Construction / I/O
    # ---------------------------------------------------------------------
    @staticmethod
    def from_checkpoint(
        ckpt_path: str,
        device: Union[str, torch.device] = "cuda",
        *,
        # Defaults match your VNNOccNet signature
        latent_dim: int = 256,
        model_type: str = "pointnet",
        sigmoid: bool = True,
        acts: str = "all",
        scaling: float = 10.0,
    ) -> "NDFCompatVNN":
        """
        Build VNNOccNet(return_features=True) and load a checkpoint.
        Accepts either state_dict or {'model': state_dict, 'cfg': ...}.
        """
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(ckpt_path)

        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}

        model = VNNOccNet(
            latent_dim=int(cfg.get("latent_dim", latent_dim)),
            model_type=cfg.get("model_type", model_type),
            sigmoid=bool(cfg.get("sigmoid", sigmoid)),
            return_features=True,                 # <— critical
            acts=cfg.get("acts", acts),
            scaling=float(cfg.get("scaling", scaling)),
        ).to(device)

        model.load_state_dict(state, strict=False)
        return NDFCompatVNN(model, device)

    # ---------------------------------------------------------------------
    # Geometry setters
    # ---------------------------------------------------------------------
    def set_socket_pointclouds(self, socket_pc: Union[Tensor, List[Tensor]]):
        """
        Set the socket point cloud(s) in SOCKET-LOCAL coordinates.
        - Tensor: shared for all envs             (N, 3)
        - List[Tensor]: one per env               (N, 3)
        """
        if isinstance(socket_pc, list):
            self.socket_pc_local = [pc.to(self.device).float() for pc in socket_pc]
        else:
            self.socket_pc_local = socket_pc.to(self.device).float()

        # Clear latents; must re-encode
        self.latent_cache.clear()

    def set_plug_queries(self, plug_query_local: Union[Tensor, List[Tensor]]):
        """
        Set the canonical plug query points in PLUG-LOCAL frame.
        - Tensor: shared for all envs             (Q, 3)
        - List[Tensor]: one per env               (Q, 3)
        """
        if isinstance(plug_query_local, list):
            self.plug_query_local = [q.to(self.device).float() for q in plug_query_local]
        else:
            self.plug_query_local = plug_query_local.to(self.device).float()

    # ---------------------------------------------------------------------
    # Latent and feature extraction
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def ensure_latent(self, env_id: int) -> Tensor:
        """
        Returns z: (1, latent_dim) for the given env_id, computing it if needed.
        """
        if env_id in self.latent_cache:
            return self.latent_cache[env_id]

        # Select this env's socket point cloud (1, N, 3)
        if isinstance(self.socket_pc_local, list):
            pc = self.socket_pc_local[env_id].unsqueeze(0)
        else:
            # Shared socket across envs: use the same pc for all
            pc = self.socket_pc_local.unsqueeze(0)

        inputs = {"point_cloud": pc.to(self.device)}
        z = self.model.extract_latent(inputs)  # (1, D)
        self.latent_cache[env_id] = z
        return z

    @torch.no_grad()
    def _forward_latent_chunked(self, z: Tensor, Xs: Tensor, chunk: int = 16384) -> Tensor:
        """
        Chunked decoder feature extraction:
          z : (1, D)
          Xs: (1, Q, 3) in SOCKET-LOCAL
        Returns:
          feats: (Q, Df), L2-normalized per row
        """
        Q = Xs.shape[1]
        out_chunks = []
        for a in range(0, Q, chunk):
            b = min(a + chunk, Q)
            f = self.model.forward_latent(z, Xs[:, a:b, :].to(self.device))
            # forward_latent returns (B, q, Df); B==1
            out_chunks.append(f[0])  # (q, Df)
        feats = torch.cat(out_chunks, dim=0)
        return torch.nn.functional.normalize(feats, dim=-1)

    # ---------------------------------------------------------------------
    # Core computations used by the env
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def step_features(
        self,
        *,
        # env context
        num_envs: int,
        env_origins: Tensor,          # (E, 3)
        held_pos: Tensor,             # (E, 3) world
        held_quat: Tensor,            # (E, 4) world (wxyz)
        fixed_pos: Tensor,            # (E, 3) world
        fixed_quat: Tensor,           # (E, 4) world (wxyz)
    ) -> Tensor:
        """
        Computes per-env feature vectors for the current state.
        - Transforms canonical plug queries into SOCKET-LOCAL for each env
        - Encodes socket PC to latent z (cached per env)
        - Decodes features for all Q, normalizes, flattens
        Returns:
          step_feat: (E, Q*Df)
        """
        E = num_envs
        multi_plug = isinstance(self.plug_query_local, list)
        feats_env = []

        for env_id in range(E):
            # 1) plug queries in plug-local
            Q_local = self.plug_query_local[env_id] if multi_plug else self.plug_query_local  # (Q,3)

            # 2) transform plug queries -> WORLD
            X_world = math_utils.transform_points(
                points=Q_local.unsqueeze(0),                 # (1,Q,3)
                pos=held_pos[env_id].unsqueeze(0) + env_origins[env_id].unsqueeze(0),
                quat=held_quat[env_id].unsqueeze(0),
            )[0]  # (Q,3)

            # 3) WORLD -> SOCKET-LOCAL for this env
            X_rel = X_world - (fixed_pos[env_id] + env_origins[env_id]).unsqueeze(0)  # (Q,3)
            Xs = math_utils.quat_apply(
                math_utils.quat_inv(fixed_quat[env_id]).unsqueeze(0).expand(Q_local.shape[0], -1),
                X_rel,
            ).unsqueeze(0)  # (1, Q, 3)

            # 4) z and per-query features
            z = self.ensure_latent(env_id)                     # (1,D)
            feats = self._forward_latent_chunked(z, Xs)        # (Q,Df)

            feats_env.append(feats.reshape(-1))                # (Q*Df,)

        return torch.stack(feats_env, dim=0).contiguous()      # (E, Q*Df)

    @torch.no_grad()
    def features_for_poses(
        self,
        env_id: int,
        pos_world: Tensor,            # (N, 3)
        quat_world: Tensor,           # (N, 4) (wxyz)
    ) -> Tensor:
        """
        Compute a per-candidate feature vector (for reward surfaces, etc.).
        Uses this env's plug queries and socket latent.
        Returns:
          (N, Q*Df) unit-normalized per query then flattened.
        """
        assert self.plug_query_local is not None, "Plug queries not set"
        Q_local = self.plug_query_local if not isinstance(self.plug_query_local, list) \
                  else self.plug_query_local[env_id]  # (Q,3)
        Q = Q_local.shape[0]
        N = pos_world.shape[0]

        # Plug-local -> WORLD for all candidates
        X_world = math_utils.transform_points(
            points=Q_local.unsqueeze(0).expand(N, -1, -1),   # (N,Q,3)
            pos=pos_world,                                   # (N,3)
            quat=quat_world,                                 # (N,4)
        )  # (N,Q,3)

        # WORLD -> SOCKET-LOCAL for this env
        # (You must pass fixed_pos/fixed_quat externally if you prefer; here we assume
        #  you call this through a small wrapper that provides them.)
        raise_if_missing = (
            "features_for_poses requires WORLD->SOCKET-LOCAL transform.\n"
            "Wrap this method in your env and provide fixed_pos[env_id], fixed_quat[env_id]."
        )
        # To keep the adapter generic, we don't access env tensors here.
        # Provide a wrapper in your env calling `_features_for_poses_with_fixed(...)`.
        raise NotImplementedError(raise_if_missing)

    # Helper you can call from your env after supplying fixed pose:
    @torch.no_grad()
    def _features_for_poses_with_fixed(
        self,
        env_id: int,
        pos_world: Tensor,            # (N, 3)
        quat_world: Tensor,           # (N, 4)
        fixed_pos_env: Tensor,        # (3,)
        fixed_quat_env: Tensor,       # (4,)
    ) -> Tensor:
        Q_local = self.plug_query_local if not isinstance(self.plug_query_local, list) \
                  else self.plug_query_local[env_id]  # (Q,3)
        Q = Q_local.shape[0]
        N = pos_world.shape[0]

        X_world = math_utils.transform_points(
            points=Q_local.unsqueeze(0).expand(N, -1, -1),   # (N,Q,3)
            pos=pos_world,
            quat=quat_world,
        )  # (N,Q,3)

        X_rel = X_world - fixed_pos_env.unsqueeze(0)         # (N,Q,3)
        Xs = math_utils.quat_apply(
            math_utils.quat_inv(fixed_quat_env).unsqueeze(0).expand(N, -1).repeat_interleave(Q, dim=0),
            X_rel.reshape(N * Q, 3),
        ).reshape(N, Q, 3)

        z = self.ensure_latent(env_id)                       # (1,D)
        # Decode each candidate independently
        out = []
        for i in range(N):
            feats_i = self._forward_latent_chunked(z, Xs[i:i+1, :, :])   # (Q,Df)
            out.append(feats_i.reshape(-1))
        return torch.stack(out, dim=0)                        # (N, Q*Df)

    # ---------------------------------------------------------------------
    # Observation compression (random Gaussian projection)
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def project_observation(
        self,
        step_feat: Tensor,   # (E, K = Q*Df)
        obs_dim: int = 256,
        seed: int = 42,
    ) -> Tensor:
        """
        Returns compressed obs: (E, obs_dim). Creates (and caches) a fixed Gaussian projection.
        """
        E, K = step_feat.shape
        if self._proj is None or self._proj.shape[1] != K or self._proj.shape[0] != obs_dim:
            torch.manual_seed(seed)
            P = torch.randn(obs_dim, K, device=step_feat.device) / np.sqrt(obs_dim)
            self._proj = torch.nn.Parameter(P, requires_grad=False)
        return step_feat @ self._proj.T  # (E, d)
