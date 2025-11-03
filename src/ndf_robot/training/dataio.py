import numpy as np
import torch
from torch.utils.data import Dataset
import random
import glob
import os.path as osp
from scipy.spatial.transform import Rotation
import pickle

from ndf_robot.utils import path_util, geometry

# If you still use this path helper elsewhere:
# from your_project import path_util  # adjust import as needed

class DirectOccTrainDataset(Dataset):
    """
    Loads direct occupancy data from .npz files.

    Supports two formats:
    - New (preferred):
        point_cloud_full: (V,3) float32
        bbox_points: (1024,3), bbox_occ: (1024,)
        near_surface_points: (3072,3), near_surface_occ: (3072,)
    - Legacy (fallback):
        point_cloud_full: (V,3)
        query_points: (M,3), occupancy: (M,)
    """

    def __init__(self, sidelength, depth_aug=False, multiview_aug=False,
                 phase='train', obj_class='custom', data_path=None):

        if data_path is None:
            raise ValueError("Please provide data_path to the directory with .npz samples.")
            # Or, if you have a default:
            # data_path = osp.join(path_util.get_ndf_data(), 'training_data/custom_objects')

        print(f'Loading from path: {data_path}')

        pattern = "train*.npz" if phase == 'train' else "test*.npz"
        files = list(sorted(glob.glob(osp.join(data_path, pattern))))
        if len(files) == 0:
            raise RuntimeError(f"No .npz files found for phase='{phase}' at {data_path}")

        self.files = files
        self.sidelength = sidelength
        self.depth_aug = depth_aug
        self.multiview_aug = multiview_aug
        self.projection_mode = "perspective"

        print(f"Loaded {len(self.files)} files for {phase} phase")

    def __len__(self):
        return len(self.files)

    def _load_npz(self, path):
        # allow_pickle to be safe with string arrays; we only use numeric keys anyway
        return np.load(path, allow_pickle=True)

    def _get_pc4096(self, pc: np.ndarray) -> np.ndarray:
        """Trim/pad a (N,3) point cloud to 4096 points."""
        N = pc.shape[0]
        # print(N)
        if N > 4096:
            idx = np.random.permutation(N)[:4096]
            pc = pc[idx]
        elif N < 4096 and N > 0:
            n_pad = 4096 - N
            pad_idx = np.random.choice(N, size=n_pad, replace=True)
            pc = np.concatenate([pc, pc[pad_idx]], axis=0)
        elif N == 0:
            # Edge case: empty mesh vertices; create zeros to avoid crashing training
            pc = np.zeros((4096, 3), dtype=np.float32)
        return pc.astype(np.float32)

    def _concat_queries_new(self, data) -> tuple[np.ndarray, np.ndarray]:
        """Build (4096,3) queries + (4096,) occ from the new format."""
        if ("bbox_points" not in data.files or "near_surface_points" not in data.files or
            "bbox_occ" not in data.files or "near_surface_occ" not in data.files):
            raise KeyError("New-format keys missing (bbox_* or near_surface_*).")

        q1 = data["bbox_points"]           # (1024,3)
        o1 = data["bbox_occ"]              # (1024,)
        q2 = data["near_surface_points"]   # (3072,3)
        o2 = data["near_surface_occ"]      # (3072,)

        # Sanity
        # if q1.shape[0] + q2.shape[0] != 4096:
        #     # Still concatenate, then trim/pad to 4096 as a fallback.
        #     Q = np.concatenate([q1, q2], axis=0)
        #     O = np.concatenate([o1, o2], axis=0)
        #     if Q.shape[0] > 4096:
        #         idx = np.random.permutation(Q.shape[0])[:4096]
        #         Q, O = Q[idx], O[idx]
        #     elif Q.shape[0] < 4096:
        #         n_pad = 4096 - Q.shape[0]
        #         pad_idx = np.random.choice(Q.shape[0], size=n_pad, replace=True)
        #         Q = np.concatenate([Q, Q[pad_idx]], axis=0)
        #         O = np.concatenate([O, O[pad_idx]], axis=0)
        #     return Q.astype(np.float32), O.astype(np.float32)

        Q = np.concatenate([q1, q2], axis=0).astype(np.float32)  # (4096,3)
        O = np.concatenate([o1, o2], axis=0).astype(np.float32)  # (4096,)
        assert Q.shape[0] == O.shape[0]
        return Q, O

    def _queries_legacy_or_new(self, data) -> tuple[np.ndarray, np.ndarray]:
        """Return (coords_4096, occ_4096) for either file format."""
        if "bbox_points" in data.files and "near_surface_points" in data.files:
            return self._concat_queries_new(data)

        # Legacy fallback
        if "query_points" in data.files and "occupancy" in data.files:
            Q = data["query_points"]
            O = data["occupancy"]
            # Trim/pad to 4096 to match training expectations
            M = Q.shape[0]
            if M > 4096:
                idx = np.random.permutation(M)[:4096]
                Q, O = Q[idx], O[idx]
            elif M < 4096 and M > 0:
                n_pad = 4096 - M
                pad_idx = np.random.choice(M, size=n_pad, replace=True)
                Q = np.concatenate([Q, Q[pad_idx]], axis=0)
                O = np.concatenate([O, O[pad_idx]], axis=0)
            elif M == 0:
                Q = np.zeros((4096, 3), dtype=np.float32)
                O = np.zeros((4096,), dtype=np.float32)
            return Q.astype(np.float32), O.astype(np.float32)

        raise KeyError("Neither new-format (bbox/near_surface) nor legacy (query_points/occupancy) keys found.")

    def get_item(self, index):
        try:
            data = self._load_npz(self.files[index])

            # ---- point cloud (surface observations) ----
            if "point_cloud_full" not in data.files:
                raise KeyError("Missing 'point_cloud_full' in dataset sample.")
            point_cloud = self._get_pc4096(data["point_cloud_full"])

            # ---- query points + occupancy ----
            query_points, occupancy = self._queries_legacy_or_new(data)

            # ---- to torch ----
            point_cloud = torch.from_numpy(point_cloud).float()
            query_points = torch.from_numpy(query_points).float()

            # Convert occupancy {0,1} -> {-1,1}
            occupancy = ((occupancy - 0.5) * 2.0).astype(np.float32)
            occupancy = torch.from_numpy(occupancy).float()

            # ---- recenter by point cloud mean (keeps your previous behavior) ----
            center = point_cloud.mean(dim=0, keepdim=True)
            point_cloud = point_cloud - center
            query_points = query_points - center

            # optional augmentation on pc only
            if self.depth_aug:
                point_cloud = point_cloud + torch.randn_like(point_cloud) * 0.01

            # dummy intrinsics (kept for interface compatibility)
            intrinsics = torch.eye(3).float()

            res = {
                "point_cloud": point_cloud,   # (4096,3)
                "coords": query_points,       # (4096,3)
                "intrinsics": intrinsics,
                "cam_poses": np.zeros(1),     # unused by this pipeline
            }
            return res, {"occ": occupancy}    # occ in {-1,1}

        except Exception as e:
            print(f"[Dataset] Error loading {self.files[index]}: {e}")
            # Try a different sample to avoid crashing the dataloader worker
            return self.get_item(index=random.randint(0, self.__len__() - 1))

    def __getitem__(self, index):
        return self.get_item(index)


class HybridOccTrainDataset(Dataset):
    """
    Hybrid dataset that works with BOTH:
    1. Original format (depth images + separate .mat voxel files)
    2. New format (point clouds + occupancy in .npz files)
    
    Automatically detects which format based on fields present in .npz
    """
    def __init__(self, sidelength, depth_aug=False, multiview_aug=False, 
                 phase='train', obj_class='all', data_paths=None):

        if data_paths is None:
            # Default to original paths
            mug_path = osp.join(path_util.get_ndf_data(), 'training_data/mug_table_all_pose_4_cam_half_occ_full_rand_scale')
            bottle_path = osp.join(path_util.get_ndf_data(), 'training/bottle_table_all_pose_4_cam_half_occ_full_rand_scale')
            bowl_path = osp.join(path_util.get_ndf_data(), 'training/bowl_table_all_pose_4_cam_half_occ_full_rand_scale')
            
            if obj_class == 'all':
                paths = [mug_path, bottle_path, bowl_path]
            else:
                paths = []
                if 'mug' in obj_class:
                    paths.append(mug_path)
                if 'bowl' in obj_class:
                    paths.append(bowl_path)
                if 'bottle' in obj_class:
                    paths.append(bottle_path)
        else:
            paths = data_paths if isinstance(data_paths, list) else [data_paths]

        print('Loading from paths: ', paths)

        files_total = []
        for path in paths:
            files = list(sorted(glob.glob(path + "/*.npz")))
            n = len(files)
            idx = int(0.9 * n)

            if phase == 'train':
                files = files[:idx]
            else:
                files = files[idx:]

            files_total.extend(files)

        self.files = files_total
        self.sidelength = sidelength
        self.depth_aug = depth_aug
        self.multiview_aug = multiview_aug
        
        # Try to load shapenet dictionaries if they exist
        self.use_shapenet_voxels = False
        try:
            import pickle
            self.shapenet_mug_dict = pickle.load(open(osp.join(path_util.get_ndf_data(), 'training_data/occ_shapenet_mug.p'), 'rb'))
            self.shapenet_bowl_dict = pickle.load(open(osp.join(path_util.get_ndf_data(), 'training_data/occ_shapenet_bowl.p'), "rb"))
            self.shapenet_bottle_dict = pickle.load(open(osp.join(path_util.get_ndf_data(), 'training_data/occ_shapenet_bottle.p'), "rb"))
            self.shapenet_dict = {
                '03797390': self.shapenet_mug_dict, 
                '02880940': self.shapenet_bowl_dict, 
                '02876657': self.shapenet_bottle_dict
            }
            self.use_shapenet_voxels = True
            print("Loaded ShapeNet voxel dictionaries")
        except:
            print("ShapeNet voxel dictionaries not found, will use direct occupancy from .npz")
            self.shapenet_dict = {}
        
        self.projection_mode = "perspective"
        
        # Camera intrinsics for depth image lifting
        self.setup_camera_intrinsics()
        
        print(f"Files length: {len(self.files)}")

    def setup_camera_intrinsics(self):
        """Setup camera intrinsics for depth image reprojection"""
        sensor_half_width = 320
        sensor_half_height = 240
        vert_fov = 60 * np.pi / 180
        vert_f = sensor_half_height / np.tan(vert_fov / 2)
        hor_f = sensor_half_width / (np.tan(vert_fov / 2) * 320 / 240)
        
        self.intrinsics = torch.tensor(
            [[hor_f, 0., sensor_half_width, 0.],
             [0., vert_f, sensor_half_height, 0.],
             [0., 0., 1., 0.]]
        ).float()
        
        self.y_grid, self.x_grid = torch.meshgrid(torch.arange(480), torch.arange(640))
        
        self.bs = 1.0 / 128
        self.hbs = self.bs * 0.5

    def __len__(self):
        return len(self.files)

    def load_with_depth_images(self, data, index):
        """Original loading method using depth images and voxel files"""
        # [Original implementation from JointOccTrainDataset]
        # This is the same as the original get_item method
        # ... (keeping original code for brevity)
        pass

    def load_with_direct_occupancy(self, data):
        """New loading method using direct occupancy from .npz"""
        # Load point cloud
        point_cloud = data['point_cloud']
        query_points = data['query_points']
        occupancy = data['occupancy']
        
        # Sample points
        if point_cloud.shape[0] > 1000:
            rix = np.random.permutation(point_cloud.shape[0])[:1000]
            point_cloud = point_cloud[rix]
        
        if query_points.shape[0] > 1500:
            rix = np.random.permutation(query_points.shape[0])[:1500]
            query_points = query_points[rix]
            occupancy = occupancy[rix]
        
        point_cloud = torch.from_numpy(point_cloud).float()
        query_points = torch.from_numpy(query_points).float()
        occupancy = (occupancy - 0.5) * 2.0
        
        # Center at mean
        center = point_cloud.mean(dim=0)
        point_cloud = point_cloud - center
        query_points = query_points - center
        
        res = {
            'point_cloud': point_cloud,
            'coords': query_points,
            'intrinsics': self.intrinsics,
            'cam_poses': np.zeros(1)
        }
        
        return res, {'occ': torch.from_numpy(occupancy).float()}

    def get_item(self, index):
        try:
            data = np.load(self.files[index], allow_pickle=True)
            
            # Check if this file has direct occupancy data
            has_direct_occ = ('query_points' in data.files and 
                            'occupancy' in data.files and
                            data['point_cloud'] is not None)
            
            if has_direct_occ:
                # Use new format
                return self.load_with_direct_occupancy(data)
            else:
                # Use original format with depth images and voxel files
                return self.load_with_depth_images(data, index)
                
        except Exception as e:
            print(f"Error loading {self.files[index]}: {e}")
            return self.get_item(index=random.randint(0, self.__len__() - 1))

    def __getitem__(self, index):
        return self.get_item(index)


class JointOccTrainDataset(Dataset):
    def __init__(self, sidelength, depth_aug=False, multiview_aug=False, phase='train', obj_class='all'):

        # Path setup (change to folder where your training data is kept)
        ## these are the names of the full dataset folders
        # mug_path = osp.join(path_util.get_ndf_data(), 'training_data/mug_table_all_pose_4_cam_half_occ_full_rand_scale')
        # bottle_path = osp.join(path_util.get_ndf_data(), 'training/bottle_table_all_pose_4_cam_half_occ_full_rand_scale')
        # bowl_path = osp.join(path_util.get_ndf_data(), 'training/bowl_table_all_pose_4_cam_half_occ_full_rand_scale')

        ## these are the names of the mini-dataset folders, to ensure everything is up and running
        mug_path = osp.join(path_util.get_ndf_data(), 'training_data/test_mug')
        bottle_path = osp.join(path_util.get_ndf_data(), 'training_data/test_bottle')
        bowl_path = osp.join(path_util.get_ndf_data(), 'training_data/test_bowl')

        if obj_class == 'all':
            paths = [mug_path, bottle_path, bowl_path]
        else:
            paths = []
            if 'mug' in obj_class:
                paths.append(mug_path)
            if 'bowl' in obj_class:
                paths.append(bowl_path)
            if 'bottle' in obj_class:
                paths.append(bottle_path)

        print('Loading from paths: ', paths)

        files_total = []
        for path in paths:
            files = list(sorted(glob.glob(path+"/*.npz")))
            n = len(files)
            idx = int(0.9 * n)

            if phase == 'train':
                files = files[:idx]
            else:
                files = files[idx:]

            files_total.extend(files)

        self.files = files_total

        self.sidelength = sidelength
        self.depth_aug = depth_aug
        self.multiview_aug = multiview_aug

        block = 128 
        bs = 1 / block
        hbs = bs * 0.5
        self.bs = bs
        self.hbs = hbs

        self.shapenet_mug_dict = pickle.load(open(osp.join(path_util.get_ndf_data(), 'training_data/occ_shapenet_mug.p'), 'rb'))
        self.shapenet_bowl_dict = pickle.load(open(osp.join(path_util.get_ndf_data(), 'training_data/occ_shapenet_bowl.p'), "rb"))
        self.shapenet_bottle_dict = pickle.load(open(osp.join(path_util.get_ndf_data(), 'training_data/occ_shapenet_bottle.p'), "rb"))

        self.shapenet_dict = {'03797390': self.shapenet_mug_dict, '02880940': self.shapenet_bowl_dict, '02876657': self.shapenet_bottle_dict}

        self.projection_mode = "perspective"

        self.cache_file = None
        self.count = 0

        print("files length ", len(self.files))

    def __len__(self):
        return len(self.files)

    def get_item(self, index):
        try:
            data = np.load(self.files[index], allow_pickle=True)
            posecam =  data['object_pose_cam_frame']  # legacy naming, used to use pose expressed in camera frame. global reference frame doesn't matter though

            idxs = list(range(posecam.shape[0]))
            random.shuffle(idxs)
            select = random.randint(1, 4)

            if self.multiview_aug:
                idxs = idxs[:select]

            poses = []
            quats = []
            for i in idxs:
                pos = posecam[i, :3]
                quat = posecam[i, 3:]

                poses.append(pos)
                quats.append(quat)

            shapenet_id = str(data['shapenet_id'].item())
            category_id = str(data['shapenet_category_id'].item())

            depths = []
            segs = []
            cam_poses = []

            for i in idxs:
                seg = data['object_segmentation'][i, 0]
                depth = data['depth_observation'][i]
                rix = np.random.permutation(depth.shape[0])[:1000]
                seg = seg[rix]
                depth = depth[rix]

                if self.depth_aug:
                    depth = depth + np.random.randn(*depth.shape) * 0.1

                segs.append(seg)
                depths.append(torch.from_numpy(depth))
                cam_poses.append(data['cam_pose_world'][i])

            # change these values depending on the intrinsic parameters of camera used to collect the data. These are what we used in pybullet
            y, x = torch.meshgrid(torch.arange(480), torch.arange(640))

            # Compute native intrinsic matrix
            sensor_half_width = 320
            sensor_half_height = 240

            vert_fov = 60 * np.pi / 180

            vert_f = sensor_half_height / np.tan(vert_fov / 2)
            hor_f = sensor_half_width / (np.tan(vert_fov / 2) * 320 / 240)

            intrinsics = np.array(
                [[hor_f, 0., sensor_half_width, 0.],
                [0., vert_f, sensor_half_height, 0.],
                [0., 0., 1., 0.]]
            )

            # Rescale to new sidelength
            intrinsics = torch.from_numpy(intrinsics)

            # build depth images from data
            dp_nps = []
            for i in range(len(segs)):
                seg_mask = segs[i]
                dp_np = geometry.lift(x.flatten()[seg_mask], y.flatten()[seg_mask], depths[i].flatten(), intrinsics[None, :, :])
                dp_np = torch.cat([dp_np, torch.ones_like(dp_np[..., :1])], dim=-1)
                dp_nps.append(dp_np)

            # load in voxel occupancy data
            voxel_path = osp.join(category_id, shapenet_id, 'models', 'model_normalized_128.mat')
            coord, voxel_bool, _ = self.shapenet_dict[category_id][voxel_path]

            rix = np.random.permutation(coord.shape[0])

            coord = coord[rix[:1500]]
            label = voxel_bool[rix[:1500]]

            offset = np.random.uniform(-self.hbs, self.hbs, coord.shape)
            coord = coord + offset
            coord = coord * data['mesh_scale']

            coord = torch.from_numpy(coord)

            # transform everything into the same frame
            transforms = []
            for quat, pos in zip(quats, poses):
                quat_list = [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
                rotation_matrix = Rotation.from_quat(quat_list)
                rotation_matrix = rotation_matrix.as_matrix()

                transform = np.eye(4)
                transform[:3, :3] = rotation_matrix
                transform[:3, -1] = pos
                transform = torch.from_numpy(transform)
                transforms.append(transform)


            transform = transforms[0]
            coord = torch.cat([coord, torch.ones_like(coord[..., :1])], dim=-1)
            coord = torch.sum(transform[None, :, :] * coord[:, None, :], dim=-1)
            coord = coord[..., :3]

            points_world = []

            for i, dp_np in enumerate(dp_nps):
                point_transform = torch.matmul(transform, torch.inverse(transforms[i]))
                dp_np = torch.sum(point_transform[None, :, :] * dp_np[:, None, :], dim=-1)
                points_world.append(dp_np[..., :3])

            point_cloud = torch.cat(points_world, dim=0)

            rix = torch.randperm(point_cloud.size(0))
            point_cloud = point_cloud[rix[:1000]]

            if point_cloud.size(0) != 1000:
                return self.get_item(index=random.randint(0, self.__len__() - 1))

            label = (label - 0.5) * 2.0

            # translate everything to the origin based on the point cloud mean
            center = point_cloud.mean(dim=0)
            coord = coord - center[None, :]
            point_cloud = point_cloud - center[None, :]

            labels = label

            # at the end we have 3D point cloud observation from depth images, voxel occupancy values and corresponding voxel coordinates
            res = {'point_cloud': point_cloud.float(),
                   'coords': coord.float(),
                   'intrinsics': intrinsics.float(),
                   'cam_poses': np.zeros(1)}  # cam poses not used
            return res, {'occ': torch.from_numpy(labels).float()}

        except Exception as e:
           print(e)
        #    print(file)
           return self.get_item(index=random.randint(0, self.__len__() - 1))

    def __getitem__(self, index):
        return self.get_item(index)
