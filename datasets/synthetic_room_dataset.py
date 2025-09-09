"""
Junjie Wang (Junjie.wang@umu.se)
"""

import os
import logging
from glob import glob
import numpy as np
import torch
import random
from plyfile import PlyData
import open3d.core as o3c 
from torch.utils.data import Dataset
from collections.abc import Mapping, Sequence
from torch.utils.data.dataloader import default_collate
from datasets.data_utils.transform import Compose, TRANSFORMS

logger = logging.getLogger(__name__)


class SyntheticRoomDataset(Dataset):
    def __init__(self, dataset_folder, voxel_size, block_resolution, scale, transforms=None, split="train"):
        super().__init__()
        
        self.dataset_folder = dataset_folder
        self.block_size = voxel_size * block_resolution
        self.block_resolution = block_resolution
        self.scale = scale
        self.transform = Compose(transforms)
        
        categories = os.listdir(dataset_folder)
        categories = [c for c in categories
                          if os.path.isdir(os.path.join(dataset_folder, c))]
        
        assert split in ["train", "val", "test"]
        
        self.models = []
        for c_idx, c in enumerate(categories):
            subpath = os.path.join(dataset_folder, c)
            if not os.path.isdir(subpath):
                logger.warning('Category %s does not exist in dataset.' % c)

            split_file = os.path.join(subpath, split + '.lst')
            with open(split_file, 'r') as f:
                models_c = f.read().split('\n')
            
            if '' in models_c:
                models_c.remove('')

            self.models += [
                {'category': c, 'model': m}
                for m in models_c
            ]
        
        # 
                
    def __len__(self):
        return len(self.models)
    
    def __load_file(self, path):
        points_dict = np.load(path)
        points = points_dict['points']
        semantics = points_dict['semantics']
        return points, semantics
    
    @staticmethod
    def collate_fn(batch):
        """
        collate function for point cloud which support dict and list,
        'coord' is necessary to determine 'offset'
        """
        if not isinstance(batch, Sequence):
            raise TypeError(f"{batch.dtype} is not supported.")

        if isinstance(batch[0], torch.Tensor):
            return torch.cat(list(batch))
        elif isinstance(batch[0], str):
            # str is also a kind of Sequence, judgement should before Sequence
            return list(batch)
        elif isinstance(batch[0], Sequence):
            for data in batch:
                data.append(torch.tensor([data[0].shape[0]]))
            batch = [SyntheticRoomDataset.collate_fn(samples) for samples in zip(*batch)]
            batch[-1] = torch.cumsum(batch[-1], dim=0).int()
            return batch
        elif isinstance(batch[0], Mapping):

            batch_expanded = {}
            for key in batch[0]:
                if "sparse_shape" in key:
                    batch_expanded[key] = batch[0][key]  # sparse_shape is not collated, just take the first one
                    continue
                
                if "offset" not in key:
                    # For non-offset keys, apply collate_fn directly
                    collated_values = SyntheticRoomDataset.collate_fn([d[key] for d in batch])
                    batch_expanded[key] = collated_values
                else:
                    # For offset keys, perform special processing:
                    # 1. Get diff of each offset tensor with prepended 0
                    diff_list = []
                    for d in batch:
                        diff = d[key].diff(prepend=torch.tensor([0]))
                        diff_list.append(diff)
                    
                    # 2. Collate these diffs
                    collated_diffs = SyntheticRoomDataset.collate_fn(diff_list)
                    
                    # 3. Apply cumulative sum
                    cumsum_result = torch.cumsum(collated_diffs, dim=0)
                    
                    batch_expanded[key] = cumsum_result
            return batch_expanded
    
        else:
            return default_collate(batch)

    def __getitem__(self, idx):
        path = os.path.join(
            self.dataset_folder,
            self.models[idx]['category'],
            self.models[idx]['model']
        )
        
        # Input files
        point_cloud_paths = glob(os.path.join(path, "pointcloud", "*.npz"))
        
        # selected_path = random.choice(point_cloud_paths)
        # pointcloud_dict = np.load(selected_path)
        # points = pointcloud_dict['points'].astype(np.float32)  # input point range （-0.5, 0.5）
        
        # 读所有的
        
        points_l = []
        for selected_path in point_cloud_paths:
            pointcloud_dict = np.load(selected_path)
            points = pointcloud_dict['points'].astype(np.float32)  # input point range （-0.5, 0.5）
            points_l.append(points)
        points = np.concatenate(points_l, axis=0)

        # points = (points + 0.5) * self.scale  # rescale to (0, scale)
        # normals = pointcloud_dict['normals'].astype(np.float32) # not used by now
        
        # Ground truth files
        gt_file_path = path + "_voxel_512_res_16.npz"
        hashmap = o3c.HashMap.load(gt_file_path)
    
        block_coords = hashmap.key_tensor().numpy() # N, 3 
        # block_values = hashmap.value_tensor(0).numpy() # N, 16, 16, 16
        semantics = hashmap.value_tensor(1).numpy() # N, 16, 16, 16
        
        # -2 empty -1 wall, 0~6,  --> 0 empty_classes, 1 wall; 2 '04256520', 3 '03636649', 4 '03001627', 5 '04379243', 6 '02933112'
        semantics += 2
        
        # convert block coords to real coords
        block_mins = block_coords * self.block_size  # Shape: (B, 3)
        
        coords = np.linspace(0, self.block_size, self.block_resolution, endpoint=False)
        x_rel, y_rel, z_rel = np.meshgrid(coords, coords, coords, indexing='ij')
        relative_points = np.stack([x_rel, y_rel, z_rel], axis=-1).reshape(-1, 3)  # (R³, 3) where R=block_resolution
        
        sample_points = block_mins[:, np.newaxis, :] + relative_points[np.newaxis, :, :]  # (B, R³, 3)  # range (0, 512)
        sample_points = sample_points.reshape(-1, 3) # (B*R³, 3)
        semantics = semantics.reshape(-1).astype(np.longlong)  #    N, 16, 16, 16 -> N * 16 * 16 * 16
        
        
        data_dict = dict(
            coord = points, # (N, 3) input point cloud
            name = self.models[idx]['category'] + self.models[idx]['model'],
            gt_grid_coord = block_coords,
            sample_points = sample_points / self.scale - 0.5, # (S, 3)
            semantics = semantics, # (S, 1)
        )
        data_dict = self.transform(data_dict)    
        data_dict['sample_points'] = (data_dict['sample_points'] + 0.5) * self.scale
        return data_dict


def build_synthetic_room(args):
    return SyntheticRoomDataset(args.root_path, args.voxel_size, args.block_resolution, args.scale, args.transforms, args.split)
    
    
if __name__ == "__main__":
    
    data_root_path = "/data/datasets/synthetic_room_dataset_with_meshes"

    transforms = [
            dict(type="SubsamplePoints", num_points=1000000, keys=["sample_points", "semantics"]), # 先采样，减少后续增广的计算量
            # dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0., 0., 0.], p=0.5),   # 随机旋转可能造成点超过范围 
            # dict(type="RandomScale", scale=[0.9, 1.0]),
            # dict(type="RandomFlip", p=0.5),
            # dict(type="RandomJitter", sigma=10, clip=20),  # 这个就是加噪音, 
            dict(type="FilterPointCloud", points_range=[-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]), # 过滤掉范围外的点
            dict(type="SubsamplePoints", num_points=10000, keys=["coord"]), #必须要先 filter 再 subsample
            dict(
                type="GridSample",
                grid_size=1/32,
                points_range=[-0.5, -0.5, -0.5, 0.5, 0.5, 0.5],
            ),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "gt_grid_coord", "sample_points", "semantics"),
                feat_keys=("coord",),
                offset_keys_dict={
                    "offset": "coord",
                    "offset_grid": "grid_coord",
                    "offset_gt_grid": "gt_grid_coord",
                    "offset_sampling": "sample_points",
                },
            ),
        ]
    
    dataset_train = SyntheticRoomDataset(data_root_path, voxel_size=1, block_resolution=16, scale=512, transforms=transforms, split="train")
    
    from tqdm import tqdm
    from torch.utils.data import DataLoader
    
    data_loader_train = DataLoader(dataset_train, batch_size=4,
                                   collate_fn=dataset_train.collate_fn,
                                   num_workers=2)
    
    max_semantic = 0
    for data in tqdm(data_loader_train):
        
        pass
    print("max_semantic: {}".format(max_semantic))
       