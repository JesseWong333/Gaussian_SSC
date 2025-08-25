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
from torch.utils.data import Dataset
from collections.abc import Mapping, Sequence
from torch.utils.data.dataloader import default_collate
from datasets.data_utils.transform import Compose, TRANSFORMS

logger = logging.getLogger(__name__)


class SyntheticRoomDataset(Dataset):
    def __init__(self, dataset_folder, transforms=None, split="train", sample_points=True):
        super().__init__()
        
        self.dataset_folder = dataset_folder
        self.transform = Compose(transforms)
        self.sample_points = sample_points
        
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
        
        points_iou_paths = glob(os.path.join(path, "points_iou", "*.npz"))
        
        if self.sample_points:
            # randomly sample one point cloud
            selected_path = random.choice(points_iou_paths)
            points, semantics = self.__load_file(selected_path)
            
        else:
            points_l = []
            semantics_l = []
            for points_path in points_iou_paths:
                points, semantics = self.__load_file(points_path)
                points_l.append(points)
                semantics_l.append(semantics)
            
            points = np.concatenate(points_l, axis=0)
            semantics = np.concatenate(semantics_l, axis=0)
        
        # -1 wall; max_index, empty_classes  --> 0 empty_classes, 1 wall; 2 '04256520', 3 '03636649', 4 '03001627', 5 '04379243', 6 '02933112'
        semantics += 2
        empty_classes = semantics.max()
        semantics = np.where(semantics == empty_classes, 0, semantics)
        
        vertex_data = PlyData.read(os.path.join(path, "pointcloud0.ply")).elements[0].data
        lidar_input = np.column_stack((vertex_data['x'], vertex_data['y'], vertex_data['z']))  # around 7w
        
        data_dict = dict(
            coord = lidar_input / (1.1 + 10e-6) * self.global_scale, # (N, 3) # systhetic room has a default padding of 0.1
            name = self.models[idx]['category'] + self.models[idx]['model'],
            sample_points = points.astype(np.float32) / (1.1 + 10e-6) * self.global_scale, # (S, 3)
            semantics = semantics, # (S, 1)
        )
        data_dict = self.transform(data_dict)
        return data_dict


def build_synthetic_room(args):
    return SyntheticRoomDataset(args.root_path, args.transforms, args.split, args.global_scale, args.sample_points)
    
    
if __name__ == "__main__":
    
    data_root_path = "/data/datasets/conv_occupancy_data/synthetic_room_dataset"

    transforms = [
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),   # 随机旋转可能造成点超过范围 
            dict(type="RandomScale", scale=[0.9, 1.0]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(
                type="GridSample",
                grid_size=0.1,
                points_range=[-10, -10, -10, 10, 10, 10],
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
                return_displacement=False,
            ),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "sample_points", "semantics"),
                feat_keys=("coord",),
                offset_keys_dict={
                    "offset": "coord",
                    "offset_sampling": "sample_points",
                },
            ),
        ]
    
    dataset_train = SyntheticRoomDataset(data_root_path, transforms=transforms, split="train", sample_points=True)
    
    from tqdm import tqdm
    from torch.utils.data import DataLoader
    
    data_loader_train = DataLoader(dataset_train, batch_size=1,
                                   collate_fn=dataset_train.collate_fn,
                                   num_workers=2)
    
    max_semantic = 0
    for data in tqdm(data_loader_train):
        pass
    print("max_semantic: {}".format(max_semantic))
       