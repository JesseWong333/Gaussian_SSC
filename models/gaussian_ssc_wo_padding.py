
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch import Tensor
from models.pointnet import LocalPoolPointnet
from models.modules.encoder import Encoder
from models.transformer import TransformerEncoder, TransformerEncoderLayer
from models.position_encoding import PositionEmbeddingSine
from models.modules import sparse as sp
from gsplat.project_gaussians import project_gaussians
from gsplat.rasterize_sum import rasterize_gaussians_sum

# for debug
from types import SimpleNamespace

# 两个选择
# 先做一个 SSC 版本， 需要吗 
# 定位Pasco: models -> transformer -> transformer_predictor_v2
# 定位maskformer: mask_former -> modeling -> transformer -> transformer.py

@torch.inference_mode()
def offset2bincount(offset):
    return torch.diff(
        offset, prepend=torch.tensor([0], device=offset.device, dtype=torch.long)
    )


@torch.inference_mode()
def offset2batch(offset):
    bincount = offset2bincount(offset)
    return torch.arange(
        len(bincount), device=offset.device, dtype=torch.long
    ).repeat_interleave(bincount)
    
class GaussianSSC(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.local_pc_encoder = LocalPoolPointnet(**args.local_pc_encoder.__dict__)
        self.backbone = Encoder(**args.backbone.__dict__)
        
        self.resolution = args.resolution
        
        self.Num_points_per_block = args.Num_points_per_block
        self.embeds_dims = args.embed_dims
        self.N_classes = args.N_classes
        
        # gaussian parameters
        # self.gaussian_location = nn.Linear(args.embed_dims, 3 * self.Num_points_per_block)  # xyz
        # self.gaussian_pred = nn.Linear(args.embed_dims, (7 + args.N_classes) * self.Num_points_per_block)  # scaling, rotation. n_classes
        self.gaussian_pred = sp.SparseLinear(args.embed_dims, (3 + 7 + args.N_classes) * self.Num_points_per_block )
        
        # rendering parameters
        self.H, self.W, self.L = args.H, args.W, args.L # # Note, here H, W, L are the dimension of x, y, z
        self.BLOCK_W, self.BLOCK_H, self.BLOCK_L = args.BLOCK_W, args.BLOCK_H, args.BLOCK_L
        
        self.tile_bounds = (
            (self.H + self.BLOCK_H - 1) // self.BLOCK_H,
            (self.W + self.BLOCK_W - 1) // self.BLOCK_W,
            (self.L + self.BLOCK_L - 1) // self.BLOCK_L,
        )
        self.lidar_mins = args.lidar_mins
        
        self._reset_parameters()

    def _reset_parameters(self):
        for name, p in self.named_parameters():
            # if 'gaussian_location' in name:
            #     nn.init.normal_(p, std=0.01)
            # if 'gaussian_pred' in name:
            #     nn.init.normal_(p, std=0.01)
            if 'gaussian' in name:
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
    
    def get_global_xyz(self, xyz, block_coords):
        num_blocks = block_coords.shape[0]
        relative_xyx = 0.5 * torch.tanh(xyz) + 0.5  # (-1, 1)  -> (0, 1) (num_blocks, num_points_per_block, 3)
        global_xyx  = (block_coords[:, None, :] + relative_xyx) * self.BLOCK_H  # 坐标转换到全局坐标系
        global_xyx = global_xyx / torch.tensor([self.H, self.W, self.L], device=global_xyx.device) # 归一化到 (0, 1)
        global_xyx = 2* global_xyx - 1  # 转换到 (-1, 1)
        return global_xyx.view(num_blocks * self.Num_points_per_block, 3)  # (num_blocks * num_points_per_block, 3)
    
    def render_gaussian(self, gaussian_params, points, block_coords):
        # Extract parameters
        # gaussian_params: num_blocks, self.Num_points_per_block  * (3  + 7 + args.N_classes)
        num_blocks = block_coords.shape[0]
        gaussian_params = gaussian_params.view(num_blocks, self.Num_points_per_block, -1)
        xyz = gaussian_params[..., 0:3] # (num_blocks, num_points_per_block, 3)
        
        gaussian_params = gaussian_params[..., 3:].view(num_blocks*self.Num_points_per_block, 7 + self.N_classes)  # (num_blocks*num_points_per_block, 7 + N_classes)
        scaling = gaussian_params[..., 0:3]  # Scaling factors
        rotation = gaussian_params[..., 3:7]  # Assuming quaternion representation
        features_dc = gaussian_params[..., 7:]  # Class probabilities or labels
        
        # range limitation
        xyz = self.get_global_xyz(xyz, block_coords)
        
        scaling = torch.sigmoid(scaling) * self.BLOCK_H
        rotation = torch.nn.functional.normalize(rotation, dim=-1)  # Normalize quaternion
        # self.register_buffer('_opacity', torch.ones((args.N_points, 1)))
        opacity = torch.ones((num_blocks * self.Num_points_per_block, 1)).to(xyz.device)
        xys, depths, radii, conics, num_tiles_hit = project_gaussians(xyz, scaling, 1, 
                                                                        rotation, self.H, self.W, self.L,
                                                                                            self.tile_bounds)
        
        return rasterize_gaussians_sum(points, xys, depths, radii, conics, num_tiles_hit, 
                                        features_dc, 
                                       opacity, 
                                       self.H, self.W, self.L,
                                       self.BLOCK_W, self.BLOCK_H, self.BLOCK_L,
                                       self.lidar_mins 
                                       )
    
    def forward(self, input_dict):
        batch_size = input_dict['offset_grid'].shape[0]
        grid_batch_indices = offset2batch(input_dict['offset_grid'])
        grid_coord_w_offset = torch.concatenate( (grid_batch_indices.unsqueeze(1), input_dict['grid_coord']), dim=1).int()
        
        points = input_dict['coord'] # N*3
        point_length = offset2bincount(input_dict['offset'])
        
        assert torch.unique(point_length).size(0) == 1, "Not all values in point_length are equal"
        points = points.reshape(batch_size, -1, 3)
        
        sparse_pc_features = self.local_pc_encoder(points, grid_coord_w_offset, res=self.resolution, bbox_size=(-0.5, 0.5)) # 如果给的offset_gt_grid比offset_grid更多，特征补 0 了
        sparse_tensor = sp.SparseTensor(sparse_pc_features, grid_coord_w_offset) 
        with torch.cuda.amp.autocast(dtype=torch.float16):
            feat = self.backbone(sparse_tensor)
        
        gaussian_premitives =  self.gaussian_pred(feat) #  N * C
        
        gaussian_premitives_list = []
        coord_list = []
        for i in range(batch_size):
            mask = torch.nonzero(gaussian_premitives.coords[:, 0] == i).squeeze(-1)
            gaussian_premitives_list.append(gaussian_premitives.feats[mask])
            coord_list.append(gaussian_premitives.coords[mask][:, 1:])
  
        # rendering, not support batch yet
        sampling_list = []
        sampling_offset = input_dict['offset_sampling']
        sampling_batch_indices = offset2batch(sampling_offset)
        for i in range(batch_size):
            mask = (sampling_batch_indices == i)
            sampling_list.append(input_dict['sample_points'][mask])
        
        rendering_outs = []
        for i in range(batch_size): 
            rendering_out = self.render_gaussian(gaussian_premitives_list[i], sampling_list[i], coord_list[i]) # there is batch index in indice_list
            rendering_outs.append(rendering_out)
        # rendering_outs = torch.stack(rendering_outs, dim=0) # [B, N_sampling_points, N_classes] #
        rendering_outs = torch.vstack(rendering_outs).unsqueeze(0) # N_sampling_points, N_classes # 
        
        return rendering_outs.permute(0, 2, 1)  # [B, N_classes, N_sampling_points]
                

class SSCCriterion(nn.Module):
    """
    A wrapper for the SSC criterion.
    This is a placeholder class and should be implemented based on the specific requirements.
    """
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, preds, samples):
        # preds: [1, N_classes, N_sampling_points]
        # samples
        semantic = samples['semantics'].unsqueeze(0) # Flatten the targets to match the predictions
        return self.criterion(preds, semantic)

# 模型包含criteria
def build(args):
    return GaussianSSC(args), SSCCriterion(), None  # criteria and postprocessors are not defined in this example