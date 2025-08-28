
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from models.ptv3 import PointTransformerV3, offset2batch, batch2offset
from models.transformer import TransformerEncoder, TransformerEncoderLayer
from models.position_encoding import PositionEmbeddingSine
from gsplat.project_gaussians import project_gaussians
from gsplat.rasterize_sum import rasterize_gaussians_sum

# 两个选择
# 先做一个 SSC 版本， 需要吗 
# 定位Pasco: models -> transformer -> transformer_predictor_v2
# 定位maskformer: mask_former -> modeling -> transformer -> transformer.py

class GaussianSSC(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = PointTransformerV3(**args.backbone.__dict__)
        
        self.Num_points_per_block = args.Num_points_per_block
        self.embeds_dims = args.embed_dims
        self.N_classes = args.N_classes
        
        # gaussian parameters
        self.gaussian_location = nn.Linear(args.embed_dims, 3 * self.Num_points_per_block)  # xyz
        self.gaussian_pred = nn.Linear(args.embed_dims, (7 + args.N_classes) * self.Num_points_per_block)  # scaling, rotation. n_classes
        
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
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def get_global_xyz(self, xyz, block_coords):
        num_blocks = block_coords.shape[0]
        relative_xyx = 0.5 * torch.tanh(xyz) + 0.5  # (-1, 1)  -> (0, 1) (num_blocks, num_points_per_block, 3)
        global_xyx  = (block_coords[:, None, :] + relative_xyx) * self.BLOCK_H  # 坐标转换到全局坐标系
        global_xyx = global_xyx / torch.tensor([self.H, self.W, self.L], device=global_xyx.device) # 归一化到 (0, 1)
        global_xyx = 2* global_xyx - 1  # 转换到 (-1, 1)
        return global_xyx.view(num_blocks * self.Num_points_per_block, 3)  # (num_blocks * num_points_per_block, 3)
    
    def render_gaussian(self, gaussian_location, gaussian_params, points, block_coords):
        # Extract parameters
        num_blocks = block_coords.shape[0]
        xyz = gaussian_location.view(num_blocks, self.Num_points_per_block, 3)  # (num_blocks, num_points_per_block, 3)
        gaussian_params = gaussian_params.view(num_blocks*self.Num_points_per_block, 7 + self.N_classes)  # (num_blocks*num_points_per_block, 7 + N_classes)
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
        # if radii.float().max().item() <= 0:
        # print("num_tiles_hit_ave: {}".format(num_tiles_hit.float().mean().item()))
        # print("num_tiles_hit_max: {}".format(num_tiles_hit.float().max().item()))
        # print("radii_min: {}".format(radii.float().min().item()))
        # print("radii_ave: {}".format(radii.float().mean().item()))
        # print("radii_max: {}".format(radii.float().max().item()))
            # return None
        return rasterize_gaussians_sum(points, xys, depths, radii, conics, num_tiles_hit, 
                                        features_dc, 
                                       opacity, 
                                       self.H, self.W, self.L,
                                       self.BLOCK_W, self.BLOCK_H, self.BLOCK_L,
                                       self.lidar_mins 
                                       )
    
    def forward(self, input_dict):
        point = self.backbone(input_dict)
        feat = point.feat # N * C
        gaussian_location = self.gaussian_location(feat)  # N * C
        gaussian_premitives =  self.gaussian_pred(feat) #  N * C
        
        if gaussian_location.isnan().any() or gaussian_premitives.isnan().any():
            print("gaussian_location or gaussian_premitives has nan")
            SystemExit()
        
        batch_size = point.sparse_conv_feat.batch_size
        gaussian_location_list = []
        gaussian_premitives_list = []
        indice_list = []
        batch_indices = point.batch  # N
        for i in range(batch_size):
            mask = (batch_indices == i)
            gaussian_location_list.append(gaussian_location[mask])
            gaussian_premitives_list.append(gaussian_premitives[mask])
            indice_list.append(point.sparse_conv_feat.indices[mask])
  
        # rendering, not support batch yet
        sampling_list = []
        sampling_offset = input_dict['offset_sampling']
        sampling_batch_indices = offset2batch(sampling_offset)
        for i in range(batch_size):
            mask = (sampling_batch_indices == i)
            sampling_list.append(input_dict['sample_points'][mask])
        
        rendering_outs = []
        for i in range(batch_size): 
            rendering_out = self.render_gaussian(gaussian_location_list[i], gaussian_premitives_list[i], sampling_list[i], indice_list[i][:, 1:4]) # there is batch index in indice_list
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