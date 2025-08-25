
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from models.ptv3 import PointTransformerV3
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
        
        self.N_points = args.N_points  # 每个位置预测几个高斯点
        self.embeds_dims = args.embed_dims
        self.N_classes = args.N_classes
        
        self.mask_token = nn.Embedding(1, args.embed_dims)  # Mask token for padding  

        # gaussian parameters
        self.gaussian_location = nn.Linear(args.embed_dims, 3)  # xyz
        self.gaussian_pred = nn.Linear(args.embed_dims, 7 + args.N_classes)  # scaling, rotation. n_classes
        
        self.register_buffer('_opacity', torch.ones((args.N_points, 1)))
        
        self.pe_layer = PositionEmbeddingSine(args.embed_dims // 3, normalize=True)
        
        encoder_layer = TransformerEncoderLayer(
            args.embed_dims, args.nheads, args.dim_feedforward, args.dropout, args.activation, args.normalize_before
        )
        
        encoder_norm = nn.LayerNorm(args.embed_dims)
        self.encoder = TransformerEncoder(
            encoder_layer,
            args.num_encoder_layers,
            encoder_norm,
        )
        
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
            if 'gaussian_location' in name:
                nn.init.constant_(p, 0.)
            else:
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
    @staticmethod
    def pad_feat_by_batch(feat: Tensor, batch: Tensor, pos_embed: Tensor = None, max_points: int = None):
        """
        Args:
            feat: Feature matrix [N, C]
            batch: Batch indices [N], values start from 0
            max_points: Maximum points per batch (if None, will be auto-computed)
            pos_embed: Optional position embeddings [N, D] (will be padded same as feat if provided)
        Returns:
            padded_feat: Padded feature tensor [B, T, C] (B=total batches, T=max_points)
            mask: Padding mask [B, T], 1 indicates valid points, 0 indicates padding
            padded_pos: Padded position embeddings [B, T, D] (only returned if pos_embed is provided)
        """
        # Get total number of batches
        batch_size = batch.max().item() + 1
        
        # Split features by batch
        feat_list = []
        pos_list = [] if pos_embed is not None else None
        counts = []
        for i in range(batch_size):
            mask = (batch == i)
            feat_i = feat[mask]  # [num_points_i, C]
            feat_list.append(feat_i)
            if pos_embed is not None:
                pos_list.append(pos_embed[mask])  # [num_points_i, D]
            counts.append(feat_i.shape[0])
        
        # Determine maximum points
        max_points = max(counts) if max_points is None else max_points
        
        # Initialize outputs
        padded_feat = torch.zeros(batch_size, max_points, feat.shape[-1], 
                                dtype=feat.dtype, device=feat.device)
        mask = torch.zeros(batch_size, max_points, dtype=torch.bool, device=feat.device)
        
        if pos_embed is not None:
            padded_pos = torch.zeros(batch_size, max_points, pos_embed.shape[-1],
                                dtype=pos_embed.dtype, device=pos_embed.device)
        
        # Fill data
        for i, cnt in enumerate(counts):
            padded_feat[i, :cnt] = feat_list[i]
            mask[i, :cnt] = True
            if pos_embed is not None:
                padded_pos[i, :cnt] = pos_list[i]
        
        mask = ~mask  # True value indicates that the corresponding key value will be ignored; 导致 muti-head attention出现 NaN原因
        
        if pos_embed is not None:
            return padded_feat, mask, padded_pos
        
        return padded_feat, mask 
    
    def render_gaussian(self, gaussian_location, gaussian_params, points, reference_points):
        """
        Render Gaussian primitives based on the predicted parameters.
        Args:
            gaussian_params: Tensor of shape [B, T, 3 + 3 + 4 + N_classes]
            points: Tensor of shape [B, T, 3] representing point coordinates
        Returns:
            Rendered output (e.g., point cloud or image)
        """
        # Extract parameters
        xyz = gaussian_location
        scaling = gaussian_params[..., 0:3]  # Scaling factors
        rotation = gaussian_params[..., 3:7]  # Assuming quaternion representation
        features_dc = gaussian_params[..., 7:]  # Class probabilities or labels
        
        # 直接暴力的feed-forward Gaussian问题，怎么初始化； todo: 这里是否要做范围限制; 
        # range limitation
        xyz = xyz + reference_points  # todo: 如何全局, 用不用tanh, tanh会造成不线性
        scaling = torch.exp(scaling)
        rotation = torch.nn.functional.normalize(rotation, dim=-1)  # Normalize quaternion
        
        xys, depths, radii, conics, num_tiles_hit = project_gaussians(xyz, scaling, 1, 
                                                                        rotation, self.H, self.W, self.L,
                                                                                            self.tile_bounds)
        return rasterize_gaussians_sum(points, xys, depths, radii, conics, num_tiles_hit, 
                                        features_dc, 
                                       self._opacity, 
                                       self.H, self.W, self.L,
                                       self.BLOCK_W, self.BLOCK_H, self.BLOCK_L,
                                       self.lidar_mins 
                                       )
    
    def pad_with_mask(self, sparse_feat, mask_token):
        output_shape = [sparse_feat.batch_size] + list(
            sparse_feat.spatial_shape) + [sparse_feat.features.shape[1]]
        
        ret = mask_token.view(1, 1, 1, 1, -1).repeat(*output_shape[:-1], 1)  # [1, 1, 1, 1, embed_dim]
        flatted_indices = sparse_feat.indices  # [N, ndim]
        ndim = sparse_feat.indices.shape[-1] # 4
        slices = [flatted_indices[:, i] for i in range(ndim)]
        slices += [Ellipsis]
        ret[slices] = sparse_feat.features
        return ret.permute(0, 4, 1, 2, 3)
    
    @staticmethod
    def get_reference_points(X, Y, Z, bs=1, device='cuda', dtype=torch.float):
        
        ref_x, ref_y, ref_z = torch.meshgrid(
            torch.linspace(0.5, X - 0.5, X, dtype=dtype, device=device),
            torch.linspace(0.5, Y - 0.5, Y, dtype=dtype, device=device),
            torch.linspace(0.5, Z - 0.5, Z, dtype=dtype, device=device),
            indexing='ij' 
        )
        
        # range [0, 1]
        ref_x = ref_x.reshape(-1)[None] / X
        ref_y = ref_y.reshape(-1)[None] / Y
        ref_z = ref_z.reshape(-1)[None] / Z
        
        ref_3d = torch.stack((ref_x, ref_y, ref_z), -1)
        
        ref_3d = ref_3d *2 - 1  # scale to [-1, 1]
        ref_3d = ref_3d.repeat(bs, 1, 1)
        
        return ref_3d
    
    def forward(self, input_dict):
        point = self.backbone(input_dict)
        
        # convert points feature to dense feature map, padding with learned tokens/zeros
        # dense_feature = point.sparse_conv_feat.dense()
        dense_feature = self.pad_with_mask(point.sparse_conv_feat, self.mask_token.weight) # B, C, H, W, L
        pos_embed = self.pe_layer(dense_feature) 
        
        Bs, _, H, W, L = dense_feature.shape
        dense_feature = dense_feature.view(Bs, self.embeds_dims, -1).permute(2, 0, 1)  # [T, B, C]
        pos_embed = pos_embed.view(Bs, self.embeds_dims, -1).permute(2, 0, 1)  # [T, B, C]
        hs = self.encoder(dense_feature, pos = pos_embed)
        
        gaussian_location = self.gaussian_location(hs).permute(1, 0, 2)  # [T, B, 3] -> [B, T, 3]
        gaussian_premitives =  self.gaussian_pred(hs).permute(1, 0, 2) #  [T, B, C] -> [B, T, C]
       
        reference_points = self.get_reference_points(H, W, L, 
                                                         bs=gaussian_premitives.shape[0], 
                                                         device=gaussian_premitives.device, dtype=gaussian_premitives.dtype)
        # rendering, not support batch yet
        sampling_offset = input_dict['offset_sampling'] # [B]
        sampling_offset = torch.cat([torch.tensor([0], device=sampling_offset.device), sampling_offset]) # [B+1]
        
        rendering_outs = []
        for i in range(gaussian_premitives.shape[0]):
            start = sampling_offset[i]
            end = sampling_offset[i+1]  
            rendering_out = self.render_gaussian(gaussian_location[i], gaussian_premitives[i], input_dict['sample_points'][start:end], reference_points[i]) # [N_sampling_points, N_classes]
            rendering_outs.append(rendering_out)
        # rendering_outs = torch.stack(rendering_outs, dim=0) # [B, N_sampling_points, N_classes] #
        rendering_outs = torch.vstack(rendering_outs).unsqueeze(0) # N_sampling_points, N_classes # 采样点可能不一致
        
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