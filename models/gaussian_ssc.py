
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from models.ptv3 import PointTransformerV3
from models.transformer import TransformerDecoder, TransformerDecoderLayer
from models.position_encoding import PositionEmbeddingSineSparse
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
        
        self.N_points = args.N_points
        self.embeds_dims = args.embed_dims
        self.N_classes = args.N_classes
        
        self.query_embed = nn.Embedding(args.N_points,  args.embed_dims)
        self.query_feat = nn.Embedding(args.N_points,  args.embed_dims)
        # self.query_feat = torch.zeros(args['N_points'],  args['embed_dims'])  # using zero initialization
        
        self.pe_layer = PositionEmbeddingSineSparse(args.embed_dims // 3, normalize=True)
        
        decoder_layer = TransformerDecoderLayer(
            args.embed_dims, args.nheads, args.dim_feedforward, args.dropout, args.activation, args.normalize_before
        )
        
        decoder_norm = nn.LayerNorm(args.embed_dims)
        self.decoder = TransformerDecoder(
            decoder_layer,
            args.num_decoder_layers,
            decoder_norm,
            return_intermediate=args.return_intermediate,
        )
        
        # gaussian parameters
        self.gaussian_pred = nn.Linear(args.embed_dims, 10 + args.N_classes)  # xyz, scaling, rotation. n_classes
        self.register_buffer('_opacity', torch.ones((args.N_points, 1)))
        
        # rendering parameters
        self.H, self.W, self.L = args.H, args.W, args.L # # Note, here H, W, L are the dimension of x, y, z
        self.BLOCK_W, self.BLOCK_H, self.BLOCK_L = args.BLOCK_W, args.BLOCK_H, args.BLOCK_L
        
        self.tile_bounds = (
            (self.W + self.BLOCK_W - 1) // self.BLOCK_W,
            (self.H + self.BLOCK_H - 1) // self.BLOCK_H,
            (self.L + self.BLOCK_L - 1) // self.BLOCK_L,
        )
        self.lidar_mins = args.lidar_mins
        
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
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
    
    def render_gaussian(self, gaussian_params, points):
        """
        Render Gaussian primitives based on the predicted parameters.
        Args:
            gaussian_params: Tensor of shape [B, T, 3 + 3 + 4 + N_classes]
            points: Tensor of shape [B, T, 3] representing point coordinates
        Returns:
            Rendered output (e.g., point cloud or image)
        """
        # Extract parameters
        xyz = gaussian_params[..., :3]  # 这个位置一定要初始化好, tanh 后出现了 Nan
        scaling = gaussian_params[..., 3:6]
        rotation = gaussian_params[..., 6:10]  # Assuming quaternion representation
        features_dc = gaussian_params[..., 10:]  # Class probabilities or labels
        
        # 直接暴力的feed-forward Gaussian问题，怎么初始化； todo: 这里是否要做范围限制; 
        # range limitation
        xyz = torch.tanh(xyz)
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
        
        
      
    def forward(self, input_dict):
        point = self.backbone(input_dict)
        feat = point.feat # N * C
        batch = point.batch # N
        
        # padding mask
        pos_embed = self.pe_layer(point.grid_coord) # coord or grid_coord, [N, C]
        padded_feat, mask, pos_embed = self.pad_feat_by_batch(feat, batch, pos_embed) # padded_feat: [B, T, C], mask: [B, T] # mask是为 True的 mask 住
        padded_feat = padded_feat.permute(1, 0, 2) # [T, B, C]
        pos_embed = pos_embed.permute(1, 0, 2)
        
        bs = padded_feat.shape[1]
        query_feat = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)

        hs = self.decoder(
            query_feat, padded_feat, memory_key_padding_mask=mask, pos=pos_embed, query_pos=query_embed  
        ) # [n_layer, T, B, C] or [1, T, B, C] if return_intermediate is False
        
        n_layer = hs.shape[0]
        Bs = hs.shape[2]
        
        hs = hs.transpose(1, 2).view(-1, self.N_points, self.embeds_dims) # [n_layer*B, T, C]
        gaussian_premitives =  self.gaussian_pred(hs)
        gaussian_premitives = gaussian_premitives.view(-1, self.N_points, 10 + self.N_classes)  # [B, T, 3 + 3 + 4 + N_classes]

        # rendering, not support batch yet
        sampling_offset = input_dict['offset_sampling'] # [B]
        sampling_offset = torch.cat([torch.tensor([0], device=sampling_offset.device), sampling_offset]) # [B+1]
        sampling_offset = sampling_offset.unsqueeze(0).repeat(n_layer, 1).flatten()  # [n_layers, B+1] -> [n_layers*(B+1)]
        
        rendering_outs = []
        for i in range(gaussian_premitives.shape[0]):
            start = sampling_offset[i]
            end = sampling_offset[i+1]  
            rendering_out = self.render_gaussian(gaussian_premitives[i], input_dict['sample_points'][start:end]) # [N_sampling_points, N_classes]
            rendering_outs.append(rendering_out)
            
        rendering_outs = torch.stack(rendering_outs, dim=0) # [n_layers*B, N_sampling_points, N_classes]
        rendering_outs = rendering_outs.view(n_layer, Bs, -1, self.N_classes).permute(1, 3, 0, 2)  #  [n_layers, B, N_sampling_points, N_classes] -> [B, N_classes, n_layers, N_sampling_points]
        
        return rendering_outs
                

class SSCCriterion(nn.Module):
    """
    A wrapper for the SSC criterion.
    This is a placeholder class and should be implemented based on the specific requirements.
    """
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, preds, samples):
        # preds: B, N_classes, n_layers, N_sampling_points
        bs = preds.shape[0]
        semantic = samples['semantics'].view(bs, -1).unsqueeze(1) # Flatten the targets to match the predictions
        semantic = semantic.repeat(1, preds.shape[2], 1)
        return self.criterion(preds, semantic)

# 模型包含criteria
def build(args):
    return GaussianSSC(args), SSCCriterion(), None  # criteria and postprocessors are not defined in this example