import torch
import torch.nn as nn
from models.ptv3 import PointTransformerV3

# 两个选择
# 1. 大的 query， 一个 query group 预测一个 instance。 （我想做的是这个）如何 group？，给一个 embeding；加一个特殊的 token 作为类别的输入
# 2. 先高斯点表示形状，再用类别的 query， 双重query， 我觉得不好

# [其实这两种等价吗]

# 用不用 deformerable attention, 不用， 应为点云是无规则的，无法有效预测偏置; 数量太大了怎么办，依然选用 pointformer v3

# 定位Pasco: transformer > transformer_predictor_v2

class GaussianSSC(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = PointTransformerV3(args['backbone'])
        
        # Group queries
        self.N_query_group = args['N_query_group']
        self.embed_dims = args["embed_dims"]
        self.N_per_group = args['N_per_group']
    
        self.group_embed = nn.Embedding(self.N_query_group, self.embed_dims)
        
        # 不同的点
        self.query_embed = nn.Embedding(self.N_query_group * self.N_per_group, self.embed_dims)
        
        # self.query_feat = nn.Embedding(self.N_query_group * self.N_per_group, self.embed_dims)
        self.query_feat = nn.zeros(self.N_query_group * self.N_per_group, self.embed_dims) # maskformer初始化
        
        self.cls_embed = nn.Embedding(1, self.embed_dims) # 用于分类的特殊 embeding

    def forward(self, input_dict):
        point = self.backbone(input_dict) # feat: N * C
        
        

# 模型包含criteria
def build_gaussian_ssc(cfg):
    return GaussianSSC()