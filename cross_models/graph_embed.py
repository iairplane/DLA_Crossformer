import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math

class GraphEmbedding(nn.Module):
    """
    图嵌入层，用于路径预测任务
    结合图神经网络和时序嵌入
    """
    def __init__(self, seg_len, d_model, graph_dim, num_nodes, embedding_dim=64):
        super(GraphEmbedding, self).__init__()
        self.seg_len = seg_len
        self.d_model = d_model
        self.graph_dim = graph_dim
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        
        # 节点嵌入
        self.node_embedding = nn.Embedding(num_nodes, embedding_dim)
        
        # 图卷积层
        self.graph_conv1 = nn.Linear(embedding_dim, embedding_dim)
        self.graph_conv2 = nn.Linear(embedding_dim, embedding_dim)
        
        # 时序嵌入层
        self.temporal_embedding = nn.Linear(seg_len, d_model)
        
        # 融合层
        self.fusion_layer = nn.Linear(embedding_dim + d_model, d_model)
        
    def forward(self, x, adj_matrix=None, node_ids=None):
        """
        x: 输入时序数据 [batch, ts_len, ts_dim]
        adj_matrix: 邻接矩阵 [batch, num_nodes, num_nodes] 
        node_ids: 节点ID序列 [batch, ts_len]
        """
        batch, ts_len, ts_dim = x.shape
        
        # 1. 节点嵌入
        if node_ids is not None:
            node_emb = self.node_embedding(node_ids)  # [batch, ts_len, embedding_dim]
        else:
            # 如果没有提供节点ID，使用默认嵌入
            node_emb = self.node_embedding(torch.zeros(batch, ts_len, dtype=torch.long))
        
        # 2. 图卷积处理
        if adj_matrix is not None:
            # 应用图卷积
            node_emb = F.relu(self.graph_conv1(node_emb))
            # 这里可以添加更复杂的图卷积操作
            node_emb = F.relu(self.graph_conv2(node_emb))
        
        # 3. 时序分段嵌入
        x_segment = rearrange(x, 'b (seg_num seg_len) d -> (b d seg_num) seg_len', seg_len=self.seg_len)
        temporal_emb = self.temporal_embedding(x_segment)
        temporal_emb = rearrange(temporal_emb, '(b d seg_num) d_model -> b d seg_num d_model', b=batch, d=ts_dim)
        
        # 4. 融合图嵌入和时序嵌入
        # 将节点嵌入扩展到与时序嵌入相同的维度
        node_emb_segment = rearrange(node_emb, 'b (seg_num seg_len) emb_dim -> (b seg_num) seg_len emb_dim', seg_len=self.seg_len)
        node_emb_segment = node_emb_segment.mean(dim=1)  # [b seg_num, emb_dim]
        node_emb_segment = repeat(node_emb_segment, 'b seg_num emb_dim -> b d seg_num emb_dim', d=ts_dim)
        
        # 拼接并融合
        combined_emb = torch.cat([temporal_emb, node_emb_segment], dim=-1)
        final_emb = self.fusion_layer(combined_emb)
        
        return final_emb

class PathPredictEmbedding(nn.Module):
    """
    专门用于路径预测的嵌入层
    """
    def __init__(self, seg_len, d_model, num_nodes, hidden_dim=128):
        super(PathPredictEmbedding, self).__init__()
        self.seg_len = seg_len
        self.d_model = d_model
        self.num_nodes = num_nodes
        
        # 起点终点嵌入
        self.start_end_embedding = nn.Linear(2, hidden_dim)
        
        # 路径特征嵌入
        self.path_embedding = nn.Linear(seg_len, d_model)
        
        # 图结构嵌入
        self.graph_embedding = nn.Linear(num_nodes, hidden_dim)
        
        # 融合层
        self.fusion = nn.Linear(hidden_dim + d_model + hidden_dim, d_model)
        
    def forward(self, x, start_end_info, graph_info):
        """
        x: 路径特征 [batch, ts_len, ts_dim]
        start_end_info: 起点终点信息 [batch, 2]
        graph_info: 图结构信息 [batch, num_nodes]
        """
        batch, ts_len, ts_dim = x.shape
        
        # 1. 起点终点嵌入
        start_end_emb = self.start_end_embedding(start_end_info)  # [batch, hidden_dim]
        start_end_emb = repeat(start_end_emb, 'b h -> b d seg_num h', d=ts_dim, seg_num=ts_len//self.seg_len)
        
        # 2. 路径特征嵌入
        x_segment = rearrange(x, 'b (seg_num seg_len) d -> (b d seg_num) seg_len', seg_len=self.seg_len)
        path_emb = self.path_embedding(x_segment)
        path_emb = rearrange(path_emb, '(b d seg_num) d_model -> b d seg_num d_model', b=batch, d=ts_dim)
        
        # 3. 图结构嵌入
        graph_emb = self.graph_embedding(graph_info)  # [batch, hidden_dim]
        graph_emb = repeat(graph_emb, 'b h -> b d seg_num h', d=ts_dim, seg_num=ts_len//self.seg_len)
        
        # 4. 融合所有嵌入
        combined = torch.cat([start_end_emb, path_emb, graph_emb], dim=-1)
        final_emb = self.fusion(combined)
        
        return final_emb 