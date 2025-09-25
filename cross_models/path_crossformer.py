import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from cross_models.cross_encoder import Encoder
from cross_models.cross_decoder import Decoder
from cross_models.attn import FullAttention, AttentionLayer, TwoStageAttentionLayer
from cross_models.graph_embed import GraphEmbedding, PathPredictEmbedding

from math import ceil

class PathCrossformer(nn.Module):
    """
    专门用于路径预测的Crossformer模型
    集成了图嵌入层来处理图结构信息
    """
    def __init__(self, data_dim, in_len, out_len, seg_len, num_nodes, 
                win_size=4, factor=10, d_model=512, d_ff=1024, n_heads=8, 
                e_layers=3, dropout=0.0, baseline=False, 
                device=torch.device('cuda:0'), use_graph_embedding=True):
        super(PathCrossformer, self).__init__()
        self.data_dim = data_dim
        self.in_len = in_len
        self.out_len = out_len
        self.seg_len = seg_len
        self.num_nodes = num_nodes
        self.merge_win = win_size
        self.use_graph_embedding = use_graph_embedding

        self.baseline = baseline
        self.device = device

        # 处理输入长度
        self.pad_in_len = ceil(1.0 * in_len / seg_len) * seg_len
        self.pad_out_len = ceil(1.0 * out_len / seg_len) * seg_len
        self.in_len_add = self.pad_in_len - self.in_len

        # 嵌入层选择
        if use_graph_embedding:
            self.enc_value_embedding = GraphEmbedding(seg_len, d_model, data_dim, num_nodes)
        else:
            from cross_models.cross_embed import DSW_embedding
            self.enc_value_embedding = DSW_embedding(seg_len, d_model)

        # 位置编码
        self.enc_pos_embedding = nn.Parameter(torch.randn(1, data_dim, (self.pad_in_len // seg_len), d_model))
        self.pre_norm = nn.LayerNorm(d_model)

        # 编码器
        self.encoder = Encoder(e_layers, win_size, d_model, n_heads, d_ff, block_depth=1,
                              dropout=dropout, in_seg_num=(self.pad_in_len // seg_len), factor=factor)
        
        # 解码器
        self.dec_pos_embedding = nn.Parameter(torch.randn(1, data_dim, (self.pad_out_len // seg_len), d_model))
        self.decoder = Decoder(seg_len, e_layers + 1, d_model, n_heads, d_ff, dropout,
                              out_seg_num=(self.pad_out_len // seg_len), factor=factor)
        
    def forward(self, x_seq, adj_matrix=None, node_ids=None, start_end_info=None):
        """
        前向传播
        x_seq: 输入序列 [batch, in_len, data_dim]
        adj_matrix: 邻接矩阵 [batch, num_nodes, num_nodes]
        node_ids: 节点ID序列 [batch, in_len]
        start_end_info: 起点终点信息 [batch, 2]
        """
        if self.baseline:
            base = x_seq.mean(dim=1, keepdim=True)
        else:
            base = 0
            
        batch_size = x_seq.shape[0]
        
        # 处理输入长度
        if self.in_len_add != 0:
            x_seq = torch.cat((x_seq[:, :1, :].expand(-1, self.in_len_add, -1), x_seq), dim=1)

        # 嵌入层处理
        if self.use_graph_embedding:
            x_seq = self.enc_value_embedding(x_seq, adj_matrix, node_ids)
        else:
            x_seq = self.enc_value_embedding(x_seq)
            
        # 添加位置编码
        x_seq += self.enc_pos_embedding
        x_seq = self.pre_norm(x_seq)
        
        # 编码器
        enc_out = self.encoder(x_seq)

        # 解码器
        dec_in = repeat(self.dec_pos_embedding, 'b ts_d l d -> (repeat b) ts_d l d', repeat=batch_size)
        predict_y = self.decoder(dec_in, enc_out)

        return base + predict_y[:, :self.out_len, :]

class PathPredictor(nn.Module):
    """
    完整的路径预测模型
    包含数据预处理、图嵌入、Crossformer预测等
    """
    def __init__(self, num_nodes, max_path_length, d_model=256, 
                seg_len=6, win_size=2, factor=10, n_heads=8, e_layers=3):
        super(PathPredictor, self).__init__()
        self.num_nodes = num_nodes
        self.max_path_length = max_path_length
        self.d_model = d_model
        
        # 路径预测Crossformer
        self.path_crossformer = PathCrossformer(
            data_dim=1,  # 路径特征维度
            in_len=max_path_length,
            out_len=max_path_length,
            seg_len=seg_len,
            num_nodes=num_nodes,
            win_size=win_size,
            factor=factor,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            use_graph_embedding=True
        )
        
        # 路径重构层
        self.path_reconstructor = nn.Linear(d_model, num_nodes)
        
    def forward(self, path_features, adj_matrix, start_node, end_node):
        """
        路径预测前向传播
        path_features: 路径特征 [batch, max_path_length, 1]
        adj_matrix: 邻接矩阵 [batch, num_nodes, num_nodes]
        start_node: 起点 [batch]
        end_node: 终点 [batch]
        """
        batch_size = path_features.shape[0]
        
        # 生成节点ID序列（这里简化处理，实际应该根据路径生成）
        node_ids = torch.zeros(batch_size, self.max_path_length, dtype=torch.long)
        
        # 通过Crossformer预测
        predicted_features = self.path_crossformer(
            path_features, adj_matrix, node_ids
        )
        
        # 重构路径
        predicted_path = self.path_reconstructor(predicted_features)
        
        return predicted_path, predicted_features 