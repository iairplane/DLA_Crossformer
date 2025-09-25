import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
from torch.utils.data import Dataset, DataLoader
import networkx as nx
from sklearn.preprocessing import StandardScaler

from cross_models.path_crossformer import PathPredictor

class PathDataset(Dataset):
    """
    路径预测数据集
    """
    def __init__(self, data_path, max_path_length=50, num_nodes=100):
        self.max_path_length = max_path_length
        self.num_nodes = num_nodes
        
        # 加载数据
        self.load_data(data_path)
        
    def load_data(self, data_path):
        """
        加载路径数据
        这里需要根据你的数据格式进行调整
        """
        # 示例数据结构
        self.paths = []  # 路径列表
        self.start_nodes = []  # 起点列表
        self.end_nodes = []  # 终点列表
        self.adj_matrix = None  # 邻接矩阵
        
        # 这里应该加载你的实际数据
        # 示例：从文件加载
        if os.path.exists(data_path):
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
                self.paths = data['paths']
                self.start_nodes = data['start_nodes']
                self.end_nodes = data['end_nodes']
                self.adj_matrix = data['adj_matrix']
        
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, idx):
        path = self.paths[idx]
        start_node = self.start_nodes[idx]
        end_node = self.end_nodes[idx]
        
        # 处理路径特征
        path_features = self.process_path_features(path)
        
        return {
            'path_features': path_features,
            'start_node': start_node,
            'end_node': end_node,
            'adj_matrix': self.adj_matrix
        }
    
    def process_path_features(self, path):
        """
        将路径转换为特征矩阵
        """
        # 创建路径特征矩阵
        path_features = np.zeros((self.max_path_length, 1))
        
        # 填充路径信息
        for i, node in enumerate(path[:self.max_path_length]):
            path_features[i, 0] = node
        
        return torch.FloatTensor(path_features)

def train_path_predictor(args):
    """
    训练路径预测模型
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建数据集
    train_dataset = PathDataset(args.data_path, args.max_path_length, args.num_nodes)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    # 创建模型
    model = PathPredictor(
        num_nodes=args.num_nodes,
        max_path_length=args.max_path_length,
        d_model=args.d_model,
        seg_len=args.seg_len,
        win_size=args.win_size,
        factor=args.factor,
        n_heads=args.n_heads,
        e_layers=args.e_layers
    ).to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # 训练循环
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0
        for batch_idx, batch in enumerate(train_loader):
            # 准备数据
            path_features = batch['path_features'].to(device)
            adj_matrix = batch['adj_matrix'].to(device)
            start_node = batch['start_node'].to(device)
            end_node = batch['end_node'].to(device)
            
            # 前向传播
            predicted_path, predicted_features = model(path_features, adj_matrix, start_node, end_node)
            
            # 计算损失（这里需要根据你的具体需求调整）
            # 示例：预测路径节点的分类损失
            target_path = path_features.squeeze(-1).long()  # 转换为节点ID
            loss = criterion(predicted_path.view(-1, args.num_nodes), target_path.view(-1))
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}')
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        print(f'Epoch {epoch} 完成, 平均损失: {avg_loss:.4f}')
        
        # 保存模型
        if (epoch + 1) % args.save_interval == 0:
            torch.save(model.state_dict(), f'{args.checkpoint_dir}/path_predictor_epoch_{epoch+1}.pth')
    
    print("训练完成！")

def main():
    parser = argparse.ArgumentParser(description='路径预测模型训练')
    
    # 数据参数
    parser.add_argument('--data_path', type=str, default='./data/path_data.pkl', help='数据路径')
    parser.add_argument('--num_nodes', type=int, default=100, help='节点数量')
    parser.add_argument('--max_path_length', type=int, default=50, help='最大路径长度')
    
    # 模型参数
    parser.add_argument('--d_model', type=int, default=256, help='模型维度')
    parser.add_argument('--seg_len', type=int, default=6, help='段长度')
    parser.add_argument('--win_size', type=int, default=2, help='窗口大小')
    parser.add_argument('--factor', type=int, default=10, help='因子')
    parser.add_argument('--n_heads', type=int, default=8, help='注意力头数')
    parser.add_argument('--e_layers', type=int, default=3, help='编码器层数')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--save_interval', type=int, default=10, help='保存间隔')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='检查点目录')
    
    # 设备参数
    parser.add_argument('--use_gpu', type=bool, default=True, help='使用GPU')
    
    args = parser.parse_args()
    
    # 创建检查点目录
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # 开始训练
    train_path_predictor(args)

if __name__ == '__main__':
    main() 