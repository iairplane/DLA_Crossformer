import argparse
import os
import numpy as np
import pandas as pd
import torch
import pickle
from datetime import datetime
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt
import warnings
warnings.filterwarnings('ignore')

# 导入EMD相关库
try:
    from PyEMD import EMD
except ImportError:
    print("请安装PyEMD: pip install EMD-signal")
    from PyEMD import EMD

# 导入Crossformer相关模块
from cross_models.cross_former import Crossformer
from data.data_loader import Dataset_MTS
from torch.utils.data import DataLoader
from utils.tools import StandardScaler

class EMDCrossformerMultiTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
        self.model = None
        self.imfs = None
        self.scaler = None
        
    def load_and_preprocess_data(self, data_path):
        """加载和预处理数据"""
        print(f"加载数据: {data_path}")
        
        # 读取原始数据
        df = pd.read_csv(data_path)
        
        # 过滤无效的日期行
        print(f"原始数据行数: {len(df)}")
        
        # 尝试转换日期，过滤掉无效的日期
        valid_rows = []
        for idx, row in df.iterrows():
            try:
                # 尝试转换第一列为日期
                pd.to_datetime(row.iloc[0])
                # 检查第二列是否为数值
                if pd.notna(row.iloc[1]) and not pd.isna(float(row.iloc[1])):
                    valid_rows.append(row)
            except (ValueError, TypeError):
                print(f"跳过无效行 {idx}: {row.iloc[0]} - {row.iloc[1]}")
                continue
        
        if not valid_rows:
            raise ValueError("没有找到有效的数据行")
        
        # 创建新的DataFrame
        df_clean = pd.DataFrame(valid_rows)
        print(f"有效数据行数: {len(df_clean)}")
        
        # 转换日期列
        df_clean.iloc[:, 0] = pd.to_datetime(df_clean.iloc[:, 0])
        df_clean = df_clean.sort_values(df_clean.columns[0])  # 按时间排序
        
        # 提取时间序列数据（第二列）
        time_series = df_clean.iloc[:, 1].astype(float).values
        
        # 去除NaN值
        time_series = time_series[~np.isnan(time_series)]
        
        print(f"最终数据长度: {len(time_series)}")
        print(f"数据范围: {time_series.min():.3f} - {time_series.max():.3f}")
        
        return time_series
    
    def perform_emd_decomposition(self, time_series):
        """执行EMD分解"""
        print("开始EMD分解...")
        
        emd = EMD()
        imfs = emd(time_series)
        
        print(f"EMD分解完成，得到 {len(imfs)} 个IMF分量")
        
        return imfs
    
    def create_multivariate_dataset(self, imfs, original_series):
        """创建包含所有IMF分量的多变量数据集"""
        print("创建多变量数据集...")
        
        # 创建时间索引
        time_index = pd.date_range(start='2023-01-01', periods=len(original_series), freq='30min')
        
        # 创建DataFrame，包含原始数据和所有IMF分量
        df_multi = pd.DataFrame(index=time_index)
        df_multi.index.name = 'date'
        
        # 添加原始数据作为第一列
        df_multi['original'] = original_series
        
        # 添加所有IMF分量作为后续列
        for i, imf in enumerate(imfs):
            df_multi[f'IMF{i}'] = imf
        
        # 保存多变量数据集
        output_path = os.path.join(self.args.root_path, f'{self.args.data}_EMD_multi.csv')
        df_multi.to_csv(output_path)
        print(f"多变量数据集已保存到: {output_path}")
        print(f"数据集包含 {len(df_multi.columns)} 个变量")
        
        return output_path, len(df_multi.columns)
    
    def train_model(self, data_path, data_dim):
        """训练Crossformer模型"""
        print(f"开始训练Crossformer模型，数据维度: {data_dim}")
        
        # 创建数据加载器
        train_data = Dataset_MTS(
            root_path=self.args.root_path,
            data_path=os.path.basename(data_path),
            flag='train',
            size=[self.args.in_len, self.args.out_len, self.args.out_len],
            data_split=self.args.data_split,
            scale=True
        )
        
        val_data = Dataset_MTS(
            root_path=self.args.root_path,
            data_path=os.path.basename(data_path),
            flag='val',
            size=[self.args.in_len, self.args.out_len, self.args.out_len],
            data_split=self.args.data_split,
            scale=True,
            scale_statistic={'mean': train_data.scaler.mean, 'std': train_data.scaler.std}
        )
        
        test_data = Dataset_MTS(
            root_path=self.args.root_path,
            data_path=os.path.basename(data_path),
            flag='test',
            size=[self.args.in_len, self.args.out_len, self.args.out_len],
            data_split=self.args.data_split,
            scale=True,
            scale_statistic={'mean': train_data.scaler.mean, 'std': train_data.scaler.std}
        )
        
        # 创建数据加载器
        train_loader = DataLoader(train_data, batch_size=self.args.batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=self.args.batch_size, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=self.args.batch_size, shuffle=False)
        
        # 创建模型
        model = Crossformer(
            data_dim=data_dim,  # 多变量
            in_len=self.args.in_len,
            out_len=self.args.out_len,
            seg_len=self.args.seg_len,
            win_size=self.args.win_size,
            factor=self.args.factor,
            d_model=self.args.d_model,
            d_ff=self.args.d_ff,
            n_heads=self.args.n_heads,
            e_layers=self.args.e_layers,
            dropout=self.args.dropout
        ).to(self.device).float()
        
        # 训练模型
        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.learning_rate)
        criterion = torch.nn.MSELoss()
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.args.train_epochs):
            # 训练阶段
            model.train()
            train_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device).float()
                batch_y = batch_y.to(self.device).float()
                
                optimizer.zero_grad()
                pred = model(batch_x)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 验证阶段
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device).float()
                    batch_y = batch_y.to(self.device).float()
                    
                    pred = model(batch_x)
                    loss = criterion(pred, batch_y)
                    val_loss += loss.item()
            
            print(f'Epoch {epoch+1}/{self.args.train_epochs}, '
                  f'Train Loss: {train_loss/len(train_loader):.6f}, '
                  f'Val Loss: {val_loss/len(val_loader):.6f}')
            
            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), 
                         os.path.join(self.args.checkpoints, 'best_model.pth'))
            else:
                patience_counter += 1
                if patience_counter >= self.args.patience:
                    print(f'早停于第 {epoch+1} 轮')
                    break
        
        # 加载最佳模型
        model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, 'best_model.pth')))
        
        # 测试模型
        model.eval()
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device).float()
                batch_y = batch_y.to(self.device).float()
                
                pred = model(batch_x)
                predictions.append(pred.cpu().numpy())
                actuals.append(batch_y.cpu().numpy())
        
        predictions = np.concatenate(predictions, axis=0)
        actuals = np.concatenate(actuals, axis=0)
        
        # 反标准化
        predictions = test_data.inverse_transform(predictions)
        actuals = test_data.inverse_transform(actuals)
        
        # 计算指标（只对原始数据列进行评估）
        original_predictions = predictions[:, 0]  # 第一列是原始数据
        original_actuals = actuals[:, 0]
        
        mae = mean_absolute_error(original_actuals, original_predictions)
        rmse = sqrt(mean_squared_error(original_actuals, original_predictions))
        mse = mean_squared_error(original_actuals, original_predictions)
        r2 = r2_score(original_actuals, original_predictions)
        
        print('测试结果:')
        print(f'MAE: {mae:.6f}')
        print(f'RMSE: {rmse:.6f}')
        print(f'MSE: {mse:.6f}')
        print(f'R2: {r2:.6f}')
        
        return model, predictions, (mae, rmse, mse, r2), test_data.scaler
    
    def save_results(self, predictions, metrics, setting):
        """保存结果"""
        # 创建结果目录
        results_dir = os.path.join('./results', setting)
        os.makedirs(results_dir, exist_ok=True)
        
        # 保存预测结果
        np.save(os.path.join(results_dir, 'predictions.npy'), predictions)
        
        # 保存指标
        with open(os.path.join(results_dir, 'metrics.txt'), 'w') as f:
            f.write(f"Final MAE: {metrics[0]:.6f}\n")
            f.write(f"Final RMSE: {metrics[1]:.6f}\n")
            f.write(f"Final MSE: {metrics[2]:.6f}\n")
            f.write(f"Final R2: {metrics[3]:.6f}\n")
        
        # 保存模型
        models_dir = os.path.join(self.args.checkpoints, setting)
        os.makedirs(models_dir, exist_ok=True)
        
        torch.save(self.model.state_dict(), os.path.join(models_dir, 'model.pth'))
        
        # 保存IMF数据
        with open(os.path.join(models_dir, 'imfs.pkl'), 'wb') as f:
            pickle.dump(self.imfs, f)
        
        print(f"结果已保存到: {results_dir}")
        print(f"模型已保存到: {models_dir}")
    
    def run(self):
        """运行完整的训练流程"""
        # 1. 加载和预处理数据
        data_path = os.path.join(self.args.root_path, f'{self.args.data}.csv')
        time_series = self.load_and_preprocess_data(data_path)
        
        # 2. EMD分解
        self.imfs = self.perform_emd_decomposition(time_series)
        
        # 3. 创建多变量数据集
        multi_data_path, data_dim = self.create_multivariate_dataset(self.imfs, time_series)
        
        # 4. 训练模型
        self.model, predictions, metrics, self.scaler = self.train_model(multi_data_path, data_dim)
        
        # 5. 保存结果
        setting = f'EMD_Crossformer_Multi_{self.args.data}_il{self.args.in_len}_ol{self.args.out_len}_sl{self.args.seg_len}'
        self.save_results(predictions, metrics, setting)
        
        print("训练完成！")

def main():
    parser = argparse.ArgumentParser(description='EMD-Crossformer Multi-Variable Training')
    
    # 数据参数
    parser.add_argument('--data', type=str, default='DD-EN-09#', help='数据集名称')
    parser.add_argument('--root_path', type=str, default='./datasets/', help='数据根路径')
    parser.add_argument('--data_split', type=str, default='0.7,0.1,0.2', help='训练/验证/测试分割')
    
    # 模型参数
    parser.add_argument('--in_len', type=int, default=168, help='输入序列长度')
    parser.add_argument('--out_len', type=int, default=24, help='输出序列长度')
    parser.add_argument('--seg_len', type=int, default=6, help='段长度')
    parser.add_argument('--win_size', type=int, default=2, help='窗口大小')
    parser.add_argument('--factor', type=int, default=10, help='路由器数量')
    parser.add_argument('--d_model', type=int, default=256, help='隐藏状态维度')
    parser.add_argument('--d_ff', type=int, default=512, help='前馈网络维度')
    parser.add_argument('--n_heads', type=int, default=4, help='注意力头数')
    parser.add_argument('--e_layers', type=int, default=3, help='编码器层数')
    parser.add_argument('--dropout', type=float, default=0.2, help='dropout率')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--train_epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--patience', type=int, default=5, help='早停耐心值')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='模型保存路径')
    
    # 设备参数
    parser.add_argument('--use_gpu', type=bool, default=False, help='使用GPU')
    
    args = parser.parse_args()
    
    # 解析数据分割
    args.data_split = [float(x) for x in args.data_split.split(',')]
    
    # 创建检查点目录
    os.makedirs(args.checkpoints, exist_ok=True)
    
    # 运行训练
    trainer = EMDCrossformerMultiTrainer(args)
    trainer.run()

if __name__ == '__main__':
    main() 