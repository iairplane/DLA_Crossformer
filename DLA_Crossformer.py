import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt
import time
from PyEMD import EMD

from cross_models.cross_former import Crossformer
from utils.tools import string_split

class DLA_Crossformer:
    """
    DLA (Decomposition + LSTM + Aggregation) with CrossFormer
    将DLA模型中的LSTM替换为CrossFormer
    """
    def __init__(self, data_dim=1, in_len=24, out_len=6, seg_len=6, 
                 win_size=2, factor=10, d_model=256, d_ff=512, n_heads=8, 
                 e_layers=3, dropout=0.2, device='cuda'):
        self.data_dim = data_dim
        self.in_len = in_len
        self.out_len = out_len
        self.seg_len = seg_len
        self.win_size = win_size
        self.factor = factor
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.dropout = dropout
        self.device = device
        
        # 存储训练好的模型
        self.models = []
        self.imfs = []
        
    def create_dataset(self, dataset, look_back=24, look_forward=6):
        """创建时间序列数据集"""
        dataX, dataY = [], []
        for i in range(len(dataset) - look_back - look_forward + 1):
            x = dataset[i:(i + look_back)]
            y = dataset[i + look_back:i + look_back + look_forward]
            dataX.append(x)
            dataY.append(y)
        return np.array(dataX), np.array(dataY)
    
    def create_train_test_split(self, dataset, split=0.8):
        """划分训练集和测试集"""
        train_size = int(len(dataset) * split)
        train, test = dataset[0:train_size], dataset[train_size:len(dataset)]
        train_x, train_y = self.create_dataset(train, self.in_len, self.out_len)
        test_x, test_y = self.create_dataset(test, self.in_len, self.out_len)
        return train_x, train_y, test_x, test_y
    
    def train_crossformer(self, train_x, train_y, test_x, test_y, model_name='CrossFormer', epochs=100):
        """训练CrossFormer模型"""
        # 转换为PyTorch张量
        train_x = torch.FloatTensor(train_x).to(self.device)
        train_y = torch.FloatTensor(train_y).to(self.device)
        test_x = torch.FloatTensor(test_x).to(self.device)
        test_y = torch.FloatTensor(test_y).to(self.device)
        
        # 创建CrossFormer模型
        model = Crossformer(
            data_dim=self.data_dim,
            in_len=self.in_len,
            out_len=self.out_len,
            seg_len=self.seg_len,
            win_size=self.win_size,
            factor=self.factor,
            d_model=self.d_model,
            d_ff=self.d_ff,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            dropout=self.dropout,
            baseline=False,
            device=self.device
        ).to(self.device)
        
        # 定义损失函数和优化器
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        
        # 训练模型
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = model(train_x)
            loss = criterion(outputs, train_y)
            loss.backward()
            optimizer.step()
            
            if epoch % 20 == 0:
                print(f'Epoch [{epoch}/{epochs}], Loss: {loss.item():.4f}')
        
        # 测试模型
        model.eval()
        with torch.no_grad():
            predictions = model(test_x)
            rmse = sqrt(mean_squared_error(test_y.cpu().numpy(), predictions.cpu().numpy()))
            print(f'Test RMSE: {rmse:.3f}')
        
        return model, predictions.cpu().numpy()
    
    def emd_crossformer(self, dataset):
        """EMD分解 + CrossFormer预测"""
        emd = EMD()
        imfs = emd(dataset)
        print(f"分解得到 {len(imfs)} 个IMF分量")
        
        yhat_result = 0
        self.imfs = imfs
        
        for n, imf in enumerate(imfs):
            print(f"开始训练 IMF {n}")
            temp_dataset = imf
            X_train, y_train, X_test, y_test = self.create_train_test_split(temp_dataset)
            
            # 根据IMF分量调整训练参数
            if n == len(imfs) - 1:  # 最后一个IMF（趋势项）
                epochs = 200
            else:
                epochs = 100
            
            model, pred_y = self.train_crossformer(X_train, y_train, X_test, y_test, 
                                                  model_name=f'IMF{n}', epochs=epochs)
            self.models.append(model)
            yhat_result = pred_y + yhat_result
            
        return yhat_result
    
    def test_crossformer(self, train_x, train_y, test_x, test_y, model, model_name='CrossFormer'):
        """测试CrossFormer模型"""
        test_x = torch.FloatTensor(test_x).to(self.device)
        test_y = torch.FloatTensor(test_y).to(self.device)
        
        model.eval()
        with torch.no_grad():
            predictions = model(test_x)
            
            # 计算评估指标
            pred_np = predictions.cpu().numpy()
            test_np = test_y.cpu().numpy()
            
            rmse = sqrt(mean_squared_error(test_np, pred_np))
            mae = mean_absolute_error(test_np, pred_np)
            mse = mean_squared_error(test_np, pred_np)
            r2 = r2_score(test_np, pred_np)
            
            print(f'Test MAE: {mae:.3f}')
            print(f'Test RMSE: {rmse:.3f}')
            print(f'Test MSE: {mse:.3f}')
            print(f'Test R2: {r2:.3f}')
            
        return predictions.cpu().numpy(), (mae, rmse, mse, r2)
    
    def test_emd_crossformer(self, dataset):
        """测试EMD-CrossFormer模型"""
        emd = EMD()
        imfs = emd(dataset)
        print(f"分解得到 {len(imfs)} 个IMF分量")
        
        yhat_result = 0
        for n, imf in enumerate(imfs):
            print(f"开始测试 IMF {n}")
            temp_dataset = imf
            X_train, y_train, X_test, y_test = self.create_train_test_split(temp_dataset)
            
            # 加载预训练模型
            if n < len(self.models):
                model = self.models[n]
                pred_y, metrics = self.test_crossformer(X_train, y_train, X_test, y_test, 
                                                      model, model_name=f'IMF{n}')
                yhat_result = pred_y + yhat_result
            else:
                print(f"警告: 没有找到IMF {n}的预训练模型")
                
        return yhat_result
    
    def save_models(self, filepath):
        """保存模型"""
        save_dir = f'../param/DLA_Crossformer_{filepath}/'
        os.makedirs(save_dir, exist_ok=True)
        
        for i, model in enumerate(self.models):
            torch.save(model.state_dict(), f'{save_dir}IMF{i}_model.pth')
        
        # 保存IMF数据
        with open(f'{save_dir}imfs.pkl', 'wb') as f:
            pickle.dump(self.imfs, f)
    
    def load_models(self, filepath):
        """加载模型"""
        load_dir = f'../param/DLA_Crossformer_{filepath}/'
        
        # 加载IMF数据
        with open(f'{load_dir}imfs.pkl', 'rb') as f:
            self.imfs = pickle.load(f)
        
        # 加载模型
        self.models = []
        for i in range(len(self.imfs)):
            model = Crossformer(
                data_dim=self.data_dim,
                in_len=self.in_len,
                out_len=self.out_len,
                seg_len=self.seg_len,
                win_size=self.win_size,
                factor=self.factor,
                d_model=self.d_model,
                d_ff=self.d_ff,
                n_heads=self.n_heads,
                e_layers=self.e_layers,
                dropout=self.dropout,
                baseline=False,
                device=self.device
            ).to(self.device)
            
            model.load_state_dict(torch.load(f'{load_dir}IMF{i}_model.pth', map_location=self.device))
            self.models.append(model)
    
    def create_test_prediction(self, test, predictions):
        """创建与测试数据相同长度的预测数据"""
        test_prediction = []
        for i in range(len(test) - self.in_len):
            flag = 0
            if i < self.out_len - 1:
                num = i + 1
            elif i > len(test) - self.in_len - self.out_len:
                num = len(test) - self.in_len - i
                flag = 1
            else:
                num = self.out_len
            
            if flag == 0:
                tmp = 0
                for j in range(num):
                    tmp += predictions[i - j][j]
                tmp = tmp / num
                test_prediction.append(tmp)
            else:
                tmp = 0
                for j in range(num):
                    tmp += predictions[i - self.out_len + 1 + j][self.out_len - 1 - j]
                tmp = tmp / num
                test_prediction.append(tmp)
        
        return test_prediction
    
    def plot_results(self, test, test_prediction, file_name, save_path='../graph/DLA_Crossformer/'):
        """绘制结果图"""
        os.makedirs(save_path, exist_ok=True)
        
        fontsize_tmp = 50
        plt.style.use('grayscale')
        
        # 创建日期范围
        dates = pd.date_range(start='2023-06-08', end='2023-12-15')
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(40, 10))
        
        # 绘制原始数据和预测数据
        ax.plot(dates, test[self.in_len:], label='Origin', linestyle='-', linewidth=2)
        ax.plot(dates, test_prediction, label='DLA-CrossFormer Prediction', linestyle='-.', linewidth=4)
        
        # 设置日期格式
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.set_xlabel('Date', fontsize=fontsize_tmp)
        ax.set_ylabel('Deflection (m)', fontsize=fontsize_tmp)
        
        # 设置x轴和y轴的刻度字体大小
        plt.xticks(fontsize=fontsize_tmp)
        plt.yticks(fontsize=fontsize_tmp)
        
        # 显示图例
        plt.legend(prop={'size': fontsize_tmp}, loc='lower left')
        plt.savefig(f'{save_path}DLA_Crossformer_{file_name}.pdf', bbox_inches='tight')
        plt.close()
    
    def save_metrics(self, file_name, mae, rmse, mse, r2, save_path='../log/'):
        """保存评估指标"""
        os.makedirs(save_path, exist_ok=True)
        with open(f'{save_path}DLA_Crossformer_{file_name}.txt', 'w') as f:
            f.write(f'{file_name}\n')
            f.write(f'Test MAE: {mae:.3f}\n')
            f.write(f'Test RMSE: {rmse:.3f}\n')
            f.write(f'Test MSE: {mse:.3f}\n')
            f.write(f'Test R2: {r2:.3f}\n') 