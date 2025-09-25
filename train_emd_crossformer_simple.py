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
from tqdm import tqdm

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


class EMDCrossformerTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
        self.models = []
        self.imfs = None
        self.scalers = []

    def load_and_preprocess_data(self, data_path):
        """加载和预处理数据"""
        print(f"加载数据: {data_path}")

        # 读取原始数据
        df = pd.read_csv(data_path)

        # 过滤无效的日期行
        print(f"原始数据行数: {len(df)}")

        # 尝试转换日期，过滤掉无效的日期
        valid_rows = []
        print("正在过滤无效数据...")
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing data"):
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

        # 数据采样以减少训练时间
        if hasattr(self.args, 'data_ratio') and self.args.data_ratio < 1.0:
            sample_size = int(len(time_series) * self.args.data_ratio)
            indices = np.linspace(0, len(time_series) - 1, sample_size, dtype=int)
            time_series = time_series[indices]
            print(f"数据采样: 使用 {self.args.data_ratio * 100:.1f}% 的数据 ({sample_size} 个点)")

        print(f"最终数据长度: {len(time_series)}")
        print(f"数据范围: {time_series.min():.3f} - {time_series.max():.3f}")

        return time_series

    def perform_emd_decomposition(self, time_series):
        """执行EMD分解"""
        print("开始EMD分解...")

        emd = EMD()
        imfs = emd(time_series)

        print(f"EMD分解完成，得到 {len(imfs)} 个IMF分量")

        # 保存IMF分量到CSV文件
        self.save_imfs_to_csv(imfs, time_series)

        return imfs

    def save_imfs_to_csv(self, imfs, original_series):
        """将IMF分量保存为CSV格式，格式同ETTh1"""
        print("保存IMF分量到CSV文件...")

        # 创建时间索引
        time_index = pd.date_range(start='2023-01-01', periods=len(original_series), freq='30min')

        # 创建DataFrame
        df_imfs = pd.DataFrame(index=time_index)
        df_imfs.index.name = 'date'

        # 添加原始数据
        df_imfs['original'] = original_series

        # 添加IMF分量
        for i, imf in enumerate(imfs):
            df_imfs[f'IMF{i}'] = imf

        # 保存到CSV
        output_path = os.path.join(self.args.root_path, f'{self.args.data}_EMD.csv')
        df_imfs.to_csv(output_path)
        print(f"IMF分量已保存到: {output_path}")

        return output_path

    def create_dataset_for_imf(self, imf_data, imf_index):
        """为单个IMF创建数据集"""
        # 创建临时CSV文件
        temp_csv_path = os.path.join(self.args.root_path, f'temp_IMF{imf_index}.csv')

        # 创建时间索引
        time_index = pd.date_range(start='2023-01-01', periods=len(imf_data), freq='30min')

        # 创建DataFrame
        df_temp = pd.DataFrame({
            'date': time_index,
            'value': imf_data
        })
        df_temp.to_csv(temp_csv_path, index=False)

        return temp_csv_path

    def train_single_imf(self, imf_data, imf_index):
        """训练单个IMF的Crossformer模型"""
        print(f"开始训练IMF {imf_index}")

        # 创建临时数据文件
        temp_csv_path = self.create_dataset_for_imf(imf_data, imf_index)

        # 创建数据加载器
        train_data = Dataset_MTS(
            root_path=self.args.root_path,
            data_path=f'temp_IMF{imf_index}.csv',
            flag='train',
            size=[self.args.in_len, self.args.out_len, self.args.out_len],
            data_split=self.args.data_split,
            scale=True
        )

        val_data = Dataset_MTS(
            root_path=self.args.root_path,
            data_path=f'temp_IMF{imf_index}.csv',
            flag='val',
            size=[self.args.in_len, self.args.out_len, self.args.out_len],
            data_split=self.args.data_split,
            scale=True,
            scale_statistic={'mean': train_data.scaler.mean, 'std': train_data.scaler.std}
        )

        test_data = Dataset_MTS(
            root_path=self.args.root_path,
            data_path=f'temp_IMF{imf_index}.csv',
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
            data_dim=1,  # 单变量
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
        ).to(self.device).float()  # 确保模型使用float32

        # 训练模型
        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.learning_rate)
        criterion = torch.nn.MSELoss()

        best_val_loss = float('inf')
        patience_counter = 0

        # 创建进度条
        pbar = tqdm(range(self.args.train_epochs), desc=f'IMF {imf_index} Training')

        for epoch in pbar:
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

            # 更新进度条描述
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            pbar.set_description(f'IMF {imf_index} - Train: {avg_train_loss:.6f}, Val: {avg_val_loss:.6f}')

            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(),
                           os.path.join(self.args.checkpoints, f'IMF{imf_index}_best.pth'))
            else:
                patience_counter += 1
                if patience_counter >= self.args.patience:
                    print(f'\nIMF {imf_index} 早停于第 {epoch + 1} 轮')
                    break

            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(),
                           os.path.join(self.args.checkpoints, f'IMF{imf_index}_best.pth'))
            else:
                patience_counter += 1
                if patience_counter >= self.args.patience:
                    print(f'IMF {imf_index} 早停于第 {epoch + 1} 轮')
                    break

        # 加载最佳模型
        model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, f'IMF{imf_index}_best.pth')))

        # 测试模型
        model.eval()
        predictions = []
        actuals = []

        print(f"正在测试IMF {imf_index}...")
        with torch.no_grad():
            for batch_x, batch_y in tqdm(test_loader, desc=f"Testing IMF {imf_index}"):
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

        # 将预测的IMF分量相加得到最终预测结果
        # predictions的形状是 [batch_size, out_len, data_dim]
        # 第一列是原始数据，后续列是IMF分量
        combined_predictions = np.sum(predictions[:, 1:], axis=1)  # 只对IMF分量求和

        # 获取原始数据的实际值（用于比较）
        original_actuals = actuals[:, 0]  # 第一列是原始数据

        # 计算指标
        mae = mean_absolute_error(original_actuals, combined_predictions)
        rmse = sqrt(mean_squared_error(original_actuals, combined_predictions))
        mse = mean_squared_error(original_actuals, combined_predictions)
        r2 = r2_score(original_actuals, combined_predictions)

        print(f'IMF {imf_index} 测试结果:')
        print(f'MAE: {mae:.6f}')
        print(f'RMSE: {rmse:.6f}')
        print(f'MSE: {mse:.6f}')
        print(f'R2: {r2:.6f}')

        # 清理临时文件
        os.remove(temp_csv_path)

        return model, predictions, (mae, rmse, mse, r2), test_data.scaler

    def train_all_imfs(self, imfs):
        """训练所有IMF分量"""
        print("开始训练所有IMF分量...")

        self.models = []
        self.scalers = []
        all_predictions = []
        all_metrics = []

        # 创建整体进度条
        imf_pbar = tqdm(range(len(imfs)), desc='Training IMFs')

        for i in imf_pbar:
            imf_pbar.set_description(f'Training IMF {i}/{len(imfs) - 1}')
            model, predictions, metrics, scaler = self.train_single_imf(imfs[i], i)
            self.models.append(model)
            self.scalers.append(scaler)
            all_predictions.append(predictions)
            all_metrics.append(metrics)

        # 合并所有IMF的预测结果
        # all_predictions的形状是 [num_imfs, batch_size, out_len]
        # 我们需要将每个IMF的预测结果相加
        combined_predictions = np.sum(all_predictions, axis=0)

        return combined_predictions, all_metrics

    def evaluate_combined_results(self, original_test_data, combined_predictions):
        """评估合并后的结果"""
        print("评估合并后的预测结果...")

        # 获取原始测试数据
        test_data = Dataset_MTS(
            root_path=self.args.root_path,
            data_path=f'{self.args.data}_EMD.csv',
            flag='test',
            size=[self.args.in_len, self.args.out_len, self.args.out_len],
            data_split=self.args.data_split,
            scale=True
        )

        # 获取原始数据的测试部分
        original_test = test_data.data_y[test_data.in_len:test_data.in_len + len(combined_predictions)]
        original_test = test_data.inverse_transform(original_test)

        # 确保combined_predictions是IMF分量相加的结果
        if len(combined_predictions.shape) > 1 and combined_predictions.shape[1] > 1:
            # 如果combined_predictions是多维的，只取IMF分量相加
            final_predictions = np.sum(combined_predictions[:, 1:], axis=1)
        else:
            # 如果已经是相加后的结果
            final_predictions = combined_predictions

        # 计算最终指标
        mae = mean_absolute_error(original_test, final_predictions)
        rmse = sqrt(mean_squared_error(original_test, final_predictions))
        mse = mean_squared_error(original_test, final_predictions)
        r2 = r2_score(original_test, final_predictions)

        print("最终评估结果:")
        print(f'MAE: {mae:.6f}')
        print(f'RMSE: {rmse:.6f}')
        print(f'MSE: {mse:.6f}')
        print(f'R2: {r2:.6f}')

        return (mae, rmse, mse, r2)

    def save_results(self, combined_predictions, metrics, setting):
        """保存结果"""
        # 创建结果目录
        results_dir = os.path.join('./results', setting)
        os.makedirs(results_dir, exist_ok=True)

        # 保存预测结果
        np.save(os.path.join(results_dir, 'predictions.npy'), combined_predictions)

        # 保存指标
        with open(os.path.join(results_dir, 'metrics.txt'), 'w') as f:
            f.write(f"Final MAE: {metrics[0]:.6f}\n")
            f.write(f"Final RMSE: {metrics[1]:.6f}\n")
            f.write(f"Final MSE: {metrics[2]:.6f}\n")
            f.write(f"Final R2: {metrics[3]:.6f}\n")

        # 保存模型
        models_dir = os.path.join(self.args.checkpoints, setting)
        os.makedirs(models_dir, exist_ok=True)

        for i, model in enumerate(self.models):
            torch.save(model.state_dict(), os.path.join(models_dir, f'IMF{i}_model.pth'))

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

        # 3. 训练所有IMF
        combined_predictions, all_metrics = self.train_all_imfs(self.imfs)

        # 4. 评估合并结果
        final_metrics = self.evaluate_combined_results(time_series, combined_predictions)

        # 5. 保存结果
        setting = f'EMD_Crossformer_{self.args.data}_il{self.args.in_len}_ol{self.args.out_len}_sl{self.args.seg_len}'
        self.save_results(combined_predictions, final_metrics, setting)

        print("训练完成！")


def main():
    parser = argparse.ArgumentParser(description='EMD-Crossformer Training')

    # 数据参数
    parser.add_argument('--data', type=str, default='DD-EN-09#', help='数据集名称')
    parser.add_argument('--root_path', type=str, default='./datasets/', help='数据根路径')
    parser.add_argument('--data_split', type=str, default='0.7,0.1,0.2', help='训练/验证/测试分割')

    # 模型参数
    parser.add_argument('--in_len', type=int, default=96, help='输入序列长度')
    parser.add_argument('--out_len', type=int, default=12, help='输出序列长度')
    parser.add_argument('--seg_len', type=int, default=6, help='段长度')
    parser.add_argument('--win_size', type=int, default=2, help='窗口大小')
    parser.add_argument('--factor', type=int, default=5, help='路由器数量')
    parser.add_argument('--d_model', type=int, default=128, help='隐藏状态维度')
    parser.add_argument('--d_ff', type=int, default=256, help='前馈网络维度')
    parser.add_argument('--n_heads', type=int, default=2, help='注意力头数')
    parser.add_argument('--e_layers', type=int, default=2, help='编码器层数')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout率')

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=64, help='批次大小')
    parser.add_argument('--train_epochs', type=int, default=20, help='训练轮数')
    parser.add_argument('--patience', type=int, default=3, help='早停耐心值')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='学习率')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='模型保存路径')
    parser.add_argument('--data_ratio', type=float, default=0.3, help='使用数据的比例(0-1)')

    # 设备参数
    parser.add_argument('--use_gpu', type=bool, default=False, help='使用GPU')

    args = parser.parse_args()

    # 解析数据分割
    args.data_split = [float(x) for x in args.data_split.split(',')]

    # 创建检查点目录
    os.makedirs(args.checkpoints, exist_ok=True)

    # 运行训练
    trainer = EMDCrossformerTrainer(args)
    trainer.run()


if __name__ == '__main__':
    main()