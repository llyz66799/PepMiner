# %%
import os
import argparse  # 新增：用于参数解析
import torch
from torch.utils.data import DataLoader

import numpy as np
import pandas as pd

# 假设这些文件在同一目录下，或者已添加到 PYTHONPATH
from graph_constructor import GraphDataset, collate_fn
from EHIGN import DTIPredictor
from utils import *  # 包含 load_model_dict, cal_dist 等

from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr

import warnings
warnings.filterwarnings('ignore')

# %%
def val(model, dataloader, device):
    """
    模型推理/验证函数
    """
    model.eval()

    pred_list = []
    label_list = []
    
    # 增加进度显示（可选）
    # from tqdm import tqdm
    # for data in tqdm(dataloader, desc="Predicting"):
    
    for data in dataloader:
        bg, label = data
        # 如果 batch 为 None (数据加载失败的情况)，跳过
        if bg is None:
            continue
            
        bg, label = bg.to(device), label.to(device)

        with torch.no_grad():
            pred_lp, pred_pl = model(bg)
            pred = (pred_lp + pred_pl) / 2
            pred_list.append(pred.detach().cpu().numpy())
            label_list.append(label.detach().cpu().numpy())

    # 检查是否有预测结果
    if len(pred_list) == 0:
        print("Warning: No predictions were made (dataloader might be empty).")
        return 0.0, 0.0, np.array([])

    pred = np.concatenate(pred_list, axis=0)
    label = np.concatenate(label_list, axis=0)
    
    # 计算指标 (如果 label 是真实值，比如 Kd/Ki，这些指标才有意义；如果是占位符 0，则忽略)
    if np.std(label) == 0:
        pr = 0.0 # 避免除以零
        rmse = 0.0
    else:
        pr = pearsonr(pred, label)[0]
        rmse = np.sqrt(mean_squared_error(label, pred))

    model.train()

    return rmse, pr, pred

if __name__ == '__main__':
    # 初始化参数解析器
    parser = argparse.ArgumentParser(description="Inference script for EHIGN DTI Predictor.")

    # 1. 数据目录 (存放 DGL 图文件的目录)
    parser.add_argument('--data_dir', type=str, required=True, 
                        help='Directory containing processed graph files (.dgl).')
    
    # 2. 输入 CSV 路径 (包含 pdbid)
    parser.add_argument('--input_csv', type=str, required=True, 
                        help='Input CSV file containing pdbid list.')
    
    # 3. 输出 CSV 路径 (保存预测结果)
    parser.add_argument('--output_csv', type=str, required=True, 
                        help='Path to save the CSV with predictions.')

    # 4. 模型权重文件路径 (.pt)
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to the trained model checkpoint (.pt file).')

    # 5. 设备 (CPU/GPU)
    parser.add_argument('--device', type=str, default='cuda:0', 
                        help='Device to run inference on (e.g., cuda:0 or cpu).')

    # 6. Dataloader 参数
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size.')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of workers for dataloader.')
    
    # 7. 图类型前缀
    parser.add_argument('--graph_type', type=str, default='Graph_EHIGN', help='Prefix of graph files.')

    args = parser.parse_args()

    # 打印配置
    print("-" * 40)
    print(f"Data Directory:   {args.data_dir}")
    print(f"Input CSV:        {args.input_csv}")
    print(f"Model Path:       {args.model_path}")
    print(f"Output CSV:       {args.output_csv}")
    print(f"Device:           {args.device}")
    print("-" * 40)

    # 检查路径
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory {args.data_dir} does not exist.")
        exit(1)
    if not os.path.exists(args.input_csv):
        print(f"Error: Input CSV {args.input_csv} does not exist.")
        exit(1)
    if not os.path.exists(args.model_path):
        print(f"Error: Model file {args.model_path} does not exist.")
        exit(1)

    # 读取数据
    print("Loading input CSV...")
    valid_df = pd.read_csv(args.input_csv)

    # 初始化 Dataset (注意 create=False，因为我们是推理，假设图已经生成好了)
    print("Initializing GraphDataset...")
    valid_set = GraphDataset(
        data_dir=args.data_dir, 
        data_df=valid_df, 
        graph_type=args.graph_type, 
        create=False 
    )

    # 初始化 Loader
    valid_loader = DataLoader(
        valid_set, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=collate_fn, 
        num_workers=args.num_workers
    )

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 初始化模型
    # 注意：这里的参数 (35, 17, 256, 3) 必须与训练时的模型架构一致
    print("Loading model...")
    model = DTIPredictor(node_feat_size=35, edge_feat_size=17, hidden_feat_size=256, layer_num=3).to(device)
    
    # 加载权重
    try:
        load_model_dict(model, args.model_path)
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"Error loading model weights: {e}")
        exit(1)

    # 开始推理
    print(f"Starting inference on {len(valid_df)} samples...")
    valid_rmse, valid_pr, pred = val(model, valid_loader, device)

    # 保存结果
    print("Saving results...")
    # 确保预测长度和 DataFrame 长度一致
    if len(pred) == len(valid_df):
        valid_df['affinity_pred'] = pred
        valid_df.to_csv(args.output_csv, index=False)
        print(f"Predictions saved to {args.output_csv}")
        
        # 如果有真实标签（不全是0），打印评估指标
        if valid_rmse > 0 or valid_pr > 0:
            print(f"Validation Metrics: RMSE={valid_rmse:.4f}, Pearson={valid_pr:.4f}")
    else:
        print(f"Error: Prediction count ({len(pred)}) matches dataset size ({len(valid_df)}) mismatch.")
        print("Saving predictions to a separate numpy file for debugging.")
        np.save(args.output_csv + ".npy", pred)