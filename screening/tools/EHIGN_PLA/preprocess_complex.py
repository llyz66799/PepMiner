# %%
import os
import pickle
import argparse  # 新增：用于解析命令行参数
from rdkit import Chem
import pandas as pd
from tqdm import tqdm
import pymol
from rdkit import RDLogger

# 禁用 RDKit 的部分日志输出
RDLogger.DisableLog('rdApp.*')

# %%

def generate_pocket(data_dir, distance=5):
    """
    使用 PyMOL 提取配体周围指定距离的口袋
    """
    # 检查目录是否存在
    if not os.path.exists(data_dir):
        print(f"Error: Data directory '{data_dir}' does not exist.")
        return

    complex_id = os.listdir(data_dir)
    # 过滤掉非文件夹项（可选，视具体文件结构而定）
    complex_id = [cid for cid in complex_id if os.path.isdir(os.path.join(data_dir, cid))]

    print(f"Start processing {len(complex_id)} complexes for pocket generation...")
    
    # 启动 PyMOL（如果需要在无 GUI 模式下运行，可添加参数）
    # pymol.finish_launching(['pymol', '-c']) 
    
    for cid in tqdm(complex_id, desc="Generating Pockets"):
        complex_dir = os.path.join(data_dir, cid)
        lig_native_path = os.path.join(complex_dir, f"{cid}_ligand.mol2")
        protein_path = os.path.join(complex_dir, f"{cid}_protein.pdb")
        pocket_save_path = os.path.join(complex_dir, f'Pocket_{distance}A.pdb')

        # 如果口袋文件已存在，跳过
        if os.path.exists(pocket_save_path):
            continue
        
        # 检查必要文件是否存在
        if not os.path.exists(protein_path) or not os.path.exists(lig_native_path):
            print(f"Missing protein or ligand file for {cid}, skipping.")
            continue

        try:
            pymol.cmd.reinitialize() # 重置 PyMOL 状态，防止之前的操作干扰
            pymol.cmd.load(protein_path)
            pymol.cmd.remove('resn HOH')
            pymol.cmd.load(lig_native_path)
            pymol.cmd.remove('hydrogens')
            # 选择配体周围 distance 埃范围内的残基
            pymol.cmd.select('Pocket', f'byres {cid}_ligand around {distance}')
            pymol.cmd.save(pocket_save_path, 'Pocket')
            pymol.cmd.delete('all')
        except Exception as e:
            print(f"Error processing {cid} with PyMOL: {e}")

def generate_complex(data_dir, data_df, distance=5, input_ligand_format='mol2'):
    """
    生成 RDKit 可读的 complex pickle 文件
    """
    print(f"Start generating complex pickle files...")
    # 过滤掉数据集中不在文件夹里的条目
    valid_rows = []
    for _, row in data_df.iterrows():
        cid = str(row['pdbid']) # 确保是字符串
        if os.path.exists(os.path.join(data_dir, cid)):
            valid_rows.append(row)
    
    data_df = pd.DataFrame(valid_rows)
    
    pbar = tqdm(total=len(data_df), desc="Pickling Complexes")
    
    for i, row in data_df.iterrows():
        cid = str(row['pdbid'])
        # 注意：这里假设 CSV 中包含 '-logKd/Ki' 列，如果列名不同请修改
        if '-logKd/Ki' in row:
            pKa = float(row['-logKd/Ki'])
        
        complex_dir = os.path.join(data_dir, cid)
        pocket_path = os.path.join(data_dir, cid, f'Pocket_{distance}A.pdb')
        
        # 处理配体文件格式转换
        if input_ligand_format != 'pdb':
            ligand_input_path = os.path.join(data_dir, cid, f'{cid}_ligand.{input_ligand_format}')
            ligand_path = ligand_input_path.replace(f".{input_ligand_format}", ".pdb")
            
            if not os.path.exists(ligand_path):
                # 使用 OpenBabel 转换 (需确保系统安装了 obabel)
                cmd = f'obabel {ligand_input_path} -O {ligand_path} -d 2>/dev/null' # 添加 2>/dev/null 抑制输出
                os.system(cmd)
        else:
            ligand_path = os.path.join(data_dir, cid, f'{cid}_ligand.pdb')

        save_path = os.path.join(complex_dir, f"{cid}.rdkit")
        
        # 如果目标文件已存在，可以选择跳过（根据需求取消注释）
        # if os.path.exists(save_path):
        #     pbar.update(1)
        #     continue

        if not os.path.exists(ligand_path):
            print(f"Ligand PDB not found for {cid}")
            pbar.update(1)
            continue

        ligand = Chem.MolFromPDBFile(ligand_path, removeHs=True)
        if ligand is None:
            print(f"Unable to process ligand of {cid} (RDKit error)")
            pbar.update(1)
            continue

        if not os.path.exists(pocket_path):
            print(f"Pocket file not found for {cid}")
            pbar.update(1)
            continue

        pocket = Chem.MolFromPDBFile(pocket_path, removeHs=True)
        if pocket is None:
            print(f"Unable to process protein pocket of {cid} (RDKit error)")
            pbar.update(1)
            continue

        complex_data = (ligand, pocket)
        with open(save_path, 'wb') as f:
            pickle.dump(complex_data, f)

        pbar.update(1)
    pbar.close()

if __name__ == '__main__':
    # 初始化参数解析器
    parser = argparse.ArgumentParser(description="Generate pocket PDBs and RDKit complex pickles.")

    # 定义参数
    # 1. 数据文件夹路径
    parser.add_argument('--data_dir', type=str, required=True, 
                        help='Path to the directory containing complex folders (e.g., .../output_peptides_...)')
    
    # 2. CSV 文件路径
    parser.add_argument('--csv_path', type=str, required=True, 
                        help='Path to the CSV file containing PDB info (must contain pdbid column)')
    
    # 3. 口袋距离 (默认 5)
    parser.add_argument('--distance', type=float, default=5.0, 
                        help='Distance in Angstroms to define the pocket (default: 5.0)')
    
    # 4. 输入配体格式 (默认 mol2)
    parser.add_argument('--format', type=str, default='mol2', 
                        help='Input ligand file format, e.g., mol2 or sdf (default: mol2)')

    # 解析参数
    args = parser.parse_args()

    # 打印参数确认
    print("Running with arguments:")
    print(f"  Data Directory: {args.data_dir}")
    print(f"  CSV Path:       {args.csv_path}")
    print(f"  Distance:       {args.distance} A")
    print(f"  Ligand Format:  {args.format}")
    print("-" * 30)

    # 读取 CSV
    if os.path.exists(args.csv_path):
        data_df = pd.read_csv(args.csv_path)
        # 简单的列名检查
        if 'pdbid' not in data_df.columns:
             # 尝试处理大小写问题或常见的变体
            if 'PDBID' in data_df.columns:
                data_df.rename(columns={'PDBID': 'pdbid'}, inplace=True)
            else:
                print("Error: CSV file must contain a 'pdbid' column.")
                exit(1)
    else:
        print(f"Error: CSV file not found at {args.csv_path}")
        exit(1)

    # 执行功能函数
    generate_pocket(data_dir=args.data_dir, distance=args.distance)
    generate_complex(data_dir=args.data_dir, data_df=data_df, distance=args.distance, input_ligand_format=args.format)