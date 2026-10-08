import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from umap import UMAP
import argparse
import sys
import os
import logging
import warnings

# 忽略 UMAP 和 KMeans 相关的警告
warnings.filterwarnings('ignore')

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ==========================================
# 全局绘图样式配置
# ==========================================
GLOBAL_ALPHA = 0.85
EDGE_COLOR = "black"
LINEWIDTH = 1.2
SCATTER_AREA = 150  # 散点图的面积
STRIP_DIAMETER = np.sqrt(SCATTER_AREA)  # 严格换算：Stripplot的直径

plt.rcParams.update({
    'font.size': 14,
    'axes.labelweight': 'normal',
    'axes.titleweight': 'normal',
    'font.family': 'sans-serif'
})

# ==========================================
# 序列编码逻辑 (BLOSUM62)
# ==========================================
AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY'

BLOSUM_DATA = [
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -3],
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],
    [-3, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7]
]

BLOSUM_DICT = {aa: np.array(BLOSUM_DATA[i]) for i, aa in enumerate(AA_ORDER)}
ZEROS_VEC = np.zeros(20, dtype=float)

def get_blosum_encoding(sequence, max_len):
    encoding =[]
    seq = str(sequence).upper().strip()
    for aa in seq:
        encoding.append(BLOSUM_DICT.get(aa, ZEROS_VEC))
    curr_len = len(encoding)
    if curr_len < max_len:
        encoding.extend([ZEROS_VEC] * (max_len - curr_len))
    elif curr_len > max_len:
        encoding = encoding[:max_len]
    return np.concatenate(encoding) if encoding else np.zeros(max_len * 20)

def main():
    parser = argparse.ArgumentParser(description="Protein Clustering: PCA + K-Means + UMAP")
    parser.add_argument('input_file', type=str, help="Input CSV file path")
    parser.add_argument('--seq_col', type=str, default='sequence', help="Column name for protein sequences")
    parser.add_argument('--rank_col', type=str, default='total_rank', help="Column name for rank/activity")
    parser.add_argument('--output_dir', type=str, default='', help="Output directory")
    parser.add_argument('--min_k', type=int, default=2, help="Minimum clusters to evaluate")
    parser.add_argument('--max_k', type=int, default=12, help="Maximum clusters to evaluate")
    parser.add_argument('--fixed_k', type=int, default=None, help="Use a fixed K value instead of Silhouette optimization")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if not args.output_dir:
        args.output_dir = os.path.dirname(args.input_file)
    os.makedirs(args.output_dir, exist_ok=True)

    logger.info(f"Loading data from {args.input_file}")
    df = pd.read_csv(args.input_file).dropna(subset=[args.seq_col])
    df = df[df[args.seq_col].str.strip().str.len() > 0].copy()
    
    # 1. Encoding
    max_seq_len = int(df[args.seq_col].apply(len).max())
    X = np.array([get_blosum_encoding(s, max_seq_len) for s in df[args.seq_col]])
    
    # 2. PCA 降维
    logger.info("Running PCA...")
    pca = PCA(n_components=min(50, len(df)-1), random_state=args.seed)
    X_pca = pca.fit_transform(X)
    
    num_unique = len(np.unique(X, axis=0))

    # 3. K-selection (基于 PCA 数据进行 K-Means)
    best_k = 1
    # integration patch: silhouette needs 2 <= k <= n_samples-1, so only search
    # for k when the pool can actually support at least two clusters
    if num_unique > 1 and len(df) >= 3:
        if args.fixed_k:
            best_k = min(args.fixed_k, num_unique)
            logger.info(f"Using fixed K={best_k}")
        else:
            logger.info("Finding optimal K via Silhouette on PCA data...")
            best_score = -1
            for k in range(args.min_k, min(args.max_k, num_unique) + 1):
                km = KMeans(n_clusters=k, random_state=args.seed, n_init=10)
                labels = km.fit_predict(X_pca)
                score = silhouette_score(X_pca, labels)
                if score > best_score:
                    best_score, best_k = score, k
            logger.info(f"Optimal K found: {best_k}")
    
    # 执行最终聚类
    kmeans_final = KMeans(n_clusters=best_k, random_state=args.seed, n_init=10)
    df['Cluster'] = kmeans_final.fit_predict(X_pca)
    
    # 4. UMAP 投影
    # Integration patch: UMAP's spectral initialisation needs more samples than
    # embedding components (eigsh k >= N for tiny candidate sets) - skip the
    # embedding gracefully when the pool is too small for it to be meaningful.
    if len(df) >= 5:
        logger.info("Running UMAP projection...")
        umap_model = UMAP(n_neighbors=min(15, len(df) - 1), min_dist=0.3,
                          random_state=args.seed, metric='cosine')
        X_umap = umap_model.fit_transform(X_pca)
        df['UMAP1'], df['UMAP2'] = X_umap[:, 0], X_umap[:, 1]
    else:
        logger.warning(f"Only {len(df)} samples - skipping UMAP embedding "
                       f"(plot falls back to the rank distribution panel)")

    # 保存结果
    output_csv = os.path.join(args.output_dir, "kmeans_umap_results.csv")
    df.to_csv(output_csv, index=False)
    logger.info(f"Results saved to {output_csv}")

    # ==========================================
    # 5. 可视化绘制
    # ==========================================
    logger.info("Generating plots...")
    unique_clusters = sorted(df['Cluster'].unique())
    cluster_colors = sns.color_palette("husl", len(unique_clusters))
    color_dict = {c: cluster_colors[i] for i, c in enumerate(unique_clusters)}

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))

    # --- 左图: UMAP 聚类图 ---
    if 'UMAP1' in df.columns:
        sns.scatterplot(
            data=df, x='UMAP1', y='UMAP2',
            hue='Cluster', palette=color_dict,
            s=SCATTER_AREA,  # 使用固定面积，抛弃根据活性改变大小
            alpha=GLOBAL_ALPHA, edgecolor=EDGE_COLOR, linewidth=LINEWIDTH,
            ax=axes[0]
        )
        axes[0].set_xlabel("UMAP Dimension 1", fontsize=18)
        axes[0].set_ylabel("UMAP Dimension 2", fontsize=18)
        axes[0].set_title(f"K-Means Clustering (K={best_k}) - UMAP Projection", fontsize=20, pad=20)

        # 调整图例位置
        axes[0].legend(title="Cluster ID", bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False, markerscale=1.0)
    else:
        # integration patch: no UMAP embedding for tiny candidate sets
        axes[0].axis('off')
        axes[0].text(0.5, 0.5, f"UMAP skipped\n({len(df)} candidates)",
                     ha='center', va='center', fontsize=20)

    # --- 右图: 簇内 Rank 分布图 ---
    if args.rank_col in df.columns:
        df[args.rank_col] = pd.to_numeric(df[args.rank_col], errors='coerce')
        
        sns.stripplot(
            data=df, x='Cluster', y=args.rank_col, order=unique_clusters,
            hue='Cluster', palette=color_dict, marker='o',
            size=STRIP_DIAMETER, jitter=0.25, # 固定精确大小，与左图完全一致
            alpha=GLOBAL_ALPHA, edgecolor=EDGE_COLOR, linewidth=LINEWIDTH, 
            ax=axes[1], zorder=2, legend=False
        )
        
        axes[1].invert_yaxis() 
        axes[1].set_xlabel("K-Means Cluster ID", fontsize=18)
        axes[1].set_ylabel("Selected Sum Rank", fontsize=18)
        axes[1].set_title(f"{args.rank_col} Distribution by Cluster", fontsize=20, pad=20)

    # --- 细节美化 ---
    for ax in axes:
        for spine in['top', 'right']: 
            ax.spines[spine].set_visible(False)
        for spine in['left', 'bottom']: 
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_linewidth(2.5)
        ax.tick_params(width=2.5, labelsize=15, length=6)

    plt.tight_layout()
    output_img = os.path.join(args.output_dir, "kmeans_umap_analysis_report.png")
    plt.savefig(output_img, dpi=300, transparent=True, bbox_inches='tight')
    logger.info("K-Means UMAP Analysis Completed Successfully.")

if __name__ == "__main__":
    main()