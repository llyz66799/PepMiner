import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN
from umap import UMAP
import argparse
import sys
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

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
    encoding = []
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
    parser = argparse.ArgumentParser(description="Protein Clustering: HDBSCAN + UMAP")
    parser.add_argument('input_file', type=str)
    parser.add_argument('--seq_col', type=str, default='sequence')
    parser.add_argument('--rank_col', type=str, default='total_rank')
    parser.add_argument('--output_dir', type=str)
    parser.add_argument('--min_k', type=int, default=2)
    parser.add_argument('--max_k', type=int, default=12) # Added for pipeline compatibility
    parser.add_argument('--fixed_k', type=int, default=None) # Added for pipeline compatibility
    parser.add_argument('--jitter_scale', type=float, default=0.03) # Added for pipeline compatibility
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if not args.output_dir:
        args.output_dir = os.path.dirname(args.input_file)
    os.makedirs(args.output_dir, exist_ok=True)

    logger.info(f"Loading data from {args.input_file}")
    df = pd.read_csv(args.input_file).dropna(subset=[args.seq_col])
    df = df[df[args.seq_col].str.strip().str.len() > 0]
    
    # Encoding & PCA
    max_seq_len = int(df[args.seq_col].apply(len).max())
    X = np.array([get_blosum_encoding(s, max_seq_len) for s in df[args.seq_col]])
    n_pca = min(50, X.shape[0], X.shape[1])
    X_pca = PCA(n_components=n_pca, random_state=args.seed).fit_transform(X)

    # HDBSCAN Logic
    m_size = max(5, args.min_k * 5) 
    hdb = HDBSCAN(min_cluster_size=m_size, min_samples=5)
    df['Cluster'] = hdb.fit_predict(X_pca).astype(int)
    num_real_clusters = len([c for c in df['Cluster'].unique() if c != -1])

    # UMAP Logic
    # Integration patch: UMAP's spectral initialisation needs more samples than
    # embedding components (eigsh k >= N for tiny candidate sets) - skip the
    # embedding gracefully when the pool is too small for it to be meaningful.
    if len(df) >= 5:
        umap_op = UMAP(n_neighbors=min(30, len(df) - 1), min_dist=0.3, n_components=2,
                       random_state=args.seed, metric='cosine')
        X_umap = umap_op.fit_transform(X_pca)
        df['UMAP1'], df['UMAP2'] = X_umap[:, 0], X_umap[:, 1]
    else:
        logger.warning(f"Only {len(df)} samples - skipping UMAP embedding")

    # Save CSV
    df.to_csv(os.path.join(args.output_dir, "hdbscan_results.csv"), index=False)

    # Plotting
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    palette = sns.color_palette("husl", num_real_clusters)
    cluster_colors = {c: palette[i] for i, c in enumerate(sorted([u for u in df['Cluster'].unique() if u != -1]))}
    cluster_colors[-1] = "#E0E0E0"

    if 'UMAP1' in df.columns:
        sns.scatterplot(
            ax=axes[0], data=df, x='UMAP1', y='UMAP2', hue='Cluster',
            palette=cluster_colors, s=100, alpha=0.7, edgecolor='w', linewidth=0.5
        )
        axes[0].set_title(f"UMAP Projection of Protein Clusters\n(HDBSCAN, n_clusters={num_real_clusters})", fontsize=15, fontweight='bold', pad=15)
        axes[0].set_xlabel("UMAP Dimension 1")
        axes[0].set_ylabel("UMAP Dimension 2")
        axes[0].legend(title="Cluster ID", bbox_to_anchor=(1.02, 1), loc='upper left')
    else:
        # integration patch: no UMAP embedding for tiny candidate sets
        axes[0].axis('off')
        axes[0].text(0.5, 0.5, f"UMAP skipped\n({len(df)} candidates)",
                     ha='center', va='center', fontsize=18)

    if args.rank_col in df.columns:
        df[args.rank_col] = pd.to_numeric(df[args.rank_col], errors='coerce')
        sns.swarmplot(ax=axes[1], data=df, x='Cluster', y=args.rank_col, hue='Cluster', palette=cluster_colors, size=4)
        axes[1].invert_yaxis()
        axes[1].set_title(f"Distribution of {args.rank_col} by Cluster", fontsize=15, fontweight='bold', pad=15)
        if axes[1].get_legend(): axes[1].get_legend().remove()

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "hdbscan_analysis_report.png"), dpi=300)
    logger.info("HDBSCAN Analysis Completed Successfully.")

if __name__ == "__main__":
    main()