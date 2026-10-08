import pandas as pd
import argparse
import os
import sys
import logging
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def get_base_id(filename):
    """Remove file extension and directory to get the base ID for matching.

    Integration patch: molecule ids contain dots (e.g.
    10_15-pep1.R1_0001.R2_0002), where the last ``.R2_0002`` segment looks
    like a file extension to os.path.splitext. Extension-less sources (the
    EHIGN pdbid column) were therefore truncated and the inner merge dropped
    every descendant molecule. Strip only KNOWN structure extensions.
    """
    if pd.isna(filename):
        return ""
    base = os.path.basename(str(filename))
    for ext in (".pdb", ".ent", ".cif", ".pdb.gz", ".cif.gz"):
        if base.lower().endswith(ext):
            return base[:-len(ext)]
    return base

def main():
    parser = argparse.ArgumentParser(description="Merge multiple metrics with dynamic configuration.")
    
    # Explicit inputs for the three main sources
    parser.add_argument('--rosetta', type=str, required=True, help='Path to Rosetta results.')
    parser.add_argument('--ehign', type=str, required=True, help='Path to EHIGN results.')
    parser.add_argument('--summary', type=str, required=True, help='Path to summary (iPTM) results.')
    
    # Configuration
    parser.add_argument('--metrics_config', type=str, required=True, help='JSON string defining metrics and their ranking order.')
    parser.add_argument('--outdir', type=str, default='.', help='Output directory.')
    parser.add_argument('--output_name', type=str, default='merged_metrics.csv', help='Output filename.')

    args = parser.parse_args()

    try:
        metrics_config = json.loads(args.metrics_config)
    except Exception as e:
        logger.error(f"Failed to parse metrics_config JSON: {e}")
        sys.exit(1)

    os.makedirs(args.outdir, exist_ok=True)

    # Map internal keys to actual file paths
    file_map = {
        'rosetta_energy': args.rosetta,
        'affinity': args.ehign,
        'iptm': args.summary
    }

    dfs_to_merge = []
    valid_rank_cols = []

    for metric_key, config in metrics_config.items():
        f_path = file_map.get(metric_key)
        if not f_path or not os.path.exists(f_path):
            logger.warning(f"File for metric '{metric_key}' not found: {f_path}")
            continue

        filename_col = config.get('filename_col')
        value_col = config.get('value_col')
        order = config.get('order', 'ascending') # Default to ascending (lower is better)

        try:
            df = pd.read_csv(f_path)
            if filename_col not in df.columns:
                logger.error(f"Metric '{metric_key}': Column '{filename_col}' not found in {f_path}")
                continue
            if value_col not in df.columns:
                logger.error(f"Metric '{metric_key}': Value column '{value_col}' not found in {f_path}")
                continue

            # Standardize merge ID
            df['merge_id'] = df[filename_col].apply(get_base_id)
            
            # Select essential columns
            keep_cols = ['merge_id', value_col]
            
            # Identify sequence columns
            seq_cols = [c for c in df.columns if 'sequence' in c.lower()]
            for sc in seq_cols:
                # Rename sequence column based on metric key to avoid collisions
                # but keep 'sequence_affinity' as a primary one for EHIGN
                new_sc_name = f"sequence_{metric_key}"
                df = df.rename(columns={sc: new_sc_name})
                keep_cols.append(new_sc_name)
            
            # Calculate rank for this metric
            rank_col = f"rank_{metric_key}"
            df[rank_col] = df[value_col].rank(ascending=(order == 'ascending'))
            valid_rank_cols.append(rank_col)
            keep_cols.append(rank_col)
            
            # Finalize subset for merge
            dfs_to_merge.append(df[list(set(keep_cols))])
            logger.info(f"Loaded {metric_key} from {f_path} ({len(df)} rows)")

        except Exception as e:
            logger.error(f"Error processing {metric_key}: {e}")

    if not dfs_to_merge:
        logger.error("No metrics were successfully loaded. Merge aborted.")
        sys.exit(1)

    # Perform merge
    merged_df = dfs_to_merge[0]
    for i in range(1, len(dfs_to_merge)):
        merged_df = pd.merge(merged_df, dfs_to_merge[i], on='merge_id', how='inner')

    # Ensure total_rank is calculated
    if valid_rank_cols:
        merged_df['total_rank'] = merged_df[valid_rank_cols].sum(axis=1)
        merged_df = merged_df.sort_values('total_rank')
        logger.info(f"Consensus ranking calculated using: {valid_rank_cols}")
    
    output_path = os.path.join(args.outdir, args.output_name)
    merged_df.to_csv(output_path, index=False)
    
    logger.info("-" * 40)
    logger.info(f"Merge successful! Result saved to: {output_path}")
    logger.info(f"Total intersection: {len(merged_df)} entries.")
    logger.info("-" * 40)

if __name__ == "__main__":
    main()
