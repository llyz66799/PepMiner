import os
import json
import csv
import warnings
import argparse
import sys
import glob

# Try importing Biopython
try:
    from Bio.PDB import MMCIFParser
    from Bio.SeqUtils import seq1
    # Ignore non-critical warnings during Biopython parsing
    warnings.filterwarnings("ignore")
except ImportError:
    print("Error: Please install the biopython library first. Run: pip install biopython")
    sys.exit(1)

# Try importing PyMOL
try:
    import pymol
    from pymol import cmd
except ImportError:
    print("Error: Please install the pymol library first.")
    sys.exit(1)

def get_chain_info_from_cif(cif_path, binder_chain_id):
    """Parses CIF to get chain order and sequence of specific binder chain."""
    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure('model', cif_path)
        chain_order = []
        binder_sequence = None
        for model in structure:
            for chain in model:
                chain_order.append(chain.id)
                if chain.id == binder_chain_id:
                    sequence = []
                    for residue in chain:
                        if residue.id[0] == ' ': 
                            sequence.append(seq1(residue.get_resname()))
                    binder_sequence = "".join(sequence)
            break 
        return chain_order, binder_sequence
    except Exception as e:
        return [], None

def save_cif_as_pdb_with_pymol(cif_path, output_pdb_path):
    """Converts CIF to PDB using PyMOL."""
    try:
        cmd.reinitialize()
        cmd.load(cif_path, "structure")
        cmd.save(output_pdb_path, "structure")
        cmd.delete("structure")
        return True
    except Exception as e:
        print(f"  [PyMOL Error] Failed to convert {cif_path}: {e}")
        return False

def calculate_max_iptm(json_path, chain_order, binder_chain, receptor_chains_list):
    """Calculates maximum ipTM between binder and list of receptors from JSON matrix."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if "chain_pair_iptm" not in data:
            return None
        
        matrix = data["chain_pair_iptm"]
        
        if len(matrix) != len(chain_order):
            return None
        
        chain_map = {cid: i for i, cid in enumerate(chain_order)}
        
        if binder_chain not in chain_map:
            return None
        
        binder_idx = chain_map[binder_chain]
        scores = []
        
        for rec_chain in receptor_chains_list:
            if rec_chain in chain_map:
                rec_idx = chain_map[rec_chain]
                score = matrix[binder_idx][rec_idx]
                scores.append(score)
        
        if not scores: return None
        
        return max(scores)
    except Exception:
        return None

def job_from_folder(folder_path):
    """Prediction job name = path component right before 'predictions'."""
    parts = os.path.normpath(folder_path).split(os.sep)
    if "predictions" in parts:
        idx = len(parts) - 1 - parts[::-1].index("predictions")
        if idx > 0:
            return parts[idx - 1]
    return os.path.basename(os.path.dirname(folder_path))


def extract_data_to_csv(root_folder, output_csv_file, binder_chain, receptor_chains_str, pdb_out_dir, threshold, output_map_path=None):
    receptor_chains = [rc.strip() for rc in receptor_chains_str.split(',') if rc.strip()]
    
    if pdb_out_dir and not os.path.exists(pdb_out_dir):
        os.makedirs(pdb_out_dir, exist_ok=True)

    print(f"--- Protenix Processing Started ---")
    
    pymol.finish_launching(['pymol', '-cq'])

    count_dirs_processed = 0
    output_map = {}  # csv id (job_sample_k) -> prediction job
    
    try:
        print("Scanning files...")
        summary_files = glob.glob(os.path.join(root_folder, "**", "predictions", "*_summary_confidence_sample_*.json"), recursive=True)
        
        if not summary_files:
            print("No summary json files found.")
            return

        # Group files by parent directory
        grouped_samples = {}
        for json_path in summary_files:
            parent_dir = os.path.dirname(json_path)
            if parent_dir not in grouped_samples:
                grouped_samples[parent_dir] = []
            grouped_samples[parent_dir].append(json_path)

        print(f"Found {len(summary_files)} files in {len(grouped_samples)} predictions folders.")
        print("Comparing samples within each folder to find the best ipTM...")

        with open(output_csv_file, 'w', newline='', encoding='utf-8') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(['id', 'max_iptm', f'sequence_binder_{binder_chain}'])

            for folder_path, json_list in grouped_samples.items():
                
                best_sample_data = None
                best_iptm = -1.0

                # Find sample with highest ipTM in current folder
                for json_path in json_list:
                    filename = os.path.basename(json_path)
                    sample_id = filename.replace("_summary_confidence_sample_", "_sample_").replace(".json", "")
                    cif_path = os.path.join(folder_path, f"{sample_id}.cif")
                    
                    if not os.path.exists(cif_path):
                        continue

                    chain_order, binder_sequence = get_chain_info_from_cif(cif_path, binder_chain)
                    if not chain_order: 
                        continue
                    
                    max_iptm_value = calculate_max_iptm(json_path, chain_order, binder_chain, receptor_chains)
                    
                    if max_iptm_value is not None:
                        if max_iptm_value > best_iptm:
                            best_iptm = max_iptm_value
                            best_sample_data = {
                                "id": sample_id,
                                "iptm": max_iptm_value,
                                "sequence": binder_sequence,
                                "cif_path": cif_path
                            }

                if best_sample_data:
                    csv_writer.writerow([
                        best_sample_data["id"],
                        f"{best_sample_data['iptm']:.5f}",
                        best_sample_data["sequence"] or "N/A"
                    ])
                    output_map[best_sample_data["id"]] = job_from_folder(folder_path)
                    count_dirs_processed += 1
                    
                    if best_sample_data['iptm'] > threshold and pdb_out_dir:
                        output_pdb_path = os.path.join(pdb_out_dir, f"{best_sample_data['id']}.pdb")
                        save_cif_as_pdb_with_pymol(best_sample_data["cif_path"], output_pdb_path)
                else:
                    pass

        print(f"Done. Processed best samples from {count_dirs_processed} directories.")

        if output_map_path:
            try:
                tmp_path = output_map_path + ".tmp"
                with open(tmp_path, 'w', encoding='utf-8') as f:
                    json.dump(output_map, f, indent=2)
                os.replace(tmp_path, output_map_path)
                print(f"Output map saved: {output_map_path} ({len(output_map)} entries)")
            except Exception as e:
                print(f"[Warning] Failed to save output map: {e}")

    except Exception as e:
        print(f"Critical Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', required=True, help="Root folder containing Protenix outputs")
    parser.add_argument('-o', '--output', required=True, help="Path to output CSV file")
    parser.add_argument('--chain', default='A', help="Chain ID of the binder")
    parser.add_argument('--receptor_chains', required=True, help="Comma-separated chain IDs of the receptors (e.g., 'B,C')")
    parser.add_argument('--pdb_out_dir', default=None, help="Directory to save PDB files (optional)")
    parser.add_argument('--threshold', type=float, default=0.6, help="Minimum ipTM threshold to save PDB")
    parser.add_argument('--output-map', default=None, help="Path to write the {csv_id: prediction_job} JSON map")

    args = parser.parse_args()

    extract_data_to_csv(args.input, args.output, args.chain, args.receptor_chains, args.pdb_out_dir, args.threshold, output_map_path=args.output_map)
    
