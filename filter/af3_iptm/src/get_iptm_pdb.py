import os
import json
import csv
import warnings
import argparse
import sys
import numpy as np # Optional, but using standard list math here to keep deps low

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
    print("Error: Please install the pymol library first (e.g., conda install -c conda-forge pymol-open-source).")
    sys.exit(1)

def get_chain_info_from_cif(cif_path, binder_chain_id):
    """
    Parses CIF to get:
    1. The ordered list of chain IDs (to map to the JSON matrix).
    2. The sequence of the specific binder chain.
    """
    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure('model', cif_path)
        chain_order = []
        binder_sequence = None
        
        # Iterate through models (usually only one in AF3 prediction files)
        for model in structure:
            for chain in model:
                # Store chain ID to establish order (A, B, C...)
                chain_order.append(chain.id)
                
                # Extract sequence if it's the binder
                if chain.id == binder_chain_id:
                    sequence = []
                    for residue in chain:
                        # Filter for standard residues (ignore water/ligands often marked with 'w' or hetero flags)
                        if residue.id[0] == ' ': 
                            sequence.append(seq1(residue.get_resname()))
                    binder_sequence = "".join(sequence)
            
            # We only need the first model to determine chain order
            break 
            
        return chain_order, binder_sequence
    except Exception as e:
        print(f"  [Biopython Error] {e}")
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
    """
    Calculates MAXIMUM ipTM between binder and list of receptors.
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Check if iptm matrix exists
        if "chain_pair_iptm" not in data:
            print(f"  [Error] 'chain_pair_iptm' key not found in JSON.")
            return None

        matrix = data["chain_pair_iptm"]
        
        # Validation: Matrix dimension must match chain count in CIF
        if len(matrix) != len(chain_order):
            print(f"  [Warning] Mismatch: JSON matrix size ({len(matrix)}) != CIF chain count ({len(chain_order)}).")
            # Fallback: strict mapping might fail, but let's try strict first.
            return None

        # Create a map: ChainID -> Index (e.g., {'A': 0, 'B': 1, 'C': 2})
        chain_map = {cid: i for i, cid in enumerate(chain_order)}

        # Check if needed chains are present
        if binder_chain not in chain_map:
            print(f"  [Error] Binder chain {binder_chain} not found in structure.")
            return None
        
        binder_idx = chain_map[binder_chain]
        scores = []

        for rec_chain in receptor_chains_list:
            if rec_chain in chain_map:
                rec_idx = chain_map[rec_chain]
                # Extract score from matrix
                score = matrix[binder_idx][rec_idx]
                scores.append(score)
            else:
                print(f"  [Warning] Receptor chain {rec_chain} not found in structure. Skipping.")

        if not scores:
            return None

        # CHANGE: Return the maximum score instead of the average
        return max(scores)

    except Exception as e:
        print(f"  [JSON Error] {e}")
        return None

def extract_data_to_csv(root_folder, output_csv_file, binder_chain, receptor_chains_str, pdb_out_dir, threshold, output_map_path=None):
    """
    Main processing function.
    """
    if not os.path.exists(root_folder):
        print(f"Error: Root directory '{root_folder}' does not exist.")
        sys.exit(1)

    # Parse receptor chains (e.g., "B,C" -> ['B', 'C'])
    receptor_chains = [rc.strip() for rc in receptor_chains_str.split(',') if rc.strip()]
    if not receptor_chains:
        print("Error: No receptor chains specified.")
        sys.exit(1)

    if pdb_out_dir and not os.path.exists(pdb_out_dir):
        os.makedirs(pdb_out_dir, exist_ok=True)

    print(f"--- Processing Started ---")
    print(f"Root Directory  : {root_folder}")
    print(f"Binder Chain    : {binder_chain}")
    print(f"Receptor Chains : {receptor_chains}")
    print(f"Output CSV      : {output_csv_file}")
    print(f"ipTM Threshold  : {threshold} (Using MAX ipTM)")
    print("-" * 60) 

    # Launch PyMOL headless
    pymol.finish_launching(['pymol', '-cq'])

    count_success = 0
    count_pdb_saved = 0
    output_map = {}  # iptm csv/pdb id -> prediction job name (identity for AF3)

    try:
        with open(output_csv_file, 'w', newline='', encoding='utf-8') as csvfile:
            csv_writer = csv.writer(csvfile)
            # Header update: avg_iptm -> max_iptm
            csv_writer.writerow(['id', 'max_iptm', f'sequence_binder_{binder_chain}'])

            items = os.listdir(root_folder)
            items.sort()

            for item in items:
                item_path = os.path.join(root_folder, item)
                
                if os.path.isdir(item_path):
                    json_file_path = os.path.join(item_path, f"{item}_summary_confidences.json")
                    cif_file_path = os.path.join(item_path, f"{item}_model.cif")

                    max_iptm_value = None
                    binder_sequence = "N/A"

                    # 1. Parse CIF first to get Chain Order and Sequence
                    if os.path.exists(cif_file_path):
                        chain_order, binder_sequence = get_chain_info_from_cif(cif_file_path, binder_chain)
                        
                        if not binder_sequence:
                            binder_sequence = "Not Found in CIF"
                            
                        # 2. Calculate Max ipTM if JSON exists and Chains are valid
                        if os.path.exists(json_file_path) and chain_order:
                            max_iptm_value = calculate_max_iptm(json_file_path, chain_order, binder_chain, receptor_chains)
                    else:
                        binder_sequence = "CIF Missing"

                    # 3. Write to CSV (Only if calculation succeeded)
                    if max_iptm_value is not None:
                        csv_writer.writerow([item, f"{max_iptm_value}", binder_sequence])
                        output_map[item] = item
                        count_success += 1

                        print(f"ID: {item}")
                        print(f"  > Max ipTM ({binder_chain} vs {receptor_chains}): {max_iptm_value}")
                        
                        # 4. Check Threshold and Save PDB
                        if max_iptm_value > threshold and pdb_out_dir:
                            if os.path.exists(cif_file_path):
                                output_pdb_name = f"{item}.pdb"
                                output_pdb_full_path = os.path.join(pdb_out_dir, output_pdb_name)
                                
                                if save_cif_as_pdb_with_pymol(cif_file_path, output_pdb_full_path):
                                    print(f"  > [SAVED PDB] {output_pdb_name}")
                                    count_pdb_saved += 1
                            else:
                                print(f"  > [SKIP PDB] CIF missing.")
                        else:
                            if pdb_out_dir and max_iptm_value <= threshold:
                                print(f"  > [SKIP PDB] ipTM {max_iptm_value} <= {threshold}")
                        
                        print("-" * 30)
                    else:
                        # Optional: Print error if skipped
                        pass

        print(f"\nProcessing complete.")
        print(f"Records extracted: {count_success}")
        print(f"PDBs saved: {count_pdb_saved}")

        if output_map_path:
            try:
                import json as _json
                tmp_path = output_map_path + ".tmp"
                with open(tmp_path, 'w', encoding='utf-8') as f:
                    _json.dump(output_map, f, indent=2)
                os.replace(tmp_path, output_map_path)
                print(f"Output map saved: {output_map_path} ({len(output_map)} entries)")
            except Exception as e:
                print(f"[Warning] Failed to save output map: {e}")

    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calc Max ipTM for Binder vs Multiple Receptors.")
    
    parser.add_argument('-i', '--input', type=str, required=True, 
                        help='Path to the root directory containing data subfolders.')
    parser.add_argument('-o', '--output', type=str, required=True, 
                        help='Path for the output CSV file.')
    
    # Updated Chain Arguments
    parser.add_argument('--chain', type=str, default='A', 
                        help='Binder Chain ID (e.g., A). Default is A.')
    parser.add_argument('--receptor_chains', type=str, required=True,
                        help='Comma-separated Receptor Chain IDs (e.g., B,C).')
    
    parser.add_argument('--pdb_out_dir', type=str, default=None,
                        help='Directory to save PDB files with ipTM > threshold.')
    parser.add_argument('--threshold', type=float, default=0.8,
                        help='ipTM threshold for saving PDB files. Default is 0.8.')
    parser.add_argument('--output-map', type=str, default=None,
                        help='Path to write the {csv_id: prediction_job} JSON map.')

    args = parser.parse_args()

    extract_data_to_csv(
        args.input,
        args.output,
        args.chain,
        args.receptor_chains,
        args.pdb_out_dir,
        args.threshold,
        output_map_path=args.output_map,
    )