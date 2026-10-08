import os
import json
import argparse
import hashlib

def generate_a3m_for_sequence(sequence, output_path):
    """
    Generates a simple .a3m file for a query sequence.
    Protenix expects a format like:
    >query
    SEQUENCE
    """
    with open(output_path, 'w') as f:
        f.write(">query\n")
        f.write(f"{sequence}\n")

def process_protenix_msa(json_input_dir, msa_output_dir):
    """
    Scans Protenix JSON files and generates dummy MSAs for designed chains.
    For Protenix, we often use precomputed_msa_dir.
    """
    if not os.path.exists(msa_output_dir):
        os.makedirs(msa_output_dir)

    json_files = [f for f in os.listdir(json_input_dir) if f.endswith('.json')]
    
    for json_file in json_files:
        json_path = os.path.join(json_input_dir, json_file)
        with open(json_path, 'r') as f:
            data_list = json.load(f)
        
        updated = False
        for entry in data_list:
            if "sequences" not in entry: continue
            
            for i, seq_entry in enumerate(entry["sequences"]):
                if "proteinChain" in seq_entry:
                    prot = seq_entry["proteinChain"]
                    # If MSA is not present or we want to force generate for designed parts
                    # In this pipeline, Chain 0 (usually the binder 'A') is the designed part
                    if "msa" not in prot:
                        sequence = prot["sequence"]
                        seq_hash = hashlib.md5(sequence.encode()).hexdigest()
                        
                        # Create unique MSA dir for this sequence
                        seq_msa_dir = os.path.join(msa_output_dir, seq_hash)
                        os.makedirs(seq_msa_dir, exist_ok=True)
                        
                        # Generate pairing.a3m and non_pairing.a3m
                        generate_a3m_for_sequence(sequence, os.path.join(seq_msa_dir, "pairing.a3m"))
                        generate_a3m_for_sequence(sequence, os.path.join(seq_msa_dir, "non_pairing.a3m"))
                        
                        # Update JSON to point to this MSA
                        prot["msa"] = {
                            "precomputed_msa_dir": seq_msa_dir,
                            "pairing_db": "uniref100"
                        }
                        updated = True
        
        if updated:
            with open(json_path, 'w') as f:
                json.dump(data_list, f, indent=2)
            print(f"Updated MSA paths in {json_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_dir", required=True, help="Directory containing Protenix input JSONs")
    parser.add_argument("--msa_dir", required=True, help="Directory to store generated .a3m files")
    args = parser.parse_args()
    
    process_protenix_msa(args.json_dir, args.msa_dir)
