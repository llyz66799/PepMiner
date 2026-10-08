import json
import os
import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="Extract MSA from AF3 JSON to a3m files and generate an updated JSON.")
    parser.add_argument("--input_json", required=True, help="Path to the input AF3 _data.json file.")
    parser.add_argument("--output_dir", required=True, help="Directory to save the .a3m files (e.g., ./msas).")
    parser.add_argument("--protein_name", required=True, help="Protein ID used for naming output files.")
    
    args = parser.parse_args()

    # 1. Validate input file
    if not os.path.exists(args.input_json):
        print(f"Error: Input file {args.input_json} not found.")
        sys.exit(1)

    # 2. Ensure output directory exists
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)

    # 3. Load JSON data
    try:
        with open(args.input_json, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON: {e}")
        sys.exit(1)

    # Normalize data structure to a list
    sequences = []
    if isinstance(data, list):
        sequences = data
    elif isinstance(data, dict) and "sequences" in data:
        sequences = data["sequences"]
    else:
        sequences = [data]

    # 4. Extract MSAs and update JSON structure
    extracted_count = 0
    
    for item in sequences:
        # Process only items containing protein data
        if "protein" in item:
            protein_data = item["protein"]
            chain_id = protein_data.get("id", "unknown")
            
            # Retrieve MSA content
            paired_msa = protein_data.get("pairedMsa", "")
            unpaired_msa = protein_data.get("unpairedMsa", "")
            
            # Track if any MSA was saved for this chain
            chain_has_msa = False

            # --- Handle Unpaired MSA ---
            if unpaired_msa and unpaired_msa.strip():
                # Define output filename and path for Unpaired
                output_filename_unpaired = f"{args.protein_name}_chain_{chain_id}_unpaired.a3m"
                output_path_unpaired = os.path.join(args.output_dir, output_filename_unpaired)

                # Write Unpaired MSA to .a3m file
                with open(output_path_unpaired, 'w') as out_f:
                    out_f.write(unpaired_msa)
                
                print(f"Successfully saved: {output_path_unpaired}")

                # Update JSON Structure for Unpaired
                if "unpairedMsa" in protein_data:
                    del protein_data["unpairedMsa"]
                
                # --- 修改处：使用 os.path.abspath 获取绝对路径 ---
                protein_data["unpairedMsaPath"] = os.path.abspath(output_path_unpaired)
                
                chain_has_msa = True

            # --- Handle Paired MSA ---
            if paired_msa and paired_msa.strip():
                # Define output filename and path for Paired
                output_filename_paired = f"{args.protein_name}_chain_{chain_id}_paired.a3m"
                output_path_paired = os.path.join(args.output_dir, output_filename_paired)

                # Write Paired MSA to .a3m file
                with open(output_path_paired, 'w') as out_f:
                    out_f.write(paired_msa)
                
                print(f"Successfully saved: {output_path_paired}")

                # Update JSON Structure for Paired
                if "pairedMsa" in protein_data:
                    del protein_data["pairedMsa"]
                
                # --- 修改处：使用 os.path.abspath 获取绝对路径 ---
                protein_data["pairedMsaPath"] = os.path.abspath(output_path_paired)

                chain_has_msa = True

            if chain_has_msa:
                extracted_count += 1
            else:
                print(f"Warning: No MSA content for Chain {chain_id}")

    if extracted_count == 0:
        print(f"No valid protein chains with MSA found in {args.input_json}")
    else:
        # 5. Save the updated JSON file
        # Determine parent directory of output_dir
        output_dir_clean = os.path.normpath(args.output_dir)
        parent_dir = os.path.dirname(output_dir_clean)
        if not parent_dir: 
            parent_dir = "."

        new_json_filename = f"{args.protein_name}_msa.json"
        new_json_path = os.path.join(parent_dir, new_json_filename)

        try:
            with open(new_json_path, 'w') as json_f:
                json.dump(data, json_f, indent=4)
            
            # 为了方便确认，打印一下生成的 JSON 文件路径的绝对路径
            print(f"Successfully generated updated JSON: {os.path.abspath(new_json_path)}")
        except Exception as e:
            print(f"Error saving new JSON: {e}")

if __name__ == "__main__":
    main()