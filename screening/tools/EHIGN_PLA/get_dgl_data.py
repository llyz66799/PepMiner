import pandas as pd
import os
import glob
import argparse

def filter_dgl_files(input_csv_file, base_directory, output_with_dgl_file, output_without_dgl_file):
    """
    Filter CSV data based on the existence of .dgl files in subdirectories.
    """
    # Check if input file exists
    if not os.path.exists(input_csv_file):
        print(f"Error: Input CSV file '{input_csv_file}' not found.")
        return

    # Check if base directory exists
    if not os.path.exists(base_directory):
        print(f"Error: Base directory '{base_directory}' not found.")
        return

    try:
        # Read CSV file into pandas DataFrame
        df = pd.read_csv(input_csv_file)
        print(f"Successfully read CSV, total {len(df)} rows.")
        
        # Check for 'pdbid' column
        # Logic to handle case-sensitivity (e.g., PDBID or pdbid)
        if 'pdbid' not in df.columns:
            # Try to find matching column names ignoring case
            possible_cols = [c for c in df.columns if c.lower() == 'pdbid']
            if possible_cols:
                df.rename(columns={possible_cols[0]: 'pdbid'}, inplace=True)
            else:
                print("Error: 'pdbid' column missing in CSV file.")
                return

    except Exception as e:
        print(f"An error occurred while reading the CSV file: {e}")
        return

    # Create two lists to store categorized rows
    rows_with_dgl = []
    rows_without_dgl = []

    print(f"Scanning directory: {base_directory} ...")

    # Iterate through each row in the DataFrame
    for index, row in df.iterrows():
        # Get pdbid from the row
        pdbid = row['pdbid']
        
        # Construct the target folder path to check
        target_directory = os.path.join(base_directory, str(pdbid))
        
        # Construct wildcard path for searching .dgl files
        dgl_file_pattern = os.path.join(target_directory, '*.dgl')
        
        # Use glob to find matching files. If the list is not empty, the file exists.
        if glob.glob(dgl_file_pattern):
            rows_with_dgl.append(row)
        else:
            rows_without_dgl.append(row)

    # --- Save Results ---
    
    # 1. Handle records WITH .dgl files
    if rows_with_dgl:
        df_with_dgl = pd.DataFrame(rows_with_dgl)
        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(output_with_dgl_file)), exist_ok=True)
        
        df_with_dgl.to_csv(output_with_dgl_file, index=False)
        print(f"\n[DGL Found] Found {len(df_with_dgl)} records.")
        print(f"  -> Saved to: {output_with_dgl_file}")
    else:
        print(f"\n[DGL Found] No records found.")

    # 2. Handle records WITHOUT .dgl files
    if rows_without_dgl:
        df_without_dgl = pd.DataFrame(rows_without_dgl)
        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(output_without_dgl_file)), exist_ok=True)
        
        df_without_dgl.to_csv(output_without_dgl_file, index=False)
        print(f"\n[DGL Missing] Found {len(df_without_dgl)} records.")
        print(f"  -> Saved to: {output_without_dgl_file}")
    else:
        print(f"\n[DGL Missing] No records found (all entries have .dgl files).")

    print("\nProcessing complete.")

if __name__ == '__main__':
    # Initialize argument parser
    parser = argparse.ArgumentParser(description="Split CSV based on existence of .dgl files in subdirectories.")

    # 1. Input CSV file
    parser.add_argument('--input_csv', type=str, required=True, 
                        help='Path to the input CSV file containing pdbid.')

    # 2. Base folder path
    parser.add_argument('--base_dir', type=str, required=True, 
                        help='Base directory containing PDB subfolders (e.g., .../pdb_process).')

    # 3. Output file name (DGL Found)
    parser.add_argument('--output_found', type=str, default='output_with_dgl.csv', 
                        help='Output CSV path for entries WITH .dgl files (default: output_with_dgl.csv).')

    # 4. Output file name (DGL Missing)
    parser.add_argument('--output_missing', type=str, default='output_no_dgl.csv', 
                        help='Output CSV path for entries WITHOUT .dgl files (default: output_no_dgl.csv).')

    args = parser.parse_args()

    # Print configuration
    print("-" * 40)
    print(f"Input CSV:      {args.input_csv}")
    print(f"Base Directory: {args.base_dir}")
    print(f"Output (Found): {args.output_found}")
    print(f"Output (Miss):  {args.output_missing}")
    print("-" * 40)

    # Execute main function
    filter_dgl_files(
        input_csv_file=args.input_csv,
        base_directory=args.base_dir,
        output_with_dgl_file=args.output_found,
        output_without_dgl_file=args.output_missing
    )