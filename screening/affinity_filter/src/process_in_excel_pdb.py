import os
import pandas as pd
import pymol
import argparse
import logging
import sys
from pymol import cmd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def process_pdb_files(pdb_folder, output_parent_folder, csv_output_path='pdb_info.csv', ligand_chain='A'):
    """
    Scans PDB directory, processes structures, extracts ligand sequences, 
    and generates a summary CSV file.
    """
    if not os.path.exists(pdb_folder):
        logger.error(f"Input PDB directory '{pdb_folder}' does not exist.")
        return

    if not os.path.exists(output_parent_folder):
        os.makedirs(output_parent_folder)
        logger.info(f"Created output directory: {output_parent_folder}")

    try:
        pdb_files = [f for f in os.listdir(pdb_folder) if f.endswith('.pdb')]
        if not pdb_files:
            logger.error(f"No .pdb files found in '{pdb_folder}'.")
            return
        pdb_ids = [os.path.splitext(f)[0] for f in pdb_files]
        logger.info(f"Found {len(pdb_ids)} PDB files in '{pdb_folder}'.")
    except Exception as e:
        logger.error(f"Error reading file list: {e}")
        return

    # Initialize PyMOL (headless mode)
    try:
        pymol.finish_launching(['pymol', '-qc']) 
    except Exception:
        pass

    csv_data_list = []

    for pdb_id in pdb_ids:
        pdb_file_path = os.path.join(pdb_folder, f"{pdb_id}.pdb")

        if not os.path.exists(pdb_file_path):
            logger.warning(f"PDB file '{pdb_file_path}' not found, skipping.")
            continue

        logger.info(f"Processing {pdb_id} (Ligand Chain: {ligand_chain})")

        base_name = f"{pdb_id}"
        specific_output_folder = os.path.join(output_parent_folder, base_name)
        if not os.path.exists(specific_output_folder):
            os.makedirs(specific_output_folder)

        cmd.reinitialize()

        current_data = {
            'pdbid': pdb_id, 
            '-logKd/Ki': 0, 
            'sequence': '' 
        }

        try:
            cmd.load(pdb_file_path, pdb_id)

            ligand_pdb_path = os.path.join(specific_output_folder, f"{base_name}_ligand.pdb")
            protein_pdb_path = os.path.join(specific_output_folder, f"{base_name}_protein.pdb")
            ligand_mol2_path = os.path.join(specific_output_folder, f"{base_name}_ligand.mol2")

            # 1. Select ligand chain and exclude water
            selection_ligand = f"(chain {ligand_chain}) and (not resn HOH)"
            
            if cmd.count_atoms(selection_ligand) == 0:
                logger.warning(f"Chain {ligand_chain} not found in {pdb_id}, skipping.")
                continue

            cmd.select("ligand_sel", selection_ligand)
            
            # Extract ligand sequence
            try:
                fasta_str = cmd.get_fastastr("ligand_sel")
                # Remove FASTA header and join lines
                sequence_lines = fasta_str.split('\n')[1:] 
                sequence = "".join(sequence_lines).strip()
                current_data['sequence'] = sequence
                logger.info(f"  Extracted sequence (Length: {len(sequence)})")
            except Exception as seq_err:
                logger.error(f"  Error extracting sequence: {seq_err}")
                current_data['sequence'] = "ERROR"

            # Save ligand structure
            cmd.save(ligand_pdb_path, "ligand_sel")
            cmd.save(ligand_mol2_path, "ligand_sel") # Mol2 for EHIGN input

            # 2. Select protein (remaining chains) and save
            selection_protein = f"(not chain {ligand_chain}) and (not resn HOH)"
            cmd.select("protein_sel", selection_protein)
            cmd.save(protein_pdb_path, "protein_sel")

            csv_data_list.append(current_data)

        except Exception as e:
            logger.error(f"  Error processing {pdb_id}: {e}")
        
        finally:
            cmd.delete("all")

    cmd.quit()

    if csv_data_list:
        output_df = pd.DataFrame(csv_data_list)
        try:
            output_df.to_csv(csv_output_path, index=False)
            logger.info(f"Generated summary file: {csv_output_path}")
        except Exception as e:
            logger.error(f"Failed to save CSV file: {e}")
    else:
        logger.warning("No data processed, CSV not generated.")

    logger.info("Processing complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process PDB files for EHIGN: Split chains, remove water, extract sequence.")
    parser.add_argument('--input_dir', type=str, required=True, help='Input directory containing raw PDB files.')
    parser.add_argument('--output_dir', type=str, required=True, help='Parent directory for processed outputs.')
    parser.add_argument('--csv_path', type=str, default='pdb_info.csv', help='Path for output summary CSV.')
    parser.add_argument('--chain', type=str, default='A', help='Ligand Chain ID.')

    args = parser.parse_args()

    logger.info("-" * 40)
    logger.info(f"Input:  {args.input_dir}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"CSV:    {args.csv_path}")
    logger.info(f"Chain:  {args.chain}")
    logger.info("-" * 40)

    process_pdb_files(
        pdb_folder=args.input_dir, 
        output_parent_folder=args.output_dir,
        csv_output_path=args.csv_path,
        ligand_chain=args.chain
    )
