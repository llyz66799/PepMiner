import csv
import os
import argparse
import functools
import statistics
import logging
import sys
import traceback
from Bio import PDB
from concurrent.futures import ProcessPoolExecutor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def init_pyrosetta_worker():
    """Worker initialization for PyRosetta."""
    try:
        import pyrosetta
        pyrosetta.init(' '.join([
            '-mute', 'all',
            '-use_input_sc',
            '-ignore_unrecognized_res',
            '-ignore_zero_occupancy', 'false',
            '-load_PDB_components', 'false',
            '-relax:default_repeats', '1', 
            '-no_fconfig',
            '-use_terminal_residues', 'true',
            '-in:file:silent_struct_type', 'binary',
            '-ex1', '-ex2aro' 
        ]))
    except ImportError:
        logger.error("PyRosetta not found. Ensure the correct conda environment is active.")


def extract_first_model_and_save(input_path, output_path):
    """Extract first model and identify receptor/ligand chains based on length."""
    try:
        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure("complex", input_path)
        if len(structure) == 0:
            return 0, None, None
            
        first_model = structure[0]

        chain_lengths = {}
        for chain in first_model:
            chain_id = chain.get_id()
            # Only count standard amino acids
            residues = [res for res in chain if PDB.is_aa(res, standard=True)]
            if len(residues) > 0:
                chain_lengths[chain_id] = len(residues)

        chain_count = len(chain_lengths)
        if chain_count < 2:
            logger.warning(f"File {input_path} has fewer than 2 protein chains.")
            return chain_count, None, None

        # Sort chains by length: shortest is assumed to be the ligand
        sorted_chains = sorted(chain_lengths.items(), key=lambda x: x[1])
        ligand_chain_ids = [sorted_chains[0][0]]
        receptor_chain_ids = [item[0] for item in sorted_chains[1:]]

        io = PDB.PDBIO()
        io.set_structure(first_model)
        io.save(output_path)
        
        return chain_count, ligand_chain_ids, receptor_chain_ids
    except Exception as e:
        logger.error(f"Error in extract_first_model for {input_path}: {e}")
        return 0, None, None


def pyrosetta_interface_energy(pose, receptor_chains, ligand_chains):
    """Calculate dG_separated using InterfaceAnalyzerMover."""
    import pyrosetta
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

    try:
        # Integration patch: PyRosetta 2026 removed the set_interface(str)
        # overload, and the DockingPartners route silently yields an empty
        # interface in this build (dG=0.0). Set the interface by the fold-tree
        # jump that connects a ligand chain to the receptor instead.
        ligand_set = set(ligand_chains)
        fold_tree = pose.fold_tree()
        jump_id = None
        for j in range(1, fold_tree.num_jump() + 1):
            up_chain = pose.pdb_info().chain(fold_tree.upstream_jump_residue(j))
            down_chain = pose.pdb_info().chain(fold_tree.downstream_jump_residue(j))
            if up_chain in ligand_set or down_chain in ligand_set:
                jump_id = j
                break
        if jump_id is None:
            logger.error(f"No fold-tree jump connects ligand chains {ligand_chains}")
            return 9999.0

        mover = InterfaceAnalyzerMover()
        mover.set_interface_jump(jump_id)
        mover.set_pack_separated(True)
        mover.set_scorefunction(pyrosetta.create_score_function('ref2015'))
        mover.apply(pose)
        return pose.cache.get('dG_separated', 9999.0)
    except Exception as e:
        logger.error(f"Error calculating interface energy: {e}")
        return 9999.0


def compute_binding_energy(filename, input_dir, output_pdb_dir, max_iter, n_repeats):
    """Worker function for Rosetta FastRelax and Energy Calculation."""
    import pyrosetta
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.pack.task import TaskFactory, operation
    from pyrosetta.rosetta.core.select.residue_selector import ChainSelector, NeighborhoodResidueSelector
    
    input_pdb_path = os.path.join(input_dir, filename)
    temp_clean_path = os.path.join(output_pdb_dir, f"temp_{filename}")
    final_best_pdb_path = os.path.join(output_pdb_dir, filename)

    try:
        chain_num, pep_chains, rec_chains = extract_first_model_and_save(input_pdb_path, temp_clean_path)

        if pep_chains is None or rec_chains is None:
            if os.path.exists(temp_clean_path): os.remove(temp_clean_path)
            return None

        pose = pyrosetta.pose_from_pdb(temp_clean_path)
        initial_energy = pyrosetta_interface_energy(pose.clone(), rec_chains, pep_chains)
        logger.info(f"[{filename}] Ligand:{pep_chains} Rec:{rec_chains} | Init dG: {initial_energy:.2f}")

        # Local Interface Relax Protocol
        scorefxn = pyrosetta.create_score_function('ref2015')
        fast_relax = FastRelax()
        fast_relax.set_scorefxn(scorefxn)
        fast_relax.max_iter(max_iter)

        # Smart residue selection around interface
        lig_chains_str = ','.join(pep_chains)
        lig_sel = ChainSelector(lig_chains_str)
        
        nbr_sel = NeighborhoodResidueSelector()
        nbr_sel.set_focus_selector(lig_sel)
        nbr_sel.set_distance(8.0)
        nbr_sel.set_include_focus_in_subset(True)

        tf = TaskFactory()
        tf.push_back(operation.InitializeFromCommandline())
        tf.push_back(operation.RestrictToRepacking()) 
        fast_relax.set_task_factory(tf)

        def get_movemap(current_pose):
            mm = pyrosetta.rosetta.core.kinematics.MoveMap()
            mm.set_jump(True)
            nbr_vector = nbr_sel.apply(current_pose)
            for j in range(1, current_pose.total_residue() + 1):
                if nbr_vector[j]:
                    mm.set_bb(j, True)
                    mm.set_chi(j, True)
                else:
                    mm.set_bb(j, False)
                    mm.set_chi(j, False)
            return mm

        relaxed_energies = []
        best_energy = float('inf')
        best_pose = None

        for i in range(n_repeats):
            work_pose = pose.clone()
            fast_relax.set_movemap(get_movemap(work_pose))
            fast_relax.apply(work_pose)
            
            dg = pyrosetta_interface_energy(work_pose, rec_chains, pep_chains)
            relaxed_energies.append(dg)
            
            if dg < best_energy:
                best_energy = dg
                best_pose = work_pose.clone()

        avg_energy = statistics.mean(relaxed_energies) if relaxed_energies else 9999.0
        min_energy = min(relaxed_energies) if relaxed_energies else 9999.0

        logger.info(f"[{filename}] Relaxed: {[round(e,2) for e in relaxed_energies]} | Best: {min_energy:.2f}")

        if best_pose is not None:
            best_pose.dump_pdb(final_best_pdb_path)

        if os.path.exists(temp_clean_path):
            os.remove(temp_clean_path)

        result_dict = {
            'PDB File': filename,
            'Initial Energy': initial_energy,
            'Relaxed Energy (Mean)': avg_energy,
            'Relaxed Energy (Min)': min_energy,
            'Receptor Chains': ''.join(rec_chains),
            'Ligand Chains': ''.join(pep_chains)
        }
        for idx, val in enumerate(relaxed_energies):
            result_dict[f'Relaxed Energy (Run {idx+1})'] = val
            
        return result_dict

    except Exception as e:
        logger.error(f"Error processing {filename}: {e}\n{traceback.format_exc()}")
        if os.path.exists(temp_clean_path): os.remove(temp_clean_path)
        return None


def main():
    parser = argparse.ArgumentParser(description="Calculate binding energy with Local Interface FastRelax.")
    parser.add_argument('--input_dir', type=str, required=True, help='Input PDB directory.')
    parser.add_argument('--output_pdb_dir', type=str, required=True, help='Output PDB directory.')
    parser.add_argument('--output_csv', type=str, default='binding_energies_stats.csv', help='Output CSV path.')
    parser.add_argument('--num_workers', type=int, default=16, help='Number of parallel processes.')
    parser.add_argument('--max_iter', type=int, default=1000, help='Max iterations for FastRelax.')
    parser.add_argument('--n_repeats', type=int, default=3, help='Number of independent relax runs per structure.')

    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        logger.error(f"Input directory {args.input_dir} does not exist.")
        sys.exit(1)

    os.makedirs(args.output_pdb_dir, exist_ok=True)

    all_pdb_files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(".pdb")]
    
    # --- Checkpointing Logic ---
    
    # Define expected fieldnames (needed for header fix and CSV writing)
    fieldnames = ['PDB File', 'Receptor Chains', 'Ligand Chains', 'Initial Energy', 'Relaxed Energy (Mean)', 'Relaxed Energy (Min)']
    for i in range(args.n_repeats):
        fieldnames.append(f'Relaxed Energy (Run {i+1})')

    # FIX: Check if CSV exists but is missing the header row
    if os.path.isfile(args.output_csv) and os.path.getsize(args.output_csv) > 0:
        with open(args.output_csv, 'r') as f:
            first_line = f.readline()
        if 'PDB File' not in first_line:
            logger.info(f"Header missing in {args.output_csv}. Automatically repairing...")
            with open(args.output_csv, 'r') as f:
                existing_data = f.read()
            with open(args.output_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                f.write(existing_data)

    processed_files = set()
    file_exists = os.path.isfile(args.output_csv)
    if file_exists:
        try:
            with open(args.output_csv, 'r') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames and 'PDB File' in reader.fieldnames:
                    for row in reader:
                        # Clean the filename for consistent matching
                        fname = row['PDB File'].strip()
                        processed_files.add(fname)
        except Exception as e:
            logger.warning(f"Could not read existing CSV: {e}")

    # Check existing final PDBs in output directory
    output_pdbs = {f for f in os.listdir(args.output_pdb_dir) if f.lower().endswith(".pdb") and not f.startswith("temp_")}
    
    # We skip only if BOTH the entry exists in CSV and the relaxed PDB file exists.
    checkpointed_files = processed_files.intersection(output_pdbs)
    
    pdb_files_to_process = [f for f in all_pdb_files if f not in checkpointed_files]
    logger.info(f"Total PDBs: {len(all_pdb_files)} | Skip (Checkpointed): {len(checkpointed_files)} | To process: {len(pdb_files_to_process)}")

    if not pdb_files_to_process:
        logger.info("No new PDB files to process.")
        return

    mode = 'a' if file_exists else 'w'
    with open(args.output_csv, mode, newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        worker_func = functools.partial(
            compute_binding_energy, 
            input_dir=args.input_dir, 
            output_pdb_dir=args.output_pdb_dir, 
            max_iter=args.max_iter,
            n_repeats=args.n_repeats
        )

        with ProcessPoolExecutor(max_workers=args.num_workers, initializer=init_pyrosetta_worker) as executor:
            try:
                results = executor.map(worker_func, pdb_files_to_process)
                for result in results:
                    if result:
                        row = {k: v for k, v in result.items() if k in fieldnames}
                        writer.writerow(row)
                        csvfile.flush()
            except KeyboardInterrupt:
                logger.warning("Interrupted by user. Shutting down...")
                executor.shutdown(wait=False)
                sys.exit(1)
    
    logger.info(f"Rosetta energy calculation finished. Results: {args.output_csv}")

if __name__ == '__main__':
    main()