import os
import re
import json
import glob
import argparse
import sys
import copy
from pymol import cmd

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Batch align AF3 to Reference PDBs & Generate RFD3 JSON.")
    parser.add_argument("--af3_dir", type=str, required=True, help="Directory containing AF3 PDB files.")
    parser.add_argument("--input_json", type=str, help="Template JSON path (Ref PDBs + config).")
    parser.add_argument("--output_json", type=str, required=True, help="Path to output result JSON.")
    parser.add_argument("--pattern_json", type=str, required=True, help="Path to JSON containing patterns.")
    parser.add_argument("--af3_receptor_chain", type=str, required=True, help="AF3 Receptor Chain IDs (e.g., 'B,C').")
    parser.add_argument("--af3_binder_chain", type=str, default="A", help="AF3 Binder Chain ID (default: A).")
    parser.add_argument("--auto_detect_hotspots", action="store_true", help="Auto-select residues within 5A of binder.")
    return parser.parse_args()

def parse_pattern_to_contig(pattern, chain_id="A"):
    """Convert design pattern (e.g., 'X10-20') into RFdiffusion contig format."""
    if not pattern: return None
    segments = []
    current_type = None
    design_count = 0
    fixed_start = None
    
    for i, char in enumerate(pattern):
        idx = i + 1
        is_design = (char == 'X')
        
        if is_design:
            if current_type == 'fixed':
                segments.append(f"{chain_id}{fixed_start}-{idx-1}")
                fixed_start = None
            current_type = 'design'
            design_count += 1
        else:
            if current_type == 'design':
                segments.append(str(design_count))
                design_count = 0
            if current_type != 'fixed':
                fixed_start = idx
            current_type = 'fixed'
            
    if current_type == 'design': 
        segments.append(str(design_count))
    elif current_type == 'fixed': 
        segments.append(f"{chain_id}{fixed_start}-{len(pattern)}")
        
    return ",".join(segments)

def get_chains_from_hotspots(hotspots_dict):
    """Extract unique chain IDs from hotspot keys (e.g., 'A100')."""
    chains = set()
    if not hotspots_dict: return []
    for key in hotspots_dict.keys():
        match = re.match(r"^([A-Za-z])\d+$", key)
        if match: chains.add(match.group(1))
    return sorted(list(chains))

def align_and_get_info(af3_path, ref_pdb_path, af3_rec_chains_str, af3_binder_chain, xtal_rec_chains_list):
    """
    Align AF3 to Reference PDB and extract mapping/interface info.
    Returns: Residue mapping (Ref->AF3), Receptor ranges, and Interface atoms.
    """
    cmd.reinitialize()
    obj_af3 = "AF3_Obj"
    obj_ref = "REF_Obj"
    
    # Load AF3
    cmd.load(af3_path, obj_af3)
    af3_chains = [c.strip() for c in af3_rec_chains_str.split(',')]
    sel_af3_receptor = f"{obj_af3} and chain {'+'.join(af3_chains)}"

    if cmd.count_atoms(sel_af3_receptor) == 0:
        return None, None, None

    # Load Reference & Align
    lookup_dict = {}
    if ref_pdb_path and os.path.exists(ref_pdb_path):
        cmd.load(ref_pdb_path, obj_ref)
        
        # Select reference receptor chains
        if xtal_rec_chains_list:
            sel_ref_receptor = f"{obj_ref} and chain {'+'.join(xtal_rec_chains_list)}"
        else:
            sel_ref_receptor = f"{obj_ref} and chain {'+'.join(af3_chains)}"

        if cmd.count_atoms(sel_ref_receptor) > 0:
            try:
                # Align based on CA atoms
                cmd.align(f"{sel_af3_receptor} and name CA", f"{sel_ref_receptor} and name CA", cycles=0, object="aln_obj")
                
                # Build Map: { (RefChain, RefResi): (Af3Chain, Af3Resi) }
                raw_aln = cmd.get_raw_alignment("aln_obj")
                if raw_aln:
                    def get_atom_info(obj_name):
                        model = cmd.get_model(f"{obj_name} and name CA")
                        return {at.index: (at.chain, str(at.resi)) for at in model.atom}
                    
                    af3_info = get_atom_info(sel_af3_receptor)
                    ref_info = get_atom_info(sel_ref_receptor)
                    
                    # Determine index positions based on alignment object order
                    af3_idx_pos, ref_idx_pos = (0, 1) if raw_aln[0][0][0] == obj_af3 else (1, 0)
                    
                    for m in raw_aln:
                        idx_af3 = m[af3_idx_pos][1]
                        idx_ref = m[ref_idx_pos][1]
                        if idx_af3 in af3_info and idx_ref in ref_info:
                            lookup_dict[ref_info[idx_ref]] = af3_info[idx_af3]
            except Exception as e:
                print(f"Warning: Alignment failed ({e}). Proceeding without mapping.")

    # Get Receptor Contig Ranges
    receptor_ranges = []
    for chain in af3_chains:
        cmd.select(f"af3_c_{chain}", f"{obj_af3} and chain {chain} and name CA")
        atoms = cmd.get_model(f"af3_c_{chain}").atom
        if atoms:
            res_nums = [int(at.resi) for at in atoms]
            if res_nums:
                receptor_ranges.append((chain, min(res_nums), max(res_nums)))

    # Identify Interface (Auto-detect hotspots)
    # Select receptor atoms within 4A of the binder chain
    interface_sel_name = "af3_interface_atoms"
    cmd.select(interface_sel_name, f"({sel_af3_receptor}) and (({obj_af3} and chain {af3_binder_chain}) around 4)")
    
    sc_model = cmd.get_model(interface_sel_name)
    interface_dict = {}
    for at in sc_model.atom:
        key = (at.chain, str(at.resi))
        if key not in interface_dict: interface_dict[key] = []
        # Exclude terminal oxygen (OXT) from hotspots
        if at.name != "OXT": 
            interface_dict[key].append(at.name)

    return lookup_dict, receptor_ranges, interface_dict

def generate_entry(af3_abs_path, af3_filename, 
                   lookup_dict, receptor_ranges, interface_dict,
                   binder_contig_str, template_config=None, template_name=None,
                   auto_detect=False, xtal_chains_list=None):
    """Generate configuration entry, inheriting settings from template if provided."""
    
    # Deepcopy template to retain inference params
    if template_config:
        new_config = copy.deepcopy(template_config)
    else:
        new_config = {"dialect": 2, "infer_ori_strategy": "hotspots", "select_hotspots": {}}

    new_config["input"] = af3_abs_path

    # Construct Contig String
    contig_parts = []
    if binder_contig_str:
         contig_parts.append(binder_contig_str)
         contig_parts.append("/0") 
    
    rec_parts = [f"{chain}{start}-{end}" for chain, start, end in receptor_ranges]
    contig_parts.extend(rec_parts)
    new_config["contig"] = ",".join(contig_parts)

    # Process Hotspots
    new_hotspots = {}
    if auto_detect:
        if not interface_dict: return None
        for (chain, resi), atom_list in interface_dict.items():
            # Use specific atoms (e.g., "OD1,ND2") or "CA" if empty
            new_hotspots[f"{chain}{resi}"] = ",".join(atom_list) if atom_list else "CA"     
    else:
        # Map hotspots from Reference to AF3
        if template_config and "select_hotspots" in template_config:
            valid_map_count = 0
            for key, val in template_config["select_hotspots"].items():
                match = re.match(r"([A-Za-z])(\d+)", key)
                if match:
                    c_chain, c_resi = match.groups()
                    if xtal_chains_list and c_chain in xtal_chains_list:
                        if (c_chain, c_resi) in lookup_dict:
                            af3_c, af3_r = lookup_dict[(c_chain, c_resi)]
                            new_hotspots[f"{af3_c}{af3_r}"] = val 
                            valid_map_count += 1
                    else:
                        new_hotspots[key] = val # Keep non-receptor hotspots

            has_rec_targets = any(k.startswith(tuple(xtal_chains_list or [])) for k in template_config["select_hotspots"])
            if has_rec_targets and valid_map_count == 0:
                print(f"  Warning: No hotspots mapped successfully for {template_name}")
                return None

    new_config["select_hotspots"] = new_hotspots

    af3_base = os.path.splitext(af3_filename)[0]
    task_key = f"{af3_base}_{template_name}" if template_name else af3_base
    
    return {task_key: new_config}

def main():
    args = parse_arguments()
    
    # Load Patterns and Templates
    with open(args.pattern_json, 'r') as f:
        pattern_map = {item['id']: item['pattern'] for item in json.load(f)}
    
    template_data = {}
    if args.input_json and os.path.exists(args.input_json):
        try:
            with open(args.input_json, 'r') as f:
                content = f.read().strip()
                if content: template_data = json.loads(content)
        except Exception as e: 
            print(f"Error loading input json: {e}")
            sys.exit(1)

    af3_files = sorted(glob.glob(os.path.join(args.af3_dir, "*.pdb")))
    print(f"Processing {len(af3_files)} AF3 files in {'Auto-Detect' if args.auto_detect_hotspots else 'Template Mapping'} mode.")

    final_output_data = {}
    rfd3_parent_map = {}  # task_key -> parent molecule id (exact, written next to output)
    seen_fingerprints = set()
    stats = {"success": 0, "skipped_dup": 0, "failed": 0, "missing_pattern": 0}

    for af3_file in af3_files:
        af3_name = os.path.basename(af3_file)
        file_id = os.path.splitext(af3_name)[0]
        
        # Exact Pattern Match
        pattern = pattern_map.get(file_id)
        if not pattern: 
            stats["missing_pattern"] += 1
            continue

        binder_contig = parse_pattern_to_contig(pattern, args.af3_binder_chain)

        # Mode 1: Auto-Detect Interface
        if args.auto_detect_hotspots:
            lookup, ranges, interface_dict = align_and_get_info(
                af3_file, None, args.af3_receptor_chain, args.af3_binder_chain, []
            )
            if ranges:
                res = generate_entry(
                    os.path.abspath(af3_file), af3_name,
                    lookup, ranges, interface_dict, binder_contig,
                    auto_detect=True
                )
                if res:
                    final_output_data.update(res)
                    for key in res:
                        rfd3_parent_map[key] = file_id
                    stats["success"] += 1

        # Mode 2: Template Mapping (Reference PDB)
        elif template_data:
            for t_name, t_cfg in template_data.items():
                ref_pdb_path = t_cfg.get("input")
                if not ref_pdb_path or not os.path.exists(ref_pdb_path):
                    continue

                xtal_chains_list = get_chains_from_hotspots(t_cfg.get("select_hotspots", {}))
                
                lookup, ranges, interface_dict = align_and_get_info(
                    af3_file, ref_pdb_path, args.af3_receptor_chain, args.af3_binder_chain, xtal_chains_list
                )
                if not ranges: continue

                res_entry = generate_entry(
                    os.path.abspath(af3_file), af3_name,
                    lookup, ranges, interface_dict, binder_contig,
                    template_config=t_cfg, template_name=t_name, 
                    auto_detect=False, xtal_chains_list=xtal_chains_list
                )

                if res_entry:
                    # Deduplicate entries based on fingerprint
                    for key, config in res_entry.items():
                        c_str = config.get("contig", "")
                        hs_dict = config.get("select_hotspots", {})
                        hs_str = "|".join([f"{k}:{v}" for k,v in sorted(hs_dict.items())])
                        
                        fingerprint = f"{os.path.abspath(af3_file)}::{c_str}::{hs_str}"
                        if fingerprint in seen_fingerprints:
                            stats["skipped_dup"] += 1
                        else:
                            seen_fingerprints.add(fingerprint)
                            final_output_data.update({key: config})
                            rfd3_parent_map[key] = file_id
                            stats["success"] += 1
                else:
                    stats["failed"] += 1

        if stats["missing_pattern"] > 0:
            print(
                f"[WARN] {stats['missing_pattern']} PDB files have no matching pattern id; "
                "these are candidates skipped by pdb_to_json_mask (typically high average "
                "pLDDT >= avg_limit) and are excluded from next-round RFdiffusion."
            )

        if not pattern_map:
            print(
                "[WARN] pattern json is empty (all candidates skipped by pLDDT); "
                "writing empty RFdiffusion output."
            )
        
        elif stats["success"] == 0:
            print(
                "[FATAL] pattern json has ids but none matched the PDB names - "
                "id drift between stages."
            )
            sys.exit(2)

    with open(args.output_json, 'w') as f:
        json.dump(final_output_data, f, indent=4)

    # task_key -> parent id map: the prediction stage resolves rfd3 parents with
    # exact dict lookups from this file (no name parsing).
    parent_map_path = os.path.join(os.path.dirname(os.path.abspath(args.output_json)),
                                   "rfd3_parent_map.json")
    with open(parent_map_path, 'w') as f:
        json.dump({"format": "pepminer/rfd3-parent-map-v1", "map": rfd3_parent_map}, f, indent=2)

    print(f"Complete. Success: {stats['success']}, Missing Patterns: {stats['missing_pattern']}, Duplicates: {stats['skipped_dup']}, Failed: {stats['failed']}")
    print(f"Output: {args.output_json}")
    print(f"Parent map: {parent_map_path}")

if __name__ == "__main__":
    main()