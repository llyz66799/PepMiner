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
    parser = argparse.ArgumentParser(description="Batch align PX to Reference PDBs & Generate RFD3 JSON.")
    parser.add_argument("--px_dir", type=str, required=True, help="Directory containing PX PDB files.")
    parser.add_argument("--input_json", type=str, help="Template JSON path (Ref PDBs + config).")
    parser.add_argument("--output_json", type=str, required=True, help="Path to output result JSON.")
    parser.add_argument("--pattern_json", type=str, required=True, help="Path to JSON containing patterns.")
    parser.add_argument("--px_receptor_chain", type=str, required=True, help="PX Receptor Chain IDs (e.g., 'B,C').")
    parser.add_argument("--px_binder_chain", type=str, default="A", help="PX Binder Chain ID (default: A).")
    parser.add_argument("--auto_detect_hotspots", action="store_true", help="Auto-select atoms within 4A of binder.")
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
    """Extract unique chain IDs from hotspot keys."""
    chains = set()
    if not hotspots_dict: return []
    for key in hotspots_dict.keys():
        match = re.match(r"^([A-Za-z])\d+$", key)
        if match: chains.add(match.group(1))
    return sorted(list(chains))

def align_and_get_info(px_path, ref_pdb_path, px_rec_chains_str, px_binder_chain, xtal_rec_chains_list):
    """
    Align PX to Reference PDB and extract mapping/interface info.
    Returns: Residue mapping (Ref->PX), Receptor ranges, and Interface atoms.
    """
    cmd.reinitialize()
    obj_px = "PX_Obj"
    obj_ref = "REF_Obj"
    
    # Load PX structure
    cmd.load(px_path, obj_px)
    px_chains = [c.strip() for c in px_rec_chains_str.split(',')]
    sel_px_receptor = f"{obj_px} and chain {'+'.join(px_chains)}"

    if cmd.count_atoms(sel_px_receptor) == 0:
        return None, None, None

    # Load Reference & Align
    lookup_dict = {}
    if ref_pdb_path and os.path.exists(ref_pdb_path):
        cmd.load(ref_pdb_path, obj_ref)
        
        # Select reference receptor chains
        if xtal_rec_chains_list:
            sel_ref_receptor = f"{obj_ref} and chain {'+'.join(xtal_rec_chains_list)}"
        else:
            sel_ref_receptor = f"{obj_ref} and chain {'+'.join(px_chains)}"

        if cmd.count_atoms(sel_ref_receptor) > 0:
            try:
                # Align based on CA atoms
                cmd.align(f"{sel_px_receptor} and name CA", f"{sel_ref_receptor} and name CA", cycles=0, object="aln_obj")
                
                # Build Map: { (RefChain, RefResi): (PxChain, PxResi) }
                raw_aln = cmd.get_raw_alignment("aln_obj")
                if raw_aln:
                    def get_atom_info(obj_name):
                        model = cmd.get_model(f"{obj_name} and name CA")
                        return {at.index: (at.chain, str(at.resi)) for at in model.atom}
                    
                    px_info = get_atom_info(sel_px_receptor)
                    ref_info = get_atom_info(sel_ref_receptor)
                    
                    # Determine index positions based on alignment object order
                    px_idx_pos, ref_idx_pos = (0, 1) if raw_aln[0][0][0] == obj_px else (1, 0)
                    
                    for m in raw_aln:
                        idx_px = m[px_idx_pos][1]
                        idx_ref = m[ref_idx_pos][1]
                        if idx_px in px_info and idx_ref in ref_info:
                            lookup_dict[ref_info[idx_ref]] = px_info[idx_px]
            except Exception as e:
                print(f"Warning: Alignment failed ({e}). Proceeding without mapping.")

    # Get Receptor Contig Ranges
    receptor_ranges = []
    for chain in px_chains:
        cmd.select(f"px_c_{chain}", f"{obj_px} and chain {chain} and name CA")
        atoms = cmd.get_model(f"px_c_{chain}").atom
        if atoms:
            res_nums = [int(at.resi) for at in atoms]
            if res_nums:
                receptor_ranges.append((chain, min(res_nums), max(res_nums)))

    # Identify Interface (Auto-detect hotspots)
    # Select receptor atoms within 4A of the binder chain
    interface_sel_name = "px_interface_atoms"
    cmd.select(interface_sel_name, f"({sel_px_receptor}) and (({obj_px} and chain {px_binder_chain}) around 4)")
    
    sc_model = cmd.get_model(interface_sel_name)
    interface_dict = {}
    for at in sc_model.atom:
        key = (at.chain, str(at.resi))
        if key not in interface_dict: interface_dict[key] = []
        # Exclude terminal oxygen (OXT) from hotspots
        if at.name != "OXT": 
            interface_dict[key].append(at.name)

    return lookup_dict, receptor_ranges, interface_dict

def generate_entry(px_abs_path, px_filename, 
                   lookup_dict, receptor_ranges, interface_dict,
                   binder_contig_str, template_config=None, template_name=None,
                   auto_detect=False, xtal_chains_list=None):
    """Generate configuration entry, inheriting settings from template if provided."""
    
    # Deepcopy template to retain inference params
    if template_config:
        new_config = copy.deepcopy(template_config)
    else:
        new_config = {"dialect": 2, "infer_ori_strategy": "hotspots", "select_hotspots": {}}

    new_config["input"] = px_abs_path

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
        # Map hotspots from Reference to PX
        if template_config and "select_hotspots" in template_config:
            valid_map_count = 0
            for key, val in template_config["select_hotspots"].items():
                match = re.match(r"([A-Za-z])(\d+)", key)
                if match:
                    c_chain, c_resi = match.groups()
                    if xtal_chains_list and c_chain in xtal_chains_list:
                        if (c_chain, c_resi) in lookup_dict:
                            px_c, px_r = lookup_dict[(c_chain, c_resi)]
                            new_hotspots[f"{px_c}{px_r}"] = val 
                            valid_map_count += 1
                    else:
                        new_hotspots[key] = val # Keep non-receptor hotspots

            has_rec_targets = any(k.startswith(tuple(xtal_chains_list or [])) for k in template_config["select_hotspots"])
            if has_rec_targets and valid_map_count == 0:
                print(f"  Warning: No hotspots mapped successfully for {template_name} on {px_filename}")
                return None

    new_config["select_hotspots"] = new_hotspots

    px_base = os.path.splitext(px_filename)[0]
    task_key = f"{px_base}_{template_name}" if template_name else px_base
    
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

    px_files = sorted(glob.glob(os.path.join(args.px_dir, "*.pdb")))
    print(f"Processing {len(px_files)} PX files in {'Auto-Detect' if args.auto_detect_hotspots else 'Template Mapping'} mode.")

    final_output_data = {}
    rfd3_parent_map = {}  # task_key -> parent molecule id (exact, written next to output)
    seen_fingerprints = set()
    stats = {"success": 0, "skipped_dup": 0, "failed": 0, "missing_pattern": 0}

    for px_file in px_files:
        px_name = os.path.basename(px_file)
        file_id = os.path.splitext(px_name)[0]
        
        # Exact Pattern Match
        pattern = pattern_map.get(file_id)
        if not pattern: 
            stats["missing_pattern"] += 1
            continue

        binder_contig = parse_pattern_to_contig(pattern, args.px_binder_chain)

        # Mode 1: Auto-Detect Interface
        if args.auto_detect_hotspots:
            lookup, ranges, interface_dict = align_and_get_info(
                px_file, None, args.px_receptor_chain, args.px_binder_chain, []
            )
            if ranges:
                res = generate_entry(
                    os.path.abspath(px_file), px_name,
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
                    px_file, ref_pdb_path, args.px_receptor_chain, args.px_binder_chain, xtal_chains_list
                )
                if not ranges: continue

                res_entry = generate_entry(
                    os.path.abspath(px_file), px_name,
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
                        
                        fingerprint = f"{os.path.abspath(px_file)}::{c_str}::{hs_str}"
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
        print(f"[FATAL] {stats['missing_pattern']} PDB files have no matching pattern id - "
              f"id drift between stages. Nothing written. Check pdb_next names vs patterns json.")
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