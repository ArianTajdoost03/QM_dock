import argparse
import faulthandler

from qmdock.chem.spin import parse_uhf
from qmdock.config import Config


def build_parser(description, with_ligand=True):
    p = argparse.ArgumentParser(description=description, fromfile_prefix_chars="@")
    p.convert_arg_line_to_args = lambda line: [] if line.lstrip().startswith("#") else line.split()
    p.add_argument("--receptor", required=True)
    if with_ligand:
        p.add_argument("--ligand", required=True)
    p.add_argument("--out", default="run")
    p.add_argument("--center", nargs=3, type=float, action="append", metavar=("X", "Y", "Z"))
    p.add_argument("--auto-sites", type=int, default=0)
    p.add_argument("--search-radius", type=float, default=8.0)
    p.add_argument("--radius-tolerance", type=float, default=0.5)
    p.add_argument("--void-buriedness", type=float, default=0.6)
    p.add_argument("--no-chemical-score", dest="chemical_score", action="store_false")
    p.add_argument("--hbond-weight", type=float, default=0.587)
    p.add_argument("--hydrophobic-weight", type=float, default=0.0351)
    p.add_argument("--elec-weight", type=float, default=0.0)
    p.add_argument("--clash-tolerance", type=float, default=1.0)
    p.add_argument("--fast-only", action="store_true")
    p.add_argument("--evolve-generations", type=int, default=None)
    p.add_argument("--evolve-parents", type=int, default=40)
    p.add_argument("--evolve-children", type=int, default=8)
    p.add_argument("--evolve-steps", type=int, default=30)
    p.add_argument("--evolve-niche", type=float, default=1.5)
    p.add_argument("--evolve-pool", type=int, default=800)
    p.add_argument("--evolve-crossover", type=float, default=0.25)
    p.add_argument("--evolve-snap", type=float, default=0.2)
    p.add_argument("--evolve-anchor", type=float, default=0.15)
    p.add_argument("--evolve-swap", type=float, default=0.05)
    p.add_argument("--evolve-final", type=int, default=40)
    p.add_argument("--desolv-weight", type=float, default=0.0)
    p.add_argument("--metal-charge-boost", type=float, default=0.0)
    p.add_argument("--strain-weight", type=float, default=0.0)
    p.add_argument("--charged-hbond-boost", type=float, default=0.0)
    p.add_argument("--no-rescore-states", dest="rescore_states", action="store_false")
    p.add_argument("--evolve-scale", type=float, default=0.0)
    p.add_argument("--full-top", type=int, default=0)
    p.add_argument("--full-distinct", type=float, default=1.0)
    p.add_argument("--full-cap", type=int, default=0)
    p.add_argument("--full-relax-steps", type=int, default=0)
    p.add_argument("--entropy-scale", type=float, default=0.6)
    p.add_argument("--entropy-cutoff", type=float, default=100.0)
    p.add_argument("--temperature", type=float, default=298.15)
    p.add_argument("--select-radius", type=float, default=0.0)
    p.add_argument("--medoid-gap", type=float, default=0.0)
    p.add_argument("--start-pool-factor", type=float, default=1.0)
    p.add_argument("--start-diversity", type=float, default=0.0)
    p.add_argument("--learned-model", default="", help="trained pose re-scorer (GBM .json)")
    p.add_argument("--affinity-model", default="", help="prefix of the trained affinity model; adds pkd_pred to the results")
    p.add_argument("--learned-top", type=int, default=500, help="best fast-score poses that the re-scorer ranks")
    p.add_argument("--ligand-charge", type=int)
    p.add_argument("--n-conformers", type=int, default=100)
    p.add_argument("--n-random", type=int, default=50000)
    p.add_argument("--n-optimize", type=int, default=1000)
    p.add_argument("--prerelax-steps", type=int, default=100)
    p.add_argument("--opt-steps", type=int, default=100)
    p.add_argument("--n-qm", type=int, default=30)
    p.add_argument("--shell", type=float, default=4.0)
    p.add_argument("--charged-shell", type=float, default=6.0)
    p.add_argument("--no-share-pockets", dest="share_pockets", action="store_false")
    p.add_argument("--max-cluster-atoms", type=int, default=0)
    p.add_argument("--final-top", type=int, default=6)
    p.add_argument("--final-max-atoms", type=int, default=0)
    p.add_argument("--relax-top", type=int, default=6)
    p.add_argument("--relax-steps", type=int, default=30)
    p.add_argument("--relax-max-atoms", type=int, default=0)
    p.add_argument("--relax-max-shift", type=float, default=1.5)
    p.add_argument("--ref-conformers", type=int, default=5)
    p.add_argument("--ref-steps", type=int, default=400)
    p.add_argument("--strain-restraint", type=float, default=0.2)
    p.add_argument("--strain-steps", type=int, default=100)
    p.add_argument("--keep-waters", action="store_true")
    p.add_argument("--no-add-hydrogens", dest="add_hydrogens", action="store_false")
    p.add_argument("--receptor-ph", type=float, default=7.4)
    p.add_argument("--protonation", choices=("none", "pka", "all"), default="none")
    p.add_argument("--ph-min", type=float, default=6.4)
    p.add_argument("--ph-max", type=float, default=8.4)
    p.add_argument("--max-states", type=int, default=4)
    p.add_argument("--uhf", type=parse_uhf, default="auto")
    p.add_argument("--metal-state", action="append", default=[])
    p.add_argument("--no-spin-scan", action="store_true")
    p.add_argument("--spin-polarization", type=float, default=1.0)
    p.add_argument("--relax-select", choices=("balanced", "e_bind"), default="balanced")
    p.add_argument("--pocket-mode", choices=("pose", "site", "fragments"), default="pose")
    p.add_argument("--site-max-atoms", type=int, default=0)
    p.add_argument("--accuracy", type=float, default=1.0)
    p.add_argument("--relax-accuracy", type=float, default=1.0)
    p.add_argument("--state-ph", type=float, default=7.4)
    p.add_argument("--state-window", type=float, default=5.0)
    p.add_argument("--no-pka-penalty", action="store_true")
    p.add_argument("--pka", action="append", default=[])
    p.add_argument("--require-metal", action="store_true")
    p.add_argument("--solvent")
    p.add_argument("--solvation-model", choices=("alpb", "gbsa"), default="alpb")
    p.add_argument("--selection", choices=("greedy", "cluster"), default="greedy")
    p.add_argument("--cluster-radius", type=float, default=0.0)
    p.add_argument("--cluster-expand", type=int, default=3)
    p.add_argument("--expand-members", type=int, default=5)
    p.add_argument("--expand-window", type=float, default=3.0)
    p.add_argument("--cluster-pool", type=int, default=300)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reuse-fast", action="store_true")
    p.add_argument("--mutation-rounds", type=int, default=0)
    p.add_argument("--mutation-parents", type=int, default=100)
    p.add_argument("--mutation-children", type=int, default=10)
    p.add_argument("--joint-states", action="store_true")
    p.add_argument("--transfer-rmsd", type=float, default=1.0)
    p.add_argument("--torsions", action="store_true")
    p.add_argument("--max-torsions", type=int, default=20)
    p.add_argument("--torsion-fraction", type=float, default=0.5)
    p.add_argument("--torsion-active", type=float, default=0.0)
    p.add_argument("--no-auto-scale", action="store_true")
    p.add_argument("--scale-ref-dof", type=int, default=13)
    p.add_argument("--metal-anchor", action="store_true")
    p.add_argument("--consensus-weight", type=float, default=0.0)
    p.add_argument("--metal-pka-shift", type=float, default=0.0)
    p.add_argument("--rank-weights", default="")
    p.add_argument("--fragment-cutoff", type=float, default=5.0)
    p.add_argument("--torsion-scan", type=int, default=0)
    p.add_argument("--no-grow", action="store_true")
    p.add_argument("--no-grow-anchor", action="store_true")
    p.add_argument("--grow-beam", type=int, default=300)
    p.add_argument("--grow-starts", type=int, default=20000)
    p.add_argument("--grow-angles", type=int, default=12)
    p.add_argument("--grow-children", type=int, default=3)
    p.add_argument("--grow-steps", type=int, default=15)
    p.add_argument("--grow-final-steps", type=int, default=60)
    p.add_argument("--grow-min-torsions", type=int, default=8)
    p.add_argument("--scan-angles", type=int, default=12)
    p.add_argument("--scan-top", type=int, default=300)
    p.add_argument("--scan-steps", type=int, default=40)
    p.add_argument("--scan-min-torsions", type=int, default=8)
    p.add_argument("--family-scale", type=float, default=1.0)
    p.add_argument("--anchor-fraction", type=float, default=0.5)
    p.add_argument("--anchor-min", type=float, default=1.9)
    p.add_argument("--anchor-max", type=float, default=2.5)
    p.add_argument("--qm-atom-budget", type=int, default=0)
    p.add_argument("--export-dft", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--sequential-states", action="store_true")
    p.add_argument("--grid-spacing", type=float, default=0.25)
    p.add_argument("--grid-shortlist", type=float, default=2.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=7)
    return p


def config_from_args(a, ligand):
    from qmdock.chem.pka import parse_overrides

    try:
        parse_overrides(a.pka)
    except ValueError as exc:
        raise SystemExit(str(exc))
    from qmdock.chem.metals import parse_state_overrides

    try:
        parse_state_overrides(a.metal_state)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if a.accuracy <= 0 or a.relax_accuracy <= 0:
        raise SystemExit("--accuracy and --relax-accuracy must be positive")
    return Config(receptor=a.receptor, ligand=ligand, out=a.out,
                 centers=[tuple(c) for c in a.center] if a.center else [], auto_sites=a.auto_sites,
                 search_radius=a.search_radius, radius_tolerance=a.radius_tolerance,
                 void_buriedness=a.void_buriedness, chemical_score=a.chemical_score,
                 hbond_weight=a.hbond_weight, hydrophobic_weight=a.hydrophobic_weight, elec_weight=a.elec_weight, ligand_charge=a.ligand_charge,
                 fast_only=a.fast_only,
                 evolve_generations=a.evolve_generations if a.evolve_generations is not None else (6 if a.fast_only else 0),
                 evolve_parents=a.evolve_parents, evolve_children=a.evolve_children, evolve_steps=a.evolve_steps,
                 evolve_niche=a.evolve_niche, evolve_pool=a.evolve_pool, evolve_crossover=a.evolve_crossover,
                 evolve_snap=a.evolve_snap, evolve_anchor=a.evolve_anchor, evolve_swap=a.evolve_swap,
                 evolve_final=a.evolve_final, desolv_weight=a.desolv_weight, metal_charge_boost=a.metal_charge_boost, strain_weight=a.strain_weight,
                 charged_hbond_boost=a.charged_hbond_boost, rescore_states=a.rescore_states, evolve_scale=a.evolve_scale, full_top=a.full_top,
                 full_distinct=a.full_distinct, full_cap=a.full_cap, full_relax_steps=a.full_relax_steps, entropy_scale=a.entropy_scale,
                 entropy_cutoff=a.entropy_cutoff, temperature=a.temperature,
                 clash_tolerance=a.clash_tolerance, select_radius=a.select_radius, medoid_gap=a.medoid_gap,
                 start_pool_factor=a.start_pool_factor, start_diversity=a.start_diversity, learned_model=a.learned_model, learned_top=a.learned_top, affinity_model=a.affinity_model,
                 n_conformers=a.n_conformers, n_random=a.n_random, n_optimize=a.n_optimize, opt_steps=a.opt_steps, prerelax_steps=a.prerelax_steps,
                 n_qm=a.n_qm, shell=a.shell, charged_shell=a.charged_shell,
                 share_pockets=a.share_pockets, max_cluster_atoms=a.max_cluster_atoms, final_top=a.final_top,
                 final_max_atoms=a.final_max_atoms, relax_top=a.relax_top, relax_steps=a.relax_steps,
                 relax_max_atoms=a.relax_max_atoms, relax_max_shift=a.relax_max_shift,
                 ref_conformers=a.ref_conformers, ref_steps=a.ref_steps,
                 strain_restraint=a.strain_restraint, strain_steps=a.strain_steps,
                 uhf=a.uhf, require_metal=a.require_metal, keep_waters=a.keep_waters, add_hydrogens=a.add_hydrogens,
                 receptor_ph=a.receptor_ph, protonation=a.protonation, ph_min=a.ph_min,
                 ph_max=a.ph_max, max_states=a.max_states, state_ph=a.state_ph, state_window=a.state_window, accuracy=a.accuracy, metal_state=a.metal_state, spin_scan=not a.no_spin_scan,
                 spin_polarization=a.spin_polarization, relax_select=a.relax_select, pocket_mode=a.pocket_mode,
                 site_max_atoms=a.site_max_atoms, relax_accuracy=a.relax_accuracy,
                 pka_penalty=not a.no_pka_penalty, pka_overrides=a.pka, solvent=a.solvent,
                 solvation_model=a.solvation_model, selection=a.selection, cluster_radius=a.cluster_radius,
                 cluster_expand=a.cluster_expand, expand_members=a.expand_members,
                 expand_window=a.expand_window, cluster_pool=a.cluster_pool, dry_run=a.dry_run,
                 reuse_fast=a.reuse_fast, export_dft=a.export_dft, torsions=a.torsions, max_torsions=a.max_torsions,
                 torsion_fraction=a.torsion_fraction, torsion_active=a.torsion_active, auto_scale=not a.no_auto_scale, metal_anchor=a.metal_anchor, consensus_weight=a.consensus_weight, metal_pka_shift=a.metal_pka_shift, rank_weights=a.rank_weights, fragment_cutoff=a.fragment_cutoff, torsion_scan=a.torsion_scan, grow=not a.no_grow, grow_anchor=not a.no_grow_anchor, grow_beam=a.grow_beam, grow_starts=a.grow_starts, grow_angles=a.grow_angles, grow_children=a.grow_children, grow_steps=a.grow_steps, grow_final_steps=a.grow_final_steps, grow_min_torsions=a.grow_min_torsions, scan_angles=a.scan_angles, scan_top=a.scan_top, scan_steps=a.scan_steps, scan_min_torsions=a.scan_min_torsions, family_scale=a.family_scale, anchor_fraction=a.anchor_fraction, anchor_min=a.anchor_min, anchor_max=a.anchor_max, scale_ref_dof=a.scale_ref_dof, qm_atom_budget=a.qm_atom_budget, joint_states=a.joint_states, transfer_rmsd=a.transfer_rmsd, mutation_rounds=a.mutation_rounds,
                 mutation_parents=a.mutation_parents, mutation_children=a.mutation_children, workers=a.workers, device=a.device, grid_spacing=a.grid_spacing, parallel_states=not a.sequential_states,
                 grid_shortlist=a.grid_shortlist,
                 seed=a.seed)


def main():
    faulthandler.enable()
    a = build_parser("QM-ranked docking on crystal or metalloprotein surfaces").parse_args()
    from qmdock.pipeline.run import run

    run(config_from_args(a, a.ligand))
