from dataclasses import dataclass, field

POSES_FILE = "poses.sdf"
RESULTS_FILE = "results.csv"
SUMMARY_FILE = "summary.json"
CLUSTERS_FILE = "clusters.csv"
STATES_FILE = "states.csv"
BEST_COMPLEX_FILE = "best_complex.xyz"
CONFIG_FILE = "config.json"
POOL_FILE = "fast_stage.npz"
PROTONATED_RECEPTOR_FILE = "receptor_h.pdb"
STATE_PREFIX = "state_"
OUTPUT_FILES = (POSES_FILE, RESULTS_FILE, SUMMARY_FILE, CLUSTERS_FILE, STATES_FILE, BEST_COMPLEX_FILE, CONFIG_FILE,
                PROTONATED_RECEPTOR_FILE)

HARTREE_TO_KCAL = 627.509474
BOHR_TO_ANG = 0.529177210903
COST_EXPONENT = 2.8
LARGE_RADIUS = 10.0


@dataclass
class Config:
    receptor: str
    ligand: str
    out: str = "run"
    centers: list = field(default_factory=list)
    auto_sites: int = 0
    search_radius: float = 8.0
    radius_tolerance: float = 0.5
    void_buriedness: float = 0.6
    chemical_score: bool = True
    hbond_weight: float = 0.587
    hydrophobic_weight: float = 0.0351
    elec_weight: float = 0.0
    env_margin: float = 6.0
    ligand_charge: int = None
    n_conformers: int = 100
    conformer_window: float = 15.0
    conformer_prune: float = 0.5
    n_random: int = 50000
    n_optimize: int = 1000
    opt_steps: int = 100
    clash_heavy: float = 0.78
    clash_hydrogen: float = 0.5
    clash_hh: float = 0.4
    clash_tolerance: float = 1.0
    coordination_min: float = 1.8
    diversity_rmsd: float = 2.0
    n_qm: int = 30
    shell: float = 4.0
    charged_shell: float = 6.0
    share_pockets: bool = True
    max_cluster_atoms: int = 0
    final_top: int = 6
    final_max_atoms: int = 0
    min_unit_atoms: int = 10
    require_metal: bool = False
    keep_waters: bool = False
    add_hydrogens: bool = True
    receptor_ph: float = 7.4
    protonation: str = "none"
    ph_min: float = 6.4
    ph_max: float = 8.4
    max_states: int = 4
    state_ph: float = 7.4
    state_window: float = 5.0
    pka_penalty: bool = True
    pka_overrides: list = field(default_factory=list)
    uhf: int | str = "auto"
    metal_state: list = field(default_factory=list)
    spin_scan: bool = True
    spin_polarization: float = 1.0
    relax_select: str = "balanced"
    pocket_mode: str = "pose"
    site_max_atoms: int = 0
    relax_top: int = 6
    relax_steps: int = 30
    relax_fmax: float = 0.002
    relax_max_atoms: int = 0
    relax_max_shift: float = 1.5
    prerelax_steps: int = 50
    ref_conformers: int = 5
    ref_steps: int = 400
    strain_restraint: float = 0.2
    strain_steps: int = 100
    accuracy: float = 1.0
    relax_accuracy: float = 1.0
    solvent: str = None
    solvation_model: str = "alpb"
    selection: str = "greedy"
    cluster_radius: float = 0.0
    cluster_expand: int = 3
    expand_members: int = 5
    expand_window: float = 3.0
    cluster_pool: int = 300
    select_radius: float = 0.0
    medoid_gap: float = 0.0
    dry_run: bool = False
    reuse_fast: bool = False
    export_dft: int = 0
    torsions: bool = False
    max_torsions: int = 20
    torsion_fraction: float = 0.5
    torsion_lr: float = 0.15
    torsion_penalty: float = 0.03
    torsion_active: float = 0.0
    auto_scale: bool = True
    metal_anchor: bool = False
    consensus_weight: float = 0.0
    metal_pka_shift: float = 0.0
    rank_weights: str = ""
    fragment_cutoff: float = 5.0
    torsion_scan: int = 0
    grow: bool = True
    grow_anchor: bool = True
    scale_max: float = 1.6
    grow_beam: int = 300
    grow_starts: int = 20000
    grow_angles: int = 12
    grow_children: int = 3
    grow_steps: int = 15
    grow_final_steps: int = 60
    grow_min_core: int = 8
    grow_min_torsions: int = 8
    grow_dedupe: float = 0.8
    scan_angles: int = 12
    scan_top: int = 300
    scan_steps: int = 40
    scan_min_torsions: int = 8
    family_scale: float = 1.0
    anchor_fraction: float = 0.5
    anchor_min: float = 1.9
    anchor_max: float = 2.5
    scale_ref_dof: int = 13
    qm_atom_budget: int = 0
    mutation_torsion: float = 0.5
    joint_states: bool = False
    parallel_states: bool = True
    transfer_rmsd: float = 1.0
    mutation_rounds: int = 0
    mutation_parents: int = 100
    mutation_children: int = 10
    mutation_steps: int = 40
    mutation_rotation: float = 0.35
    mutation_shift: float = 0.6
    mutation_swap: float = 0.3
    mutation_dedupe: float = 0.3
    fast_only: bool = False
    evolve_generations: int = 0
    evolve_parents: int = 40
    evolve_children: int = 8
    evolve_steps: int = 30
    evolve_niche: float = 1.5
    evolve_pool: int = 800
    evolve_crossover: float = 0.25
    evolve_snap: float = 0.2
    evolve_anchor: float = 0.15
    evolve_swap: float = 0.05
    evolve_final: int = 40
    desolv_weight: float = 0.0
    metal_charge_boost: float = 0.0
    strain_weight: float = 0.0
    charged_hbond_boost: float = 0.0
    rescore_states: bool = True
    evolve_scale: float = 0.0
    full_top: int = 0
    full_distinct: float = 1.0
    full_cap: int = 0
    full_relax_steps: int = 0
    entropy_scale: float = 0.6
    entropy_cutoff: float = 100.0
    temperature: float = 298.15
    workers: int = 0
    device: str = "auto"
    seed: int = 7
    pair_budget: float = 6e7
    grid_spacing: float = 0.25
    grid_far_spacing: float = 1.0
    grid_max_nodes: int = 5000000
    grid_shortlist: float = 2.0
    start_pool_factor: float = 1.0
    start_diversity: float = 0.0
    learned_model: str = ""
    learned_top: int = 500
    affinity_model: str = ""

    @property
    def cluster_cap(self):
        return self.max_cluster_atoms or None

    def cluster_cap_for(self, n_ligand):
        if self.max_cluster_atoms:
            return self.max_cluster_atoms
        if self.pocket_mode == "site":
            return self.site_max_atoms or None
        if self.qm_atom_budget:
            return max(150, self.qm_atom_budget - int(n_ligand))
        return None

    @property
    def final_cap(self):
        return self.final_max_atoms or None

    @property
    def relax_cap(self):
        return self.relax_max_atoms or None
