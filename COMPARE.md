# Kendall tau, CASF-2016 screening power and baseline comparison

Variables as in step 0 of `STEPS.md`. All commands run from `$BT`.

## 0. Kendall tau for the runs you already have (no docking)

`analyze_benchmark.py` now prints Kendall tau next to Pearson and Spearman, overall and per metal. Rerun it on the finished runs:

    python analyze_benchmark.py runs/n213/rmsd_results.csv --out runs/n213/analysis
    python analyze_benchmark.py runs/casf/rmsd_results.csv --out runs/casf/analysis
    python analyze_benchmark.py runs/heldout/rmsd_results.csv --out runs/heldout/analysis

Look at the `Scoring power` table: the `kendall_tau` rows with `score = top1_pkd` are the final score. `casf_eval.py` adds `kendall_tau` to its scoring power and keeps Kendall in its ranking power.

## 1. CASF-2016 screening power: does the method recognise the decoys

Each of the 57 targets is docked against its 5 true binders and the other 280 ligands of the core set (cross-docking). A ligand is scored by the predicted pKd of its top pose. Three scores are evaluated: `pkd` (final), `energy` (physical pose energy) and `size` (heavy-atom count, the control).

Smoke test on 3 targets with 20 decoys each, a few minutes:

    python casf_screening.py prepare --casf $CASF --work screening/test --targets 3 --decoys 20
    python casf_screening.py run --work screening/test --options dock_options.txt
    python casf_screening.py evaluate --work screening/test --casf $CASF

Reduced run, 57 targets with 55 random decoys each (60 ligands per target, 3,420 dockings):

    python casf_screening.py prepare --casf $CASF --work screening/reduced --decoys 55
    python casf_screening.py run --work screening/reduced --options dock_options.txt
    python casf_screening.py evaluate --work screening/reduced --casf $CASF

Full run, 285 ligands per target (16,245 dockings, about 25 s each on your machine is roughly 110 hours; split `screening/full` by target across machines or days, `run` resumes where it stopped):

    python casf_screening.py prepare --casf $CASF --work screening/full
    python casf_screening.py run --work screening/full --options dock_options.txt
    python casf_screening.py evaluate --work screening/full --casf $CASF

`evaluate` prints, for each score, the mean ROC AUC, the success rate of finding the highest-affinity binder in the top 1, 5 and 10% and the enrichment factors, and writes `screening_summary.csv` and one csv per score with every target. Read `size` first: if ranking by heavy-atom count alone gives a similar AUC and enrichment, the screening result is a size effect and not recognition of binding. Libraries with fewer ligands use `ceil(x% of n)` ligands as the top x%, so the reduced run is not directly comparable with the full run.

The same control for the physical energy needs the run without models: use `dock_options_train.txt` in `run` (a separate `--work` folder) and read the `energy` row there. With the models on, `e_final` is rescaled inside each complex and is not comparable between ligands.

CASF also ships docked decoy poses (docking power). They need a rescoring tool for the poses, which is not part of this repository; the redocking numbers of `run_all.py` already test pose recognition with our own search.

## 2. Baselines on the 213 complexes: Vina, AutoDock4, PLANTS

All programs get the same inputs: `split_dir/<id>/<id>_protein.pdb` (without waters), a random RDKit conformer of the crystal ligand, a box (20 Å cube; PLANTS: 10 Å sphere) centred on the crystal ligand, 20 poses, symmetry-corrected heavy-atom RMSD of the top-ranked pose.

Install once:

    conda env create -f environment_baselines.yml
    conda activate qmdock-baselines
    export PYTHONPATH=$ROOT

### 2a. AutoDock Vina (fully scripted)

    python baseline_dock.py --program vina --data split_dir --ids ids_213.txt --out runs/vina_213 --jobs 4 --exhaustiveness 32

Test on two complexes first with `--limit 2`.

### 2b. AutoDock4 (scripted, needs autogrid4)

`autogrid4` comes with ADFRsuite (https://ccsb.scripps.edu/adfr/downloads/) or `conda install -c bioconda autogrid` if your channel has it. Check `autogrid4 -h`, then:

    python baseline_dock.py --program ad4 --data split_dir --ids ids_213.txt --out runs/ad4_213 --jobs 4 --autogrid /path/to/autogrid4

Metal charges are set to +2 in the receptor. AutoDock4Zn (the zinc pseudo-atom force field) is not included: it needs the `zinc_pseudo.py` preparation of the AutoDock4Zn release and a separate parameter file.

### 2c. PLANTS (manual download, then scripted)

1. Download PLANTS from the page of its authors at the University of Konstanz (free for academic use, registration required) and unpack it. Make the binary executable: `chmod +x PLANTS1.2_64bit`.
2. Run it on one complex first and read the log if it fails:

        python baseline_dock.py --program plants --plants-bin /path/to/PLANTS1.2_64bit --data split_dir --ids ids_213.txt --out runs/plants_test --limit 1 --jobs 1

3. Then the full set:

        python baseline_dock.py --program plants --plants-bin /path/to/PLANTS1.2_64bit --data split_dir --ids ids_213.txt --out runs/plants_213 --jobs 4

The script converts the protein and ligand to mol2 with Open Babel. The PLANTS authors recommend their own SPORES tool for preparing the protein and ligand mol2 files (it is in the PLANTS download). For metal sites do that: `./SPORES --mode complete protein.pdb protein.mol2`, and replace the conversion in `run_plants` if you need exactly their preparation. The configuration keys are the basic ones; if your PLANTS version rejects one, the error is in `plants.config` handling and the fix is in `run_plants`.

### 2d. Programs that cannot be scripted here (Glide, GOLD, LeDock, ...)

Dock the 213 ligands yourself with the same receptor files, the same box centre (centroid of the crystal ligand) and a random start conformer. Export, for each complex, one SDF `poses/<id>.sdf` with the poses best-ranked first and the program's score as a property (lower = stronger; negate it otherwise). Then:

    python baseline_import.py --poses-dir poses --data split_dir --ids ids_213.txt --out runs/glide_213 --score-prop r_i_docking_score

To check a single pose by hand: `python rmsd.py split_dir/<id>/<id>_ligand.sdf poses/<id>.sdf --all`.

### 2e. QMDock controls and the combined analysis

The physical-score-only control is a normal run without the models:

    python run_all.py --data split_dir_w --options dock_options_train.txt --out runs/n213_physical

Then compare everything in one analysis; the labels become the legend:

    python analyze_benchmark.py QMDock=runs/n213/rmsd_results.csv QMDock_physical=runs/n213_physical/rmsd_results.csv Vina=runs/vina_213/rmsd_results.csv AD4=runs/ad4_213/rmsd_results.csv PLANTS=runs/plants_213/rmsd_results.csv --out runs/compare_213

The tables give, per program and per metal, top-1 and best-pose success with Wilson intervals, and the correlation of the program's score with logKd (for the baselines `top1_e_final` is their docking score in kcal/mol) with Pearson, Spearman and Kendall. Use this table for Table 7 of the manuscript.

Fairness notes to state in the paper: the baselines run without waters while QMDock uses pocket waters (run QMDock once with `--keep-waters` removed from the options for a like-for-like row), box size and exhaustiveness are as given above, and the success rate counts the top-ranked pose only.
