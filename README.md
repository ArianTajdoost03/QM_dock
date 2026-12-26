# QM-Dock

Protein-ligand docking for metalloproteins: a fast physics-based pose search, a GBM that re-scores the poses, and a GBM that predicts the binding affinity (pKd) of the chosen pose. Everything runs in one docking command.

## Install

    conda env create -f environment.yml
    conda activate qmdock

A CUDA GPU speeds up the pose search and is optional.

## Dock

    python dock.py @data/bench_test_1/dock_options.txt --receptor protein.pdb --ligand ligand.sdf --out out

`best_options.txt` is the validated fast setup. It loads the trained models from `models/`:

| file | role |
| --- | --- |
| `models/rescorer_w.json` (+ `.txt`) | GBM that ranks the poses of the search pool |
| `models/aff_final_meta.json`, `aff_final_gbmmetal_base.txt`, `aff_final_gbmmetal_fine.txt` | GBM that predicts pKd of a pose |

Options after the `@file` override the file, so `--center X Y Z`, `--workers N` or `--out` can be added freely.

## Output

| file | content |
| --- | --- |
| `results.csv` | every pose with `e_final` (the pose-ranking score) and `pkd_pred` |
| `poses.sdf` | poses in rank order with the same properties |
| `summary.json` | best pose and `best_pkd_pred` |

The reported binding score is `pkd_pred` of the top-ranked pose. `screen.py --rank-by pkd` ranks a ligand library by it.

## Limitation

The affinity model ranks complexes across different targets and ligands. Ranking ligands of one series within a single assay is not reliable.

## QM mode

The QM refinement stays in the code and is not used by the final setup. `data/bench_test_1/dock_options_qm.txt` and `dock_options_qm_top1.txt` hold the best QM options: `python dock.py @data/bench_test_1/dock_options_qm.txt --receptor ... --ligand ...`.

## Improving the models

New data or new features are added through tables and a plugin folder, see `EXTENDING.md`.

## Layout

    qmdock/                 docking engine, learn/ (pose re-scorer and affinity model)
    data/bench_test_1/      benchmark, training and evaluation scripts
    data/gpdock/            training-set selection scripts
    models/                 trained models
    EXTENDING.md            how to add data or features and retrain
