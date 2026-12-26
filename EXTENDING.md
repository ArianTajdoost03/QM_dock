# Extending and improving the models

Both models are LightGBM models trained on plain tables. Improving them means giving them more rows (new data) or more columns (new features), retraining on everything, and checking on held-out data that the result is better. Retraining takes seconds to minutes, so the models are always retrained from scratch on the union of old and new data.

Set the variables from step 0 of `STEPS.md` first.

## The two tables

| table | made by | one row is | columns |
| --- | --- | --- | --- |
| pose table, trains the pose re-scorer | `learn_table.py` | one docked pose | `id`, `pool_index`, `rmsd` (to the crystal pose), `metal`, every feature |
| crystal table, trains the affinity model | `crystal_features.py` | one complex at its crystal pose | `id`, every feature, `logKd` (log10 of Kd, Ki or IC50 in mol/L, so a 1 nM binder is -9) |

Every column that is numeric and not one of `id`, `pool_index`, `rmsd`, `metal`, `logKd`, `centroid_dist` is a feature. A feature is a number per pose. Missing values are allowed (NaN).

## Adding data

New complexes need `<id>_protein.pdb` and `<id>_ligand.sdf` (the crystal ligand, with its charge and bond orders correct) in one folder, and a `labels_new.csv` with columns `id,logKd`. Create the folder with `split_complexes.py` from raw PDB files, then `add_waters.py` as in step 2 of `STEPS.md`.

New affinity data:

    python crystal_features.py --data NEWDIR --ids new_ids.txt --options dock_options_train.txt --work crystal_work/new --jobs 4 --out crystal_new.csv
    python affinity_train.py --train-table crystal_trainval.csv crystal_aff.csv crystal_new.csv --labels labels_pdbbind.csv labels_biolip.csv labels_new.csv --cluster-file $GP/clusters-by-entity-30.txt --exclude-ids ids_casf.txt ids_213.txt --test crystal_213.csv=n213 crystal_casf.csv=casf --save $ROOT/models/aff_v2

New pose data (also teaches the pose re-scorer; needs `rmsd`, so the crystal ligand must be in the folder):

    python run_benchmark.py --data NEWDIR --ids new_ids.txt --options dock_options_train.txt --out runs/new_train --jobs 2
    python learn_table.py --runs runs/new_train --data NEWDIR --ids new_ids.txt --out learn_new.csv --jobs 4
    python add_reference.py --table learn_new.csv --reference labels_new.csv
    python learn_train.py --table learn_all_w.csv learn_new.csv --test-table learn_test_w.csv --out $ROOT/models/rescorer_v2.json --split cluster --clusters $GP/groups.csv --exclude-ids $GP/ids_casf.txt ids_213.txt

New data that is similar to existing complexes (same protein family, same series) leaks between folds unless it is clustered. Pass `--cluster-file` (sequence clusters) so that whole clusters are held out in cross-validation.

Metal-binding data helps most: the affinity model has a second stage that is fine-tuned only on complexes with a metal bound, and it needs at least 30 of them.

## Adding features

A feature is a Python function in a new file `qmdock/learn/plugins/<name>.py`. Every file in that folder (not starting with `_`) is loaded automatically, both when tables are built and when docking, so a feature is computed identically in training and in use.

The function gets a context and returns one array per declared feature name, one value per pose:

| field of `ctx` | content |
| --- | --- |
| `ctx.poses` | ligand heavy-atom coordinates, shape (poses, atoms, 3) |
| `ctx.lig_el` | element symbols of those atoms |
| `ctx.env_xyz`, `ctx.env_el` | coordinates and elements of the receptor atoms around the site (heavy atoms, includes metals) |
| `ctx.lig_types`, `ctx.env_types` | atom typing (donor, acceptor, hydrophobic, charge, metal_weight, metal_free); may be `None` |
| `ctx.center` | centre of the site |
| `ctx.lig_index`, `ctx.env_index` | positions of those atoms in the full ligand and environment |

Example, `qmdock/learn/plugins/halogen_contacts.py`:

    import numpy as np
    from scipy.spatial.distance import cdist

    from qmdock.learn.extra import feature


    @feature("halogen_polar_contacts", "halogen_count")
    def halogen_contacts(ctx):
        halogen = np.isin(ctx.lig_el, ("F", "Cl", "Br", "I"))
        polar = np.isin(ctx.env_el, ("N", "O"))
        n_poses = len(ctx.poses)
        contacts = np.zeros(n_poses)
        if halogen.any() and polar.any():
            for k in range(n_poses):
                contacts[k] = (cdist(ctx.poses[k][halogen], ctx.env_xyz[polar]) < 3.5).sum()
        return {"halogen_polar_contacts": contacts, "halogen_count": np.full(n_poses, float(halogen.sum()))}

Rules, checked at run time with an error message when broken:

- names are lower-case letters, digits and `_`, unique, and not `id`, `rmsd`, `metal`, `logKd`, `n_rot`, `pkd_pred`
- the function returns exactly the declared names, each of shape (poses,)

Rules that are not checked, and matter most:

- no leakage: a feature must not use the crystal pose or the site centre when it was set from the crystal ligand (`centroid_dist` was removed for this reason, it carried 61% of the gain)
- use only the pose, the receptor and the ligand, so the feature exists when you dock a new complex
- keep it fast: it runs for every pose of every docking

Try it on one complex before building tables:

    echo 1a42 > one.txt
    python crystal_features.py --data NEWDIR --ids one.txt --options dock_options_train.txt --work /tmp/cf --out /tmp/one.csv
    head -c 600 /tmp/one.csv

The old models keep working with the plugin installed: they only read the columns they were trained on.

## Retraining with the new features

Old tables do not contain the new column, so rebuild them for all training data:

- crystal tables: the four `crystal_features.py` commands of step 4 in `STEPS.md`
- pose tables: the two `learn_table.py` commands of step 3, which reuse the existing docking runs and need no re-docking

Then train as above with a new name (`aff_v2`, `rescorer_v2`). The affinity cross-validation prints the same folds with and without the plugin features:

    terms (GBM + metal fine-tune)     n  pearson ...
    without plugin features (GBM)     n  pearson ...

For the pose re-scorer, run `learn_train.py` twice, once with `--drop halogen_polar_contacts halogen_count` and once without, and compare the top-1 success lines of the cross-validation.

## Accepting a new model

1. Cross-validation with whole clusters held out improves over the line without the new feature or data.
2. Only then look at the 213 and CASF test lines printed by the trainer. They must not be used to choose features, parameters or rounds.
3. Dock the test sets with the new models in a new run folder, so the old results stay:

        sed 's#models/rescorer_w.json#models/rescorer_v2.json#; s#models/aff_final#models/aff_v2#' dock_options.txt > dock_options_v2.txt
        python run_all.py --data split_dir_w --options dock_options_v2.txt --out runs/n213_v2

   and the same for CASF and the held-out sets as in step 5 of `STEPS.md`. The pose success rate and the `top1_pkd` correlation of `analysis/` must not get worse.
4. Commit the new model files under `models/` and `dock_options_v2.txt`, and keep the old files, so every result can be reproduced.

## Tuning

Hyperparameters are in `qmdock/learn/ranker.py` (`DEFAULT_PARAMS`, `--rounds` of `learn_train.py`) and in `GBM` of `qmdock/learn/affinity.py`. Change them only with the cross-validation numbers in front of you, never with the test sets.
