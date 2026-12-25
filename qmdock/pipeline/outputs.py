import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem

from qmdock.chem.elements import METALS
from qmdock.config import BEST_COMPLEX_FILE, CLUSTERS_FILE, POSES_FILE, RESULTS_FILE, SUMMARY_FILE
from qmdock.chem.pdb_io import write_xyz
from qmdock.qm.pool import log
from qmdock.rank_weights import load_rank_weights, rank_scores
from qmdock.search.clustering import sym_rmsd


def consensus_order(ok, weight, rank=None, metal=None):
    ok = ok.copy()
    ok["rank_score"] = rank_scores(ok, rank, metal)
    if rank is not None:
        return ok.sort_values(["level", "rank_score"], ascending=[False, True])
    if weight <= 0 or len(ok) < 2:
        return ok.sort_values(["level", "e_final"], ascending=[False, True])
    ok = ok.copy()
    z = lambda s: (s - s.mean()) / (s.std() if s.std() and s.std() == s.std() else 1.0)
    ok["blend"] = ok.groupby("level").e_final.transform(z) + weight * ok.groupby("level").fast_score.transform(z)
    return ok.sort_values(["level", "blend"], ascending=[False, True]).drop(columns="blend")


def nearest_metal_symbol(receptor, sel):
    if receptor is None or not sel.centers:
        return None
    metals = np.nonzero(np.isin(receptor.elements, METALS))[0]
    if not len(metals):
        return None
    centre = np.array(sel.centers[0])
    nearest = metals[int(np.argmin(np.linalg.norm(receptor.coords[metals] - centre, axis=1)))]
    return str(receptor.elements[nearest])


def pose_table(sel, res, weight=0.0, rank=None, metal=None):
    poses = sel.poses
    rows = []
    for p in range(len(poses)):
        s1 = res.stage1.get(p, {"status": "not_evaluated"})
        status = "transfer_rejected" if p in sel.rejected else s1["status"]
        row = {"pose": p, "site": int(poses.site[p]), "conformer": int(poses.conf[p]),
               "fast_score": float(poses.score[p]), "status": status}
        if sel.groups:
            row["cluster"] = res.cluster_of.get(p)
        if sel.origin is not None:
            row["pool_index"] = int(sel.origin[p])
        for k in ("n_atoms", "n_residues", "cluster_charge", "pocket_id", "pocket_poses", "skipped_units",
                  "truncated_units", "scf_attempt", "uhf", "spin_note", "spin_confidence", "e_int", "e_int_site", "e_int_rest", "strain", "strain_raw", "e_bind", "e_bind_raw", "fast_strain"):
            if k in s1:
                row[k] = s1[k]
        if p in res.relaxed:
            row.update({k: v for k, v in res.relaxed[p].items() if k not in ("coords", "lig_e")})
        row.update(res.thermo.get(p, {}))
        s3 = res.stage3.get(p)
        if s3 and s3["status"] == "ok":
            row.update(e_int_final=s3["e_int"], strain_final=s3["strain"], e_bind_final=s3["e_bind"],
                       n_atoms_final=s3["n_atoms"], truncated_final=s3["truncated_units"])
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in ("e_bind_relaxed", "e_bind_final"):
        if col not in df:
            df[col] = np.nan
    ok = df[df.status == "ok"].copy()
    ok["level"] = np.where(ok.e_bind_final.notna(), 3, np.where(ok.e_bind_relaxed.notna(), 2, 1))
    ok["e_final"] = ok.e_bind_final.fillna(ok.e_bind_relaxed).fillna(ok.e_bind)
    ok = consensus_order(ok, weight, rank, metal)
    ranked = pd.concat([ok, df[df.status != "ok"]])
    ranked["final_rank"] = np.arange(1, len(ranked) + 1)
    return df, ranked


def write_cluster_table(out, sel, res):
    table = []
    for i, g in enumerate(sel.groups):
        vals = [res.stage1[m]["e_bind"] for m in g["members"] if res.stage1.get(m, {}).get("status") == "ok"]
        table.append({"cluster": i, "size": len(g["members"]), "n_scored": len(vals),
                      "best_fast_score": float(sel.poses.score[g["best"]]), "medoid_pose": g["medoid"],
                      "best_pose": g["best"], "best_qm_e_bind": min(vals) if vals else np.nan,
                      "expanded": i in res.expanded})
    pd.DataFrame(table).to_csv(os.path.join(out, CLUSTERS_FILE), index=False)


def interaction_energy(row):
    for name in ("e_int_final", "e_int_relaxed", "e_int"):
        if name in row and row[name] == row[name]:
            return float(row[name])
    return None


def export_dft(cfg, out, lig, res, ranked, final_coords, best):
    top_ids = [int(p) for p in ranked[(ranked.status == "ok") & (ranked.level == best.level)].pose[:cfg.export_dft]]
    for p in top_ids:
        cl = (res.stage3.get(p) if res.stage3.get(p, {}).get("status") == "ok" else res.stage1[p])["cluster"]
        d = os.path.join(out, "dft_export", f"pose_{p}")
        os.makedirs(d, exist_ok=True)
        write_xyz(os.path.join(d, "complex.xyz"), cl.elements() + lig.elements,
                  np.vstack([cl.coords(), final_coords[p]]), f"pose {p}")
        write_xyz(os.path.join(d, "pocket.xyz"), cl.elements(), cl.coords(), f"pocket for pose {p}")
        write_xyz(os.path.join(d, "ligand.xyz"), lig.elements, final_coords[p], f"ligand pose {p}")
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump({"pose": p, "charge_complex": cl.charge + lig.charge, "charge_pocket": cl.charge,
                       "charge_ligand": lig.charge, "xtb_e_final_kcal": float(ranked[ranked.pose == p].e_final.iloc[0]),
                       "xtb_e_int_kcal": interaction_energy(ranked[ranked.pose == p].iloc[0]),
                       "uhf": (res.stage3.get(p) if res.stage3.get(p, {}).get("status") == "ok"
                               else res.stage1[p]).get("uhf") or 0}, f, indent=2)
    log(f"exported {len(top_ids)} pose(s) for DFT to {os.path.join(out, 'dft_export')}")


def site_metrics(sel, lig, coords, site, receptor):
    heavy = coords[lig.heavy]
    out = {}
    if sel.centers:
        out["best_centroid_to_center_A"] = float(np.linalg.norm(heavy.mean(axis=0) - np.array(sel.centers[site])))
    if receptor is not None:
        metals = receptor.coords[np.isin(receptor.elements, METALS)]
        if len(metals):
            out["best_nearest_metal_A"] = float(np.linalg.norm(heavy[:, None, :] - metals[None], axis=2).min())
    return out


def write_results(cfg, out, lig, sel, res, timings, warnings, receptor=None):
    os.makedirs(out, exist_ok=True)
    if sel.groups:
        write_cluster_table(out, sel, res)
    df, ranked = pose_table(sel, res, cfg.consensus_weight, load_rank_weights(cfg.rank_weights), nearest_metal_symbol(receptor, sel))
    P = len(sel.poses)
    final_coords = {p: res.relaxed[p]["coords"] if p in res.relaxed else res.coords[p] for p in range(P)}
    top = int(ranked.iloc[0].pose)
    ranked["rmsd_to_top"] = [sym_rmsd(final_coords[int(p)][lig.heavy], final_coords[top][lig.heavy], lig.perms)
                             for p in ranked.pose]
    ok = (ranked.status == "ok").to_numpy()
    if cfg.affinity_model and receptor is not None and ok.any():
        from qmdock.learn.affinity import predict_poses
        ranked["pkd_pred"] = np.nan
        ranked.loc[ok, "pkd_pred"] = predict_poses(cfg, receptor, lig, [final_coords[int(p)] for p in ranked.pose[ok]])
    ranked.to_csv(os.path.join(out, RESULTS_FILE), index=False)

    writer = Chem.SDWriter(os.path.join(out, POSES_FILE))
    for _, row in ranked[ranked.status == "ok"].iterrows():
        m = Chem.Mol(lig.mol)
        m.RemoveAllConformers()
        conf = Chem.Conformer(lig.n_atoms)
        for i, xyz in enumerate(final_coords[int(row.pose)]):
            conf.SetAtomPosition(i, [float(v) for v in xyz])
        m.AddConformer(conf)
        m.SetProp("_Name", f"pose_{int(row.pose)}")
        for key in ("final_rank", "e_final", "e_int", "strain", "fast_score", "rmsd_to_top", "pkd_pred"):
            if key in row:
                m.SetProp(key, f"{float(row[key]):.4f}")
        writer.write(m)
    writer.close()

    best = ranked.iloc[0]
    best_cl = (res.stage3.get(top) if res.stage3.get(top, {}).get("status") == "ok" else res.stage1[top])["cluster"]
    if best_cl is not None:
        final_cl = receptor.build_cluster(final_coords[top], cfg.shell, None, cfg.charged_shell) if receptor is not None else None
        if final_cl is not None and final_cl.key != best_cl.key:
            merged = receptor.assemble_cluster(set(best_cl.key[0]) | set(final_cl.key[0]),
                                               set(best_cl.key[1]) | set(final_cl.key[1]), best_cl.skipped)
            best_cl = merged if merged is not None else best_cl
        write_xyz(os.path.join(out, BEST_COMPLEX_FILE), best_cl.elements() + lig.elements,
                  np.vstack([best_cl.coords(), final_coords[top]]), f"best pose {top} e_final {best.e_final:.2f} kcal/mol")
    if cfg.export_dft:
        export_dft(cfg, out, lig, res, ranked, final_coords, best)

    distinct = ranked[(ranked.status == "ok") & (ranked.level == best.level) & (ranked.rmsd_to_top > lig.family_radius)]
    gap = float(distinct.e_final.min() - best.e_final) if len(distinct) else None
    timings = dict(timings)
    timings["qm"] = res.seconds
    site = site_metrics(sel, lig, final_coords[top], int(sel.poses.site[top]), receptor)
    summary = {"best_pose": top, "best_e_final_kcal": float(best.e_final), "best_rank_score": float(best.rank_score), "best_level": int(best.level),
               "gap_to_next_family_kcal": gap, "n_poses_qm": len(res.stage1),
               "n_failed": int((df.status == "scf_failed").sum()), "timings_s": timings,
               "warnings": list(warnings) + list(res.warnings), "ligand_charge": lig.charge,
               "solvent": cfg.solvent, "selection": cfg.selection,
               "n_clusters": len(sel.groups) if sel.groups else None, "n_poses_evaluated": len(res.stage1),
               "n_transfer_rejected": len(sel.rejected), **site}
    if "pkd_pred" in ranked:
        summary["best_pkd_pred"] = float(best.pkd_pred)
    done = {p: r for p, r in res.thermo.items() if r.get("dg_est") is not None}
    if res.thermo:
        pick = top if top in done else (min(done, key=lambda q: done[q]["dg_est"]) if done else None)
        summary["thermo_poses"] = {int(p): r for p, r in res.thermo.items()}
        summary["thermo_top_pose"] = int(pick) if pick is not None else None
        summary["dg_est_top_pose_kcal"] = done[pick]["dg_est"] if pick is not None else None
        summary["dg_est_best_of_k_kcal"] = min(r["dg_est"] for r in done.values()) if done else None
    with open(os.path.join(out, SUMMARY_FILE), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"best pose {top}: {best.e_final:.2f} kcal/mol (level {int(best.level)}), gap to next family {gap}")
    log("timings: " + ", ".join(f"{k} {v:.0f}s" for k, v in timings.items()))
    if site:
        log("best pose location: " + ", ".join(f"{k.replace('best_', '').replace('_A', '')} {v:.1f} A" for k, v in site.items()))
    return ranked, summary
