import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
from rdkit import Chem

from qmdock.config import COST_EXPONENT, HARTREE_TO_KCAL
from qmdock.chem.metals import SCAN_MARGIN_KCAL, cluster_plan, lower, spin_name
from qmdock.chem.spin import cluster_uhf
from qmdock import thermo as thermo_math
from qmdock.chem.strain import relative_strain
from qmdock.qm.jobs import energy_job, freq_job, numbers_of, relax_job, strain_job
from qmdock.chem.elements import METALS
from qmdock.qm.pool import log
from qmdock.search.clustering import spread_members, sym_rmsd


@dataclass
class QMResult:
    stage1: dict
    relaxed: dict
    stage3: dict
    expanded: set
    cluster_of: dict
    coords: dict
    lig_e: dict
    seconds: float
    warnings: list = field(default_factory=list)
    thermo: dict = field(default_factory=dict)


def fast_only_result(sel):
    poses = sel.poses
    stage1, coords = {}, {}
    for p in range(len(poses)):
        coords[p] = poses.coords[p]
        if p in sel.rejected:
            continue
        score = float(poses.score[p])
        stage1[p] = {"status": "ok", "cluster": None, "e_int": score, "strain": 0.0, "strain_raw": 0.0,
                     "e_bind": score, "e_bind_raw": score}
    return QMResult(stage1, {}, {}, set(), {}, coords, {}, 0.0,
                    ["fast stage only: e_final and e_int are the fast docking score, not QM energies"])


def mass_of(numbers):
    table = Chem.GetPeriodicTable()
    return np.array([table.GetMostCommonIsotopeMass(int(z)) for z in numbers])


def spin_of(cluster, cfg, receptor=None):
    return cluster_uhf(cluster, cfg.uhf, receptor)


def choose_relax_poses(ranked, stage1, count, mode):
    if mode == "e_bind" or count >= len(ranked):
        return list(ranked[:count])
    by_interaction = sorted(ranked, key=lambda p: stage1[p]["e_int"])
    position = {p: i for i, p in enumerate(ranked)}
    best_rank = {p: min(position[p], by_interaction.index(p)) for p in ranked}
    return sorted(ranked, key=lambda p: (best_rank[p], position[p]))[:count]


def pocket_members(cluster):
    return {("u", u) for u in cluster.key[0]} | {("r", r) for r in cluster.key[1]}


def pocket_cost(n_pocket, n_ligand):
    return (n_pocket + n_ligand) ** COST_EXPONENT + n_pocket ** COST_EXPONENT


def assign_pockets(receptor, cfg, pids, coord_of, cap, known, n_ligand):
    own = {p: receptor.build_cluster(coord_of[p], cfg.shell, cap, cfg.charged_shell) for p in pids}
    infos = dict(own)
    if not cfg.share_pockets:
        return infos
    groups = []
    for p in pids:
        if own[p] is None:
            continue
        alone = pocket_cost(own[p].n_atoms, n_ligand)
        best = None
        for g in groups:
            union = receptor.build_cluster(np.vstack([coord_of[q] for q in g["poses"] + [p]]),
                                           cfg.shell, cap, cfg.charged_shell)
            if union is None or spin_of(union, cfg, receptor) is None:
                continue
            shared = (len(g["poses"]) + 1) * (union.n_atoms + n_ligand) ** COST_EXPONENT + union.n_atoms ** COST_EXPONENT
            gain = g["separate"] + alone - shared
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, g, union)
        if best is None:
            groups.append({"poses": [p], "cluster": own[p], "separate": alone})
        else:
            _, g, union = best
            g["poses"].append(p)
            g["cluster"] = union
            g["separate"] += alone
    for g in groups:
        shared, k = g["cluster"], len(g["poses"])
        wanted = pocket_members(shared)
        saving = shared.n_atoms ** COST_EXPONENT
        reusable = [(k * ((c.n_atoms + n_ligand) ** COST_EXPONENT - (shared.n_atoms + n_ligand) ** COST_EXPONENT), c)
                    for c in known.values() if spin_of(c, cfg, receptor) is not None and wanted <= pocket_members(c)]
        reusable = [(extra, c) for extra, c in reusable if extra < saving]
        if reusable:
            shared = min(reusable, key=lambda item: item[0])[1]
        for p in g["poses"]:
            infos[p] = shared
    return infos


class Session:
    def __init__(self, cfg, receptor, runner):
        self.cfg = cfg
        self.receptor = receptor
        self.runner = runner
        self.pocket_energy = {}
        self.clusters = {}
        self.fragment_cache = {}
        self.pocket_ids = {}
        self.site_cluster = None
        self.site_coords = None
        self.spin_cache = {}
        self.noted = set()
        self.freq_cache = {}
        self.lock = threading.Lock()
        self.spin_lock = threading.Lock()

    def spin(self, cl):
        with self.lock:
            hit = self.spin_cache.get(cl.key)
        if hit is not None:
            return hit["uhf"]
        return spin_of(cl, self.cfg, self.receptor)

    def spin_notes(self, cl):
        if self.cfg.uhf != "auto":
            return [], "high"
        plan = cluster_plan(self.receptor, cl)
        notes, confidence = list(plan.notes), plan.confidence
        with self.lock:
            info = self.spin_cache.get(cl.key)
        if info is not None and info["gap"] is not None:
            notes.append(f"spin check at uhf {info['rule']} vs {info['alternative']}: {info['gap']:+.1f} kcal/mol, "
                         f"using uhf {info['uhf']}")
            if info["uhf"] != info["rule"]:
                confidence = lower(confidence, "low")
        return notes, confidence

    def resolve_spins(self, clusters):
        cfg = self.cfg
        if cfg.uhf != "auto" or not cfg.spin_scan:
            return
        with self.spin_lock:
            todo = {}
            for cl in clusters:
                if cl is None or cl.key in todo:
                    continue
                with self.lock:
                    if cl.key in self.spin_cache or self.pocket_energy.get(cl.key) is not None:
                        continue
                plan = cluster_plan(self.receptor, cl)
                if plan.scan_site is None or len(plan.scan_options) < 2:
                    continue
                if (cl.electrons() - plan.scan_options[0]) % 2:
                    continue
                todo[cl.key] = (cl, plan)
            if not todo:
                return
            jobs = [energy_job(("spin", key, u), numbers_of(cl.elements()), cl.coords(), cl.charge, cfg, u)
                    for key, (cl, plan) in todo.items() for u in plan.scan_options]
            res = self.runner.map(jobs, f"spin check ({len(todo)} pocket(s))")
            for key, (cl, plan) in todo.items():
                rule = plan.scan_options[0]
                energies = {u: res[("spin", key, u)]["energy"] for u in plan.scan_options
                            if res[("spin", key, u)]["ok"]}
                choice, gap, alternative = rule, None, plan.scan_options[1]
                if rule in energies and alternative in energies:
                    gap = (energies[rule] - energies[alternative]) * HARTREE_TO_KCAL
                    if gap > SCAN_MARGIN_KCAL:
                        choice = alternative
                elif energies and rule not in energies:
                    choice = min(energies, key=energies.get)
                if gap is not None:
                    verdict = "keeping the chemistry-based assumption" if choice == rule else "switching spin state"
                    log(f"  spin check for {plan.scan_site.label}: uhf {rule} vs {alternative}: "
                        f"{gap:+.1f} kcal/mol (alternative minus assumed, margin {SCAN_MARGIN_KCAL:g}); {verdict}")
                with self.lock:
                    self.spin_cache[key] = {"uhf": choice, "gap": gap, "rule": rule, "alternative": alternative}
                    if choice in energies:
                        self.pocket_energy[key] = energies[choice]
                        self.clusters[key] = cl

    def pocket_id(self, key):
        with self.lock:
            return self.pocket_ids.setdefault(key, len(self.pocket_ids))

    def site_pockets(self, lig, pids, coord_of, max_atoms):
        cfg = self.cfg
        own = {p: self.receptor.build_cluster(coord_of[p], cfg.shell, max_atoms, cfg.charged_shell) for p in pids}
        with self.lock:
            site, coords = self.site_cluster, self.site_coords
        if site is not None:
            members = pocket_members(site)
            if all(own[p] is None or pocket_members(own[p]) <= members for p in pids):
                return {p: (site if own[p] is not None else None) for p in pids}
        stack = [coord_of[p] for p in pids if own[p] is not None]
        if coords is not None:
            stack.append(coords)
        if not stack:
            return None
        every = np.vstack(stack)
        shared = self.receptor.build_cluster(every, cfg.shell, max_atoms, cfg.charged_shell)
        if shared is None or self.spin(shared) is None:
            log("  site pocket not usable; scoring each pose with its own pocket")
            return None
        if cfg.site_max_atoms and shared.n_atoms > cfg.site_max_atoms:
            log(f"  site pocket has {shared.n_atoms} atoms (limit {cfg.site_max_atoms}); "
                "scoring each pose with its own pocket")
            return None
        sizes = [c.n_atoms for c in own.values() if c is not None]
        ratio = pocket_cost(shared.n_atoms, lig.n_atoms) / (sum(pocket_cost(n, lig.n_atoms) for n in sizes) / len(sizes))
        log(f"  site pocket: {shared.n_atoms} atoms shared by {len(sizes)} pose(s) "
            f"(per-pose mean {sum(sizes) / len(sizes):.0f}); QM cost per pose about x{ratio:.1f}")
        if site is not None:
            log(f"  site pocket grew from {site.n_atoms} to {shared.n_atoms} atoms; poses scored earlier used the smaller pocket")
        with self.lock:
            self.site_cluster, self.site_coords = shared, every
        return {p: (shared if own[p] is not None else None) for p in pids}

    def fragments_for(self, coords):
        cfg, rec = self.cfg, self.receptor
        found = rec.contact_groups(coords, cfg.fragment_cutoff, cfg.charged_shell)
        if found is None:
            return []
        res, units, _ = found
        site = rec.metal_site(res)
        groups = [((), tuple(sorted(site)))] if site else []
        groups += [((), (r,)) for r in sorted(res) if r not in site]
        groups += [((u,), ()) for u in sorted(units)]
        out = []
        for chosen_units, chosen_res in groups:
            key = (tuple(sorted(chosen_units)), tuple(sorted(chosen_res)))
            if key not in self.fragment_cache:
                self.fragment_cache[key] = rec.assemble_cluster(chosen_units, chosen_res)
            if self.fragment_cache[key] is not None:
                out.append(self.fragment_cache[key])
        return out

    def evaluate_fragments(self, lig, pids, coord_of, lig_e_of, lig_rel_of):
        cfg = self.cfg
        frags = {p: self.fragments_for(coord_of[p]) for p in pids}
        unique = {f.key: f for fs in frags.values() for f in fs}
        self.resolve_spins(list(unique.values()))
        need = {}
        for k, f in unique.items():
            if self.spin(f) is not None and k not in self.pocket_energy:
                need[k] = f
        jobs = [energy_job(("pocket", k), numbers_of(f.elements()), f.coords(), f.charge, cfg, self.spin(f))
                for k, f in need.items()]
        n_new = len(jobs)
        for p in pids:
            for f in frags[p]:
                if self.spin(f) is None:
                    continue
                numbers = np.concatenate([numbers_of(f.elements()), lig.numbers])
                jobs.append(energy_job(("pair", p, f.key), numbers, np.vstack([f.coords(), coord_of[p]]),
                                       f.charge + lig.charge, cfg, self.spin(f)))
        res = self.runner.map(jobs, f"fragment energies ({n_new} new fragments, {len(jobs) - n_new} "
                                    f"ligand-fragment pairs for {len(pids)} poses)")
        with self.lock:
            for k, f in need.items():
                r = res[("pocket", k)]
                self.pocket_energy[k] = r["energy"] if r["ok"] else None
                self.clusters[k] = f
        rows = {}
        for p in pids:
            total, used, bad, charge, site_part = 0.0, 0, 0, 0, 0.0
            for f in frags[p]:
                r = res.get(("pair", p, f.key))
                e_frag = self.pocket_energy.get(f.key)
                if r is None or not r["ok"] or e_frag is None:
                    bad += 1
                    continue
                part = r["energy"] - e_frag - lig_e_of[p]
                total += part
                if any(el in METALS for el in f.elements()):
                    site_part += part
                used += 1
                charge += f.charge
            own = self.receptor.build_cluster(coord_of[p], max(cfg.shell, cfg.fragment_cutoff), cfg.relax_cap, cfg.charged_shell)
            row = {"cluster": own, "skipped_units": bad, "truncated_units": 0, "pocket_id": None,
                   "pocket_poses": len(pids)}
            if own is None or used == 0 or bad > 0.25 * len(frags[p]):
                row["status"] = "no_pocket" if used == 0 else "scf_failed"
            else:
                e_int = total * HARTREE_TO_KCAL
                strain = (lig_rel_of[p] - lig.e_ref) * HARTREE_TO_KCAL
                strain_raw = (lig_e_of[p] - lig.e_ref) * HARTREE_TO_KCAL
                row.update(status="ok", scf_attempt=1, n_atoms=own.n_atoms + lig.n_atoms, n_residues=used,
                           cluster_charge=charge, e_int=e_int, strain=strain, strain_raw=strain_raw,
                           e_int_site=site_part * HARTREE_TO_KCAL, e_int_rest=(total - site_part) * HARTREE_TO_KCAL,
                           e_bind=e_int + strain, e_bind_raw=e_int + strain_raw, e_complex=float("nan"),
                           uhf=self.spin(own) or 0)
            rows[p] = row
        return rows

    def evaluate(self, lig, pids, coord_of, lig_e_of, max_atoms, lig_rel_of=None):
        cfg = self.cfg
        lig_rel_of = lig_e_of if lig_rel_of is None else lig_rel_of
        if cfg.pocket_mode == "fragments":
            return self.evaluate_fragments(lig, pids, coord_of, lig_e_of, lig_rel_of)
        with self.lock:
            known = {k: c for k, c in list(self.clusters.items()) if self.pocket_energy.get(k) is not None}
        infos = self.site_pockets(lig, pids, coord_of, max_atoms) if cfg.pocket_mode == "site" else None
        if infos is None:
            infos = assign_pockets(self.receptor, cfg, pids, coord_of, max_atoms, known, lig.n_atoms)
        self.resolve_spins([infos[p] for p in pids])
        need = {}
        for p in pids:
            cl = infos[p]
            if cl is not None and self.spin(cl) is not None and cl.key not in self.pocket_energy:
                need[cl.key] = cl
        shared_by = Counter(cl.key for cl in infos.values() if cl is not None)
        jobs = [energy_job(("pocket", k), numbers_of(cl.elements()), cl.coords(), cl.charge, cfg, self.spin(cl))
                for k, cl in need.items()]
        with self.lock:
            ready = {k for k, v in self.pocket_energy.items() if v is not None}
        n_pockets = len(jobs)
        for p in pids:
            cl = infos[p]
            if cl is not None and self.spin(cl) is not None and (cl.key in need or cl.key in ready):
                numbers = np.concatenate([numbers_of(cl.elements()), lig.numbers])
                jobs.append(energy_job(("complex", p), numbers, np.vstack([cl.coords(), coord_of[p]]),
                                       cl.charge + lig.charge, cfg, self.spin(cl)))
        for cl in {c.key: c for c in (infos[p] for p in pids) if c is not None}.values():
            for note in self.spin_notes(cl)[0]:
                if note not in self.noted:
                    self.noted.add(note)
                    log(f"  metal site: {note}")
        res = self.runner.map(jobs, f"pocket and complex energies ({n_pockets} new pockets, "
                                    f"{len(jobs) - n_pockets} complexes for {len(pids)} poses)")
        with self.lock:
            for k, cl in need.items():
                r = res[("pocket", k)]
                self.pocket_energy[k] = r["energy"] if r["ok"] else None
                self.clusters[k] = cl
        rows = {}
        for p in pids:
            cl = infos[p]
            r = res.get(("complex", p))
            if cl is None or self.pocket_energy.get(cl.key) is None:
                r = None
            row = {"cluster": cl, "skipped_units": cl.skipped if cl else 0,
                   "truncated_units": cl.truncated if cl else 0,
                   "pocket_id": self.pocket_id(cl.key) if cl else None,
                   "pocket_poses": shared_by[cl.key] if cl else 0}
            if cl is not None and self.spin(cl) is None:
                row["status"] = "odd_electron"
            elif r is None or not r["ok"]:
                row["status"] = "no_pocket" if r is None else "scf_failed"
            else:
                e_pocket = self.pocket_energy[cl.key]
                e_int = (r["energy"] - e_pocket - lig_e_of[p]) * HARTREE_TO_KCAL
                strain = (lig_rel_of[p] - lig.e_ref) * HARTREE_TO_KCAL
                strain_raw = (lig_e_of[p] - lig.e_ref) * HARTREE_TO_KCAL
                row.update(status="ok", scf_attempt=r["attempt"], n_atoms=cl.n_atoms + lig.n_atoms,
                           n_residues=cl.n_residues, cluster_charge=cl.charge, e_int=e_int, strain=strain,
                           strain_raw=strain_raw, e_bind=e_int + strain, e_bind_raw=e_int + strain_raw,
                           e_complex=r["energy"], uhf=self.spin(cl))
                notes, confidence = self.spin_notes(cl)
                if notes:
                    row["spin_note"] = "; ".join(notes)
                    row["spin_confidence"] = confidence
            rows[p] = row
        return rows

    def ligand_energies(self, lig, sel, pids, coords, lig_e, lig_rel):
        cfg = self.cfg
        heavy = np.where(lig.heavy)[0]
        if sel.flex:
            need = [p for p in pids if p not in lig_rel]
            jobs = [strain_job(("lig", p), lig.numbers, coords[p], heavy, lig.charge, cfg) for p in need]
            for key, r in self.runner.map(jobs, "ligand strain (restrained relaxation)").items():
                if r["ok"]:
                    lig_e[key[1]] = r["e_start"]
                    lig_rel[key[1]] = r["energy"]
            return
        conformer = {p: int(sel.poses.conf[p]) for p in pids}
        need = sorted({c for c in conformer.values() if c in lig.conf_e and c not in lig.conf_rel})
        jobs = [strain_job(("lig", c), lig.numbers, lig.conf_coords[c], heavy, lig.charge, cfg) for c in need]
        for key, r in self.runner.map(jobs, "ligand strain (restrained relaxation)").items():
            if r["ok"]:
                lig.conf_rel[key[1]] = r["energy"]
        for p, c in conformer.items():
            if c in lig.conf_rel:
                lig_e[p] = lig.conf_e[c]
                lig_rel[p] = lig.conf_rel[c]

    def relax_cluster(self, cluster, ligand_coords):
        cap = self.cfg.relax_cap
        if cap is None or cluster.n_atoms <= cap:
            return cluster
        small = self.receptor.build_cluster(ligand_coords, self.cfg.shell, cap, self.cfg.charged_shell)
        return cluster if small is None or self.spin(small) is None else small

    def valid(self, sel, lig, p):
        return p not in sel.rejected and (sel.flex or int(sel.poses.conf[p]) in lig.conf_e)

    def expand_clusters(self, lig, sel, stage1, coords, lig_e, lig_rel):
        cfg = self.cfg
        groups = sel.groups
        cluster_of = {m: i for i, g in enumerate(groups) for m in g["members"]}
        best_of = {}
        for i, g in enumerate(groups):
            vals = [stage1[m]["e_bind"] for m in g["members"] if stage1.get(m, {}).get("status") == "ok"]
            if vals:
                best_of[i] = min(vals)
        expanded = set()
        if best_of:
            lowest = min(best_of.values())
            expanded = set([i for i, e in sorted(best_of.items(), key=lambda kv: kv[1])
                            if e - lowest <= cfg.expand_window][:cfg.cluster_expand])
            extra = []
            for i in sorted(expanded):
                done = [m for m in groups[i]["members"] if m in stage1]
                extra += spread_members(sel.dist, done, groups[i]["members"], cfg.expand_members)
            extra = [p for p in extra if self.valid(sel, lig, p)]
            self.ligand_energies(lig, sel, extra, coords, lig_e, lig_rel)
            extra = [p for p in extra if p in lig_rel]
            log(f"expanding {len(expanded)} best cluster(s) with {len(extra)} more poses")
            if extra:
                stage1.update(self.evaluate(lig, extra, coords, lig_e, cfg.cluster_cap_for(lig.n_atoms), lig_rel))
        return cluster_of, expanded

    def free_ligand_entropy(self, lig, results, key):
        r = results.get(key)
        if r is None or not r["ok"]:
            return None
        masses = mass_of(lig.numbers)
        freq = thermo_math.vibrational_frequencies(r["hessian"], masses, r["pos"])
        return thermo_math.entropy_terms(masses, r["pos"], freq, self.cfg.temperature, self.cfg.entropy_cutoff,
                                         self.cfg.entropy_scale)

    def full_thermo(self, lig, sel, res):
        cfg = self.cfg
        chosen = []
        for p in sorted(res.stage1, key=lambda q: res.stage1[q]["e_bind"]):
            if len(chosen) >= cfg.full_top:
                break
            if all(sym_rmsd(res.coords[p][lig.heavy], res.coords[q][lig.heavy], lig.perms) >= cfg.full_distinct
                   for q in chosen):
                chosen.append(p)
        lig_e, lig_rel = {}, {}
        self.ligand_energies(lig, sel, chosen, res.coords, lig_e, lig_rel)
        cap = cfg.full_cap or None
        gas = replace(cfg, solvent=None)
        clusters = {p: self.receptor.build_cluster(res.coords[p], cfg.shell, cap, cfg.charged_shell)
                    for p in chosen if p in lig_rel}
        self.resolve_spins([c for c in clusters.values() if c is not None])
        status = {p: ("no_pocket" if clusters.get(p) is None else ("odd_electron" if self.spin(clusters[p]) is None else "ok"))
                  for p in chosen}
        usable = {p: clusters[p] for p in chosen if status[p] == "ok"}
        coords = {p: res.coords[p] for p in usable}
        e_complex_s = {}
        e_lig_s = {p: lig_e[p] for p in usable}
        shift = {}
        relaxed = set()
        smiles = Chem.MolToSmiles(lig.mol)
        jobs = []
        if cfg.full_relax_steps > 0:
            for p, cl in usable.items():
                numbers = np.concatenate([numbers_of(cl.elements()), lig.numbers])
                jobs.append(relax_job(("frelax", p), numbers, np.vstack([cl.coords(), res.coords[p]]),
                                      np.arange(cl.n_atoms, len(numbers)), cl.charge + lig.charge, cfg,
                                      (cl.n_atoms, len(numbers)), lig.charge, steps=cfg.full_relax_steps,
                                      uhf=self.spin(cl) or 0))
            if smiles not in self.freq_cache and lig.conf_e:
                best = min(lig.conf_e, key=lig.conf_e.get)
                jobs.append(freq_job(("freq", smiles), lig.numbers, lig.conf_coords[best], lig.charge, cfg))
            first = self.runner.map(jobs, f"ligand relaxation in {len(usable)} cropped complex(es) ({cfg.full_relax_steps} steps)")
            for p, cl in usable.items():
                r = first.get(("frelax", p))
                if r is None or not r["ok"]:
                    continue
                new = r["pos"][cl.n_atoms:]
                moved = float(np.sqrt(((new[lig.heavy] - res.coords[p][lig.heavy]) ** 2).sum(axis=1).mean()))
                if moved > cfg.relax_max_shift:
                    log(f"  pose {p} moved {moved:.2f} A in the cropped complex (limit {cfg.relax_max_shift}); unrelaxed geometry kept")
                    continue
                coords[p], e_complex_s[p], e_lig_s[p], shift[p] = new, r["energy"], r["lig_energy"], moved
                relaxed.add(p)
            jobs = []
            freq_results = {k: v for k, v in first.items() if k[0] == "freq"}
        else:
            freq_results = {}
        queued = set()
        for p, cl in usable.items():
            u = self.spin(cl)
            numbers = np.concatenate([numbers_of(cl.elements()), lig.numbers])
            pos = np.vstack([cl.coords(), coords[p]])
            charge = cl.charge + lig.charge
            if p not in relaxed:
                jobs.append(energy_job(("cplx_s", p), numbers, pos, charge, cfg, u))
            jobs.append(energy_job(("cplx_g", p), numbers, pos, charge, gas, u))
            jobs.append(energy_job(("lig_g", p), lig.numbers, coords[p], lig.charge, gas, 0))
            if cl.key not in queued:
                queued.add(cl.key)
                if self.pocket_energy.get(cl.key) is None:
                    jobs.append(energy_job(("pock_s", cl.key), numbers_of(cl.elements()), cl.coords(), cl.charge, cfg, u))
                jobs.append(energy_job(("pock_g", cl.key), numbers_of(cl.elements()), cl.coords(), cl.charge, gas, u))
        if smiles not in self.freq_cache and ("freq", smiles) not in freq_results and lig.conf_e:
            best = min(lig.conf_e, key=lig.conf_e.get)
            jobs.append(freq_job(("freq", smiles), lig.numbers, lig.conf_coords[best], lig.charge, cfg))
        sizes = sorted({c.n_atoms + lig.n_atoms for c in usable.values()})
        results = self.runner.map(jobs, f"full QM terms for {len(usable)} pose(s) (cropped complexes of {sizes} atoms, "
                                        f"gas phase and {cfg.solvent or 'no solvent'})")
        results.update(freq_results)
        if smiles not in self.freq_cache:
            self.freq_cache[smiles] = self.free_ligand_entropy(lig, results, ("freq", smiles))
        entropy = self.freq_cache.get(smiles)
        energy = lambda key: results[key]["energy"] if key in results and results[key]["ok"] else None
        out = {}
        for p in chosen:
            row = {"thermo_status": status[p]}
            if status[p] == "ok":
                cl = usable[p]
                e_cs = e_complex_s.get(p, energy(("cplx_s", p)))
                e_ps = self.pocket_energy.get(cl.key)
                if e_ps is None:
                    e_ps = energy(("pock_s", cl.key))
                parts = [e_cs, e_ps, energy(("cplx_g", p)), energy(("pock_g", cl.key)), energy(("lig_g", p))]
                if any(v is None for v in parts):
                    row["thermo_status"] = "scf_failed"
                else:
                    e_cs, e_ps, e_cg, e_pg, e_lg = parts
                    e_int_solv = (e_cs - e_ps - e_lig_s[p]) * HARTREE_TO_KCAL
                    e_int_gas = (e_cg - e_pg - e_lg) * HARTREE_TO_KCAL
                    strain = (e_lig_s[p] - lig.e_ref) * HARTREE_TO_KCAL if p in relaxed else (lig_rel[p] - lig.e_ref) * HARTREE_TO_KCAL
                    row.update(thermo_atoms=cl.n_atoms + lig.n_atoms, thermo_relaxed=p in relaxed,
                               thermo_shift=shift.get(p, 0.0), e_int_solv=e_int_solv, e_int_gas=e_int_gas,
                               desolvation=e_int_solv - e_int_gas, strain_full=strain, e_bind_solv=e_int_solv + strain)
                    if entropy is not None:
                        row.update({k: entropy[k] for k in ("ts_trans", "ts_rot", "ts_soft", "minus_tds", "n_imaginary")})
                    row["dg_est"] = row["e_bind_solv"] + (entropy["minus_tds"] if entropy is not None else 0.0)
            out[p] = row
        done = [(p, r) for p, r in out.items() if r.get("dg_est") is not None]
        for p, r in sorted(done, key=lambda item: item[1]["dg_est"]):
            log(f"  pose {p}{' (relaxed)' if r['thermo_relaxed'] else ''}: dE_int(solv) {r['e_int_solv']:.1f}, "
                f"dE_int(gas) {r['e_int_gas']:.1f}, desolvation {r['desolvation']:+.1f}, strain {r['strain_full']:.1f}, "
                f"-T*dS {r.get('minus_tds', float('nan')):.1f}, dG_est {r['dg_est']:.1f} kcal/mol")
        return out

    def run(self, lig, sel):
        cfg = self.cfg
        if cfg.fast_only:
            res = fast_only_result(sel)
            if cfg.strain_weight:
                strain = relative_strain(lig.mol, sel.poses.coords)
                if strain is None:
                    res.warnings.append("strain term skipped: no MMFF parameters for this ligand")
                else:
                    for p, row in res.stage1.items():
                        row["fast_strain"] = float(strain[p])
                        for key in ("e_int", "e_bind", "e_bind_raw"):
                            row[key] += cfg.strain_weight * float(strain[p])
            if cfg.full_top > 0:
                t0 = time.time()
                res.thermo = self.full_thermo(lig, sel, res)
                res.seconds = time.time() - t0
            return res
        t = time.time()
        warnings = []
        poses = sel.poses
        P = len(poses)
        coords = {p: poses.coords[p] for p in range(P)}
        lig_e, lig_rel = {}, {}
        wanted = [p for p in (sel.first if sel.flex else range(P)) if self.valid(sel, lig, p)]
        self.ligand_energies(lig, sel, wanted, coords, lig_e, lig_rel)
        stage1 = self.evaluate(lig, [p for p in sel.first if p in lig_rel], coords, lig_e, cfg.cluster_cap_for(lig.n_atoms), lig_rel)
        cluster_of, expanded = {}, set()
        if sel.groups:
            cluster_of, expanded = self.expand_clusters(lig, sel, stage1, coords, lig_e, lig_rel)
        ok1 = sorted([p for p, r in stage1.items() if r["status"] == "ok"], key=lambda p: stage1[p]["e_bind"])
        if not ok1:
            counts = dict(Counter(r["status"] for r in stage1.values()))
            raise RuntimeError(f"no pose could be scored by QM: {counts}. Check that the receptor "
                               "is protonated (explicit hydrogens)")
        log(f"stage 1 done: {len(ok1)} scored, best {stage1[ok1[0]]['e_bind']:.2f} kcal/mol")

        relaxed, jobs, atoms = {}, [], {}
        for p in choose_relax_poses(ok1, stage1, cfg.relax_top, cfg.relax_select):
            cl = self.relax_cluster(stage1[p]["cluster"], coords[p])
            numbers = np.concatenate([numbers_of(cl.elements()), lig.numbers])
            pos = np.vstack([cl.coords(), coords[p]])
            atoms[p] = cl.n_atoms
            jobs.append(relax_job(("relax", p), numbers, pos, np.arange(cl.n_atoms, len(numbers)),
                                  cl.charge + lig.charge, cfg, (cl.n_atoms, len(numbers)), lig.charge,
                                  uhf=self.spin(cl) or 0))
        for key, r in self.runner.map(jobs, "ligand relaxation").items():
            p = key[1]
            if not r["ok"]:
                warnings.append(f"relaxation failed for pose {p}: {r['error']}")
                continue
            new = r["pos"][atoms[p]:]
            shift = float(np.sqrt(((new[lig.heavy] - coords[p][lig.heavy]) ** 2).sum(axis=1).mean()))
            if shift > cfg.relax_max_shift:
                warnings.append(f"pose {p} moved {shift:.2f} A during relaxation (limit {cfg.relax_max_shift}); "
                                "relaxed geometry discarded")
                continue
            e_bind = stage1[p]["e_bind_raw"] + (r["energy"] - r["e_start"]) * HARTREE_TO_KCAL
            strain = (r["lig_energy"] - lig.e_ref) * HARTREE_TO_KCAL
            relaxed[p] = {"coords": new, "lig_e": r["lig_energy"], "e_bind_relaxed": e_bind,
                          "e_int_relaxed": e_bind - strain, "strain_relaxed": strain, "relax_shift": shift,
                          "relax_steps_used": r["steps"], "relax_atoms": atoms[p],
                          "relax_converged": r.get("converged", True), "relax_gmax": r.get("gmax", float("nan"))}

        if relaxed:
            done = sum(1 for v in relaxed.values() if v["relax_converged"])
            log(f"  relaxation converged for {done} of {len(relaxed)} poses (fmax {cfg.relax_fmax}, {cfg.relax_steps} steps)")
            if done < len(relaxed):
                warnings.append(f"{len(relaxed) - done} of {len(relaxed)} relaxations did not converge within "
                                f"{cfg.relax_steps} steps; their relaxed energies are upper bounds")
        order2 = sorted(ok1, key=lambda p: (p not in relaxed,
                                            relaxed[p]["e_bind_relaxed"] if p in relaxed else stage1[p]["e_bind"]))
        cand = [p for p in order2[:cfg.final_top] if p in relaxed]
        coords_f = {p: relaxed[p]["coords"] for p in cand}
        lig_f = {p: relaxed[p]["lig_e"] for p in cand}
        stage3 = {}
        if cand:
            stage3 = self.evaluate(lig, cand, coords_f, lig_f, cfg.final_cap)
        return QMResult(stage1, relaxed, stage3, expanded, cluster_of, coords, lig_e, time.time() - t, warnings)
