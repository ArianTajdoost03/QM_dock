import numpy as np
import torch

from qmdock.search.poses import diverse
from qmdock.search.sampling import anchor_translations, polish, rodrigues, score_population
from qmdock.search.sampling import place_flex

SNAP_DISTANCE = 2.85
SNAP_REACH = 9.0
SIGMA_LIMITS = (0.25, 3.0)


def heavy_coordinates(C, conf, R, t, dl, tors, lh, step=512):
    out = []
    with torch.no_grad():
        for s in range(0, len(conf), step):
            sl = slice(s, s + step)
            X = place_flex(C, conf[sl], R[sl], t[sl], dl[sl] if tors is not None else None, tors)
            out.append(X[:, lh].cpu().numpy())
    return np.concatenate(out)


def wrap(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def snap_shifts(scorer, heavy_par, rows, child_parent, gen):
    hbond = scorer.pair_heavy.hbond
    env = scorer.env_heavy
    b = len(child_parent)
    device = env.device
    pick = rows[torch.randint(len(rows), (b,), generator=gen, device=device)]
    pos = heavy_par[child_parent, pick]
    dist = torch.cdist(pos, env, compute_mode="donot_use_mm_for_euclid_dist")
    allowed = hbond[pick] > 0
    weight = torch.exp(-dist / 3.0) * allowed * (dist < SNAP_REACH)
    empty = weight.sum(1) <= 0
    weight = torch.where(empty[:, None], allowed.float() + 1e-9, weight)
    target = env[torch.multinomial(weight, 1, generator=gen)[:, 0]]
    away = pos - target
    away = away / away.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return target + away * SNAP_DISTANCE - pos


def evolve(scorer, C, ctr, cfg, gen, tors, anchor, conf, R, t, dl, sc, clash):
    device = scorer.device
    lh = scorer.lh
    K = tors.K if tors is not None else 0
    hbond = scorer.pair_heavy.hbond
    snap_rows = torch.where((hbond > 0).any(1))[0] if hbond is not None else torch.zeros(0, dtype=torch.long, device=device)
    can_cross = K > 0 and bool(tors.defined.any())
    can_snap = len(snap_rows) > 0
    can_anchor = anchor is not None
    sigma = 1.0
    info = {"generations": 0, "children": 0, "snap": 0, "crossover": 0, "anchor": 0, "mutation": 0,
            "improved": 0, "best_before": float(sc[~clash].min()) if (~clash).any() else None}
    for _ in range(cfg.evolve_generations):
        ok = np.where(~clash)[0]
        if len(ok) == 0:
            break
        order = ok[np.argsort(sc[ok])]
        heavy_all = heavy_coordinates(C, conf, R, t, dl, tors, lh)
        leaders = np.array(diverse(heavy_all, order, cfg.evolve_niche, cfg.evolve_parents), dtype=int)
        nl = len(leaders)
        child_parent = torch.as_tensor(np.repeat(np.arange(nl), cfg.evolve_children), device=device)
        lead_t = torch.as_tensor(leaders, device=device)
        p = lead_t[child_parent]
        nb = len(p)
        with torch.no_grad():
            Xl = place_flex(C, conf[lead_t], R[lead_t], t[lead_t], dl[lead_t] if tors is not None else None, tors)
            heavy_par = Xl[:, lh]
            dih = tors.dihedrals(Xl) if can_cross else None
        u = torch.rand(nb, generator=gen, device=device)
        c1 = cfg.evolve_crossover
        c2 = c1 + cfg.evolve_snap
        c3 = c2 + cfg.evolve_anchor
        is_cross = (u < c1) if can_cross else torch.zeros(nb, dtype=torch.bool, device=device)
        is_snap = ((u >= c1) & (u < c2)) if can_snap else torch.zeros(nb, dtype=torch.bool, device=device)
        is_anchor = ((u >= c2) & (u < c3)) if can_anchor else torch.zeros(nb, dtype=torch.bool, device=device)
        is_mut = ~(is_cross | is_snap | is_anchor)
        R_new, t_new, c_new = R[p].clone(), t[p].clone(), conf[p].clone()
        d_new = dl[p].clone() if tors is not None else None
        nm = int(is_mut.sum())
        if nm:
            R_new[is_mut] = rodrigues(cfg.mutation_rotation * sigma * torch.randn(nm, 3, generator=gen, device=device)) @ R_new[is_mut]
            t_new[is_mut] = t_new[is_mut] + cfg.mutation_shift * sigma * torch.randn(nm, 3, generator=gen, device=device)
            swap = torch.rand(nm, generator=gen, device=device) < cfg.evolve_swap
            c_new[is_mut] = torch.where(swap, torch.randint(len(C), (nm,), generator=gen, device=device), c_new[is_mut])
            if tors is not None:
                step = cfg.mutation_torsion * sigma * torch.randn(nm, K, generator=gen, device=device)
                step = step * (torch.rand(nm, K, generator=gen, device=device) < 0.5)
                d_mut = d_new[is_mut] + step
                d_new[is_mut] = torch.where(swap[:, None], torch.zeros_like(d_mut), d_mut)
        nc = int(is_cross.sum())
        if nc:
            partner = (child_parent[is_cross] + torch.randint(1, max(nl, 2), (nc,), generator=gen, device=device)) % nl
            pick = (torch.rand(nc, K, generator=gen, device=device) < 0.5) & tors.defined[None, :]
            delta = wrap(dih[partner] - dih[child_parent[is_cross]]) * pick
            d_new[is_cross] = d_new[is_cross] + delta
        ns = int(is_snap.sum())
        if ns:
            t_new[is_snap] = t_new[is_snap] + snap_shifts(scorer, heavy_par, snap_rows, child_parent[is_snap], gen)
        na = int(is_anchor.sum())
        if na:
            t_new[is_anchor] = anchor_translations(anchor, C, c_new[is_anchor], R_new[is_anchor],
                                                   d_new[is_anchor] if tors is not None else None, tors, gen, cfg)
        Rc, tc, dc = polish(scorer, C, c_new, R_new, t_new, ctr, cfg, gen, cfg.evolve_steps, tors, d_new)
        sc_c, cl_c = score_population(scorer, C, c_new, Rc, tc, tors, dc)
        parent_sc = sc[leaders][child_parent.cpu().numpy()]
        better = (~cl_c) & (sc_c < parent_sc - 1e-3)
        rate = float(better.mean())
        sigma = min(SIGMA_LIMITS[1], sigma * 1.25) if rate > 0.2 else max(SIGMA_LIMITS[0], sigma * 0.8)
        conf, R, t = torch.cat([conf, c_new]), torch.cat([R, Rc]), torch.cat([t, tc])
        if tors is not None:
            dl = torch.cat([dl, dc])
        sc, clash = np.concatenate([sc, sc_c]), np.concatenate([clash, cl_c])
        info["generations"] += 1
        info["children"] += nb
        info["improved"] += int(better.sum())
        info["snap"] += ns
        info["crossover"] += nc
        info["anchor"] += na
        info["mutation"] += nm
        if len(conf) > cfg.evolve_pool:
            ok = np.where(~clash)[0]
            order = ok[np.argsort(sc[ok])]
            heavy_all = heavy_coordinates(C, conf, R, t, dl, tors, lh)
            keep = np.array(sorted(diverse(heavy_all, order, cfg.mutation_dedupe, cfg.evolve_pool)), dtype=int)
            kt = torch.as_tensor(keep, device=device)
            conf, R, t = conf[kt], R[kt], t[kt]
            if tors is not None:
                dl = dl[kt]
            sc, clash = sc[keep], clash[keep]
    ok = np.where(~clash)[0]
    if len(ok) and cfg.evolve_final > 0:
        top = torch.as_tensor(ok[np.argsort(sc[ok])][:cfg.evolve_final], device=device)
        Rc, tc, dc = polish(scorer, C, conf[top], R[top], t[top], ctr, cfg, gen, cfg.opt_steps, tors,
                            dl[top] if tors is not None else None, lr_scale=0.3)
        sc_c, cl_c = score_population(scorer, C, conf[top], Rc, tc, tors, dc)
        conf, R, t = torch.cat([conf, conf[top]]), torch.cat([R, Rc]), torch.cat([t, tc])
        if tors is not None:
            dl = torch.cat([dl, dc])
        sc, clash = np.concatenate([sc, sc_c]), np.concatenate([clash, cl_c])
    info["best_after"] = float(sc[~clash].min()) if (~clash).any() else None
    info["sigma"] = sigma
    return conf, R, t, dl, sc, clash, info
