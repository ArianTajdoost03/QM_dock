import time

import numpy as np
import torch

from qmdock.search.poses import PoseSet, diverse
from qmdock.search.buried import buriedness, inside_radius, seed_threshold
from qmdock.search.scoring import free_points


def adam_step(p, g, m, v, k, lr, b1=0.9, b2=0.999, eps=1e-8):
    m.mul_(b1).add_(g, alpha=1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    p.sub_(lr * (m / (1 - b1 ** k)) / ((v / (1 - b2 ** k)).sqrt() + eps))


def random_rotations(n, gen, device):
    q = torch.randn(n, 4, generator=gen, device=device)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(n, 3, 3)


def rodrigues(w):
    theta = (w.pow(2).sum(1, keepdim=True) + 1e-12).sqrt()
    k = w / theta
    K = torch.zeros(len(w), 3, 3, device=w.device)
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = torch.sin(theta)[:, :, None], torch.cos(theta)[:, :, None]
    return torch.eye(3, device=w.device) + s * K + (1 - c) * (K @ K)


def place(C, idx, R, t):
    return torch.einsum("bij,bnj->bni", R, C[idx]) + t[:, None, :]


def place_flex(C, idx, R, t, dl, tors):
    if tors is None:
        return place(C, idx, R, t)
    return torch.einsum("bij,bnj->bni", R, tors.apply(C[idx], dl)) + t[:, None, :]


def torsion_scan(scorer, C, conf, R, t, dl, tors, cfg):
    K = tors.K
    device = scorer.device
    offs = torch.arange(cfg.scan_angles, device=device, dtype=torch.float32) * (2 * np.pi / cfg.scan_angles)
    A = len(offs)
    step = max(1, scorer.chunk_grid(C.shape[1], K) // A) if scorer.grid is not None else max(1, scorer.chunk(True, False) // A)
    dl = dl.clone()
    with torch.no_grad():
        for _ in range(cfg.torsion_scan):
            for k in range(K):
                best = dl.clone()
                for s in range(0, len(conf), step):
                    sl = slice(s, s + step)
                    b = len(dl[sl])
                    cand = dl[sl][:, None, :].repeat(1, A, 1)
                    cand[:, :, k] = cand[:, :, k] + offs[None, :]
                    flat = cand.reshape(b * A, K)
                    X = place_flex(C, conf[sl].repeat_interleave(A), R[sl].repeat_interleave(A, 0),
                                   t[sl].repeat_interleave(A, 0), flat, tors)
                    sc = scorer.energy(X) if scorer.grid is not None else scorer.evaluate(X, full=False)[0]
                    sc = sc + tors.intra(X)[0] + cfg.torsion_penalty * (1 - torch.cos(flat)).sum(1)
                    pick = sc.reshape(b, A).argmin(1)
                    best[sl] = cand[torch.arange(b, device=device), pick]
                dl = best
    return torch.atan2(torch.sin(dl), torch.cos(dl))


def polish(scorer, C, conf, R0, t0, ctr, cfg, gen, steps, tors=None, dl0=None, lr_scale=1.0):
    outR, outT, outD = [], [], []
    device = scorer.device
    if scorer.grid is not None:
        step = scorer.chunk_grid(C.shape[1], tors.K if tors is not None else 0)
    else:
        step = scorer.chunk(True, False)
    for s in range(0, len(conf), step):
        sl = slice(s, s + step)
        idx, R0b, t0b = conf[sl], R0[sl], t0[sl]
        w = 1e-3 * torch.randn(len(idx), 3, generator=gen, device=device)
        dt = torch.zeros(len(idx), 3, device=device)
        mw, vw, mt, vt = (torch.zeros_like(w), torch.zeros_like(w), torch.zeros_like(dt), torch.zeros_like(dt))
        dl = dl0[sl].clone() if tors is not None else None
        md, vd = (torch.zeros_like(dl), torch.zeros_like(dl)) if tors is not None else (None, None)
        decay = 0.5 ** (1 / max(1, steps // 4))
        for k in range(1, steps + 1):
            w.requires_grad_(True)
            dt.requires_grad_(True)
            if tors is not None:
                dl.requires_grad_(True)
            X = place_flex(C, idx, rodrigues(w) @ R0b, t0b + dt, dl, tors)
            sc = scorer.energy(X)
            excess = torch.relu((X.mean(1) - ctr).norm(dim=1) - cfg.search_radius)
            loss = sc + 10.0 * excess ** 2
            if tors is not None:
                loss = loss + tors.intra(X)[0] + cfg.torsion_penalty * (1 - torch.cos(dl)).sum(1)
                gw, gt, gd = torch.autograd.grad(loss.sum(), [w, dt, dl])
                dl = dl.detach()
                adam_step(dl, gd, md, vd, k, cfg.torsion_lr * decay ** k * lr_scale)
            else:
                gw, gt = torch.autograd.grad(loss.sum(), [w, dt])
            w, dt = w.detach(), dt.detach()
            adam_step(w, gw, mw, vw, k, 0.05 * decay ** k * lr_scale)
            adam_step(dt, gt, mt, vt, k, 0.2 * decay ** k * lr_scale)
        with torch.no_grad():
            outR.append(rodrigues(w) @ R0b)
            outT.append(t0b + dt)
            if tors is not None:
                outD.append(torch.atan2(torch.sin(dl), torch.cos(dl)))
    return torch.cat(outR), torch.cat(outT), (torch.cat(outD) if tors is not None else None)


def score_population(scorer, C, conf, R, t, tors=None, dl=None):
    scores, clashes = [], []
    step = scorer.chunk(False, True)
    with torch.no_grad():
        for s in range(0, len(conf), step):
            sl = slice(s, s + step)
            X = place_flex(C, conf[sl], R[sl], t[sl], dl[sl] if tors is not None else None, tors)
            sc = scorer.evaluate(X, full=False)[0]
            clash = scorer.evaluate(X, full=True)[1]
            if tors is not None:
                e_in, hard = tors.intra(X)
                sc, clash = sc + e_in, clash | hard
            scores.append(sc.cpu().numpy())
            clashes.append(clash.cpu().numpy())
    return np.concatenate(scores), np.concatenate(clashes)


def exact_clash(scorer, X):
    step = scorer.chunk(False, False)
    return torch.cat([scorer.evaluate(X[i:i + step], full=False)[1] for i in range(0, len(X), step)])


def diverse_starts(scorer, C, ranked, conf, Rs, ts, dls, tors, count, cutoff, device):
    heavy = []
    step = max(1, scorer.chunk(False, False))
    with torch.no_grad():
        for s in range(0, len(ranked), step):
            sel = ranked[s:s + step]
            d = torch.as_tensor(dls[sel], device=device) if tors is not None else None
            X = place_flex(C, torch.as_tensor(conf[sel], device=device), torch.as_tensor(Rs[sel], device=device),
                           torch.as_tensor(ts[sel], device=device), d, tors)
            heavy.append(X[:, scorer.lh].cpu().numpy())
    heavy = np.concatenate(heavy)
    kept = diverse(heavy, np.arange(len(ranked)), cutoff, count)
    if len(kept) < count:
        have = set(kept)
        kept = kept + [i for i in range(len(ranked)) if i not in have][:count - len(kept)]
    return ranked[np.array(sorted(kept), dtype=int)]


def exact_scores(scorer, C, idx, conf, Rs, ts, dls, tors, device):
    out = []
    step = scorer.chunk(False, False)
    with torch.no_grad():
        for s in range(0, len(idx), step):
            sel = idx[s:s + step]
            d = torch.as_tensor(dls[sel], device=device) if tors is not None else None
            X = place_flex(C, torch.as_tensor(conf[sel], device=device), torch.as_tensor(Rs[sel], device=device),
                           torch.as_tensor(ts[sel], device=device), d, tors)
            sc = scorer.evaluate(X, full=False)[0]
            if tors is not None:
                sc = sc + tors.intra(X)[0]
            out.append(sc.cpu().numpy())
    return np.concatenate(out)


class Clock:
    def __init__(self, device):
        self.device = device
        self.marks = {}
        self.t = self.now()

    def now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.time()

    def lap(self, name):
        t = self.now()
        self.marks[name] = self.marks.get(name, 0.0) + t - self.t
        self.t = t


def anchor_translations(anchor, C, idx, R, d, tors, gen, cfg):
    b = len(idx)
    device = C.device
    m = anchor.metals[torch.randint(len(anchor.metals), (b,), generator=gen, device=device)]
    a = anchor.donors[torch.multinomial(anchor.weights, b, replacement=True, generator=gen)]
    base = C[idx] if tors is None else tors.apply(C[idx], d)
    local = torch.einsum("bij,bnj->bni", R, base)
    donor = local[torch.arange(b, device=device), a]
    noise = torch.randn(b, 3, generator=gen, device=device)
    noise = noise / noise.norm(dim=1, keepdim=True)
    if anchor.voids is not None and len(anchor.voids):
        pick = anchor.voids[torch.randint(len(anchor.voids), (b,), generator=gen, device=device)]
        toward = pick - m
        toward = toward / toward.norm(dim=1, keepdim=True).clamp_min(1e-6)
        u = toward + 0.35 * noise
    else:
        u = noise
    u = u / u.norm(dim=1, keepdim=True)
    dist = cfg.anchor_min + (cfg.anchor_max - cfg.anchor_min) * torch.rand(b, 1, generator=gen, device=device)
    return m + u * dist - donor


def search(scorer, conf_coords, heavy, center, cfg, seed, site, tors=None, anchor=None):
    device = scorer.device
    gen = torch.Generator(device=device).manual_seed(seed)
    clock = Clock(device)
    centered = conf_coords - conf_coords.mean(axis=1, keepdims=True)
    C = torch.as_tensor(centered, dtype=torch.float32, device=device)
    ctr = torch.as_tensor(center, dtype=torch.float32, device=device)
    n = cfg.n_random
    K = tors.K if tors is not None else 0
    free = 0
    extent = float(np.linalg.norm(centered, axis=2).max())
    scorer.attach_grid(center, cfg.search_radius + cfg.radius_tolerance + extent + 3.0, cfg)
    clock.lap("setup")
    voids = free_points(scorer, ctr, cfg.search_radius)
    n_voids, n_buried, threshold = len(voids), 0, 0.0
    if cfg.void_buriedness > 0 and n_voids:
        points = voids.cpu().numpy()
        depth = buriedness(points, scorer.env_heavy.cpu().numpy())
        threshold = seed_threshold(depth, points, center, cfg.void_buriedness)
        keep = depth >= threshold
        n_buried = int(keep.sum())
        if n_buried:
            voids = voids[torch.as_tensor(keep, device=device)]
    if anchor is not None and len(voids):
        near = torch.cdist(voids, anchor.metals).min(dim=1).values <= 9.0
        anchor.voids = voids[near] if bool(near.any()) else None
    clock.lap("seed_points")
    scores = np.empty(n, dtype=np.float32)
    conf = np.empty(n, dtype=np.int64)
    Rs = np.empty((n, 3, 3), dtype=np.float32)
    ts = np.empty((n, 3), dtype=np.float32)
    dls = np.zeros((n, K), dtype=np.float32)
    step = scorer.chunk_grid(C.shape[1], K) if scorer.grid is not None else scorer.chunk(False, False)
    probe = min(n, 2000) if scorer.grid is not None else n
    with torch.no_grad():
        for s in range(0, n, step):
            b = min(step, n - s)
            idx = torch.randint(len(C), (b,), generator=gen, device=device)
            R = random_rotations(b, gen, device)
            v = torch.randn(b, 3, generator=gen, device=device)
            v = v / v.norm(dim=1, keepdim=True)
            r = cfg.search_radius * torch.rand(b, 1, generator=gen, device=device) ** (1 / 3)
            t = ctr + v * r
            if len(voids):
                pick = voids[torch.randint(len(voids), (b,), generator=gen, device=device)]
                jitter = 0.25 * torch.randn(b, 3, generator=gen, device=device)
                t = torch.where(torch.rand(b, 1, generator=gen, device=device) < 0.75, pick + jitter, t)
            d = tors.random_deltas(b, gen, cfg.torsion_fraction, cfg.torsion_active) if tors is not None else None
            if anchor is not None and cfg.metal_anchor and cfg.anchor_fraction > 0:
                na = int(round(b * cfg.anchor_fraction))
                if na:
                    sel = torch.randperm(b, generator=gen, device=device)[:na]
                    t[sel] = anchor_translations(anchor, C, idx[sel], R[sel], d[sel] if d is not None else None, tors, gen, cfg)
            X = place_flex(C, idx, R, t, d, tors)
            if scorer.grid is not None:
                sc = scorer.energy(X)
                cl = None
                if s < probe:
                    cl = exact_clash(scorer, X[:max(0, min(b, probe - s))])
            else:
                sc, cl = scorer.evaluate(X, full=False)
            if tors is not None:
                e_in, hard = tors.intra(X)
                sc = sc + e_in
                if cl is not None:
                    cl = cl | hard[:len(cl)]
                dls[s:s + b] = d.cpu().numpy()
            if cl is not None:
                free += int((~cl).sum())
            scores[s:s + b] = sc.cpu().numpy()
            conf[s:s + b] = idx.cpu().numpy()
            Rs[s:s + b] = R.cpu().numpy()
            ts[s:s + b] = t.cpu().numpy()
    clock.lap("random")
    reach = max(cfg.n_optimize, int(cfg.grid_shortlist * cfg.n_optimize), int(cfg.start_pool_factor * cfg.n_optimize))
    if scorer.grid is not None:
        short = np.argsort(scores)[:reach]
        scores[short] = exact_scores(scorer, C, short, conf, Rs, ts, dls, tors, device)
        ranked = short[np.argsort(scores[short])]
    else:
        ranked = np.argsort(scores)[:reach]
    if cfg.start_diversity > 0 and len(ranked) > cfg.n_optimize:
        top = diverse_starts(scorer, C, ranked, conf, Rs, ts, dls, tors, cfg.n_optimize, cfg.start_diversity, device)
    else:
        top = ranked[:cfg.n_optimize]
    conf_t = torch.as_tensor(conf[top], device=device)
    dl_t = torch.as_tensor(dls[top], device=device) if tors is not None else None
    clock.lap("shortlist")
    Rf, tf, dlf = polish(scorer, C, conf_t, torch.as_tensor(Rs[top], device=device),
                         torch.as_tensor(ts[top], device=device), ctr, cfg, gen, cfg.opt_steps, tors, dl_t)
    clock.lap("polish")
    sc, clash = score_population(scorer, C, conf_t, Rf, tf, tors, dlf)
    clock.lap("rescore")
    if tors is not None and cfg.torsion_scan > 0 and tors.K >= cfg.scan_min_torsions:
        sel = torch.as_tensor(np.argsort(sc)[:cfg.scan_top], device=device)
        c_s, R_s, t_s = conf_t[sel], Rf[sel], tf[sel]
        d_s = torsion_scan(scorer, C, c_s, R_s, t_s, dlf[sel], tors, cfg)
        Rc, tc, dc = polish(scorer, C, c_s, R_s, t_s, ctr, cfg, gen, cfg.scan_steps, tors, d_s)
        sc_c, cl_c = score_population(scorer, C, c_s, Rc, tc, tors, dc)
        conf_t, Rf, tf, dlf = torch.cat([conf_t, c_s]), torch.cat([Rf, Rc]), torch.cat([tf, tc]), torch.cat([dlf, dc])
        sc, clash = np.concatenate([sc, sc_c]), np.concatenate([clash, cl_c])
    if tors is not None and cfg.grow and tors.K >= cfg.grow_min_torsions:
        from qmdock.search.grow import grow_search
        c_g, R_g, t_g, d_g = grow_search(scorer, C, heavy, ctr, voids, cfg, gen, tors, anchor)
        sc_g, cl_g = score_population(scorer, C, c_g, R_g, t_g, tors, d_g)
        conf_t, Rf, tf, dlf = torch.cat([conf_t, c_g]), torch.cat([Rf, R_g]), torch.cat([tf, t_g]), torch.cat([dlf, d_g])
        sc, clash = np.concatenate([sc, sc_g]), np.concatenate([clash, cl_g])
    clock.lap("grow")
    mutation = None
    if cfg.mutation_rounds > 0:
        best_before = float(sc[~clash].min()) if (~clash).any() else None
        children = 0
        for _ in range(cfg.mutation_rounds):
            ok_idx = np.where(~clash)[0]
            if len(ok_idx) == 0:
                break
            parents = ok_idx[np.argsort(sc[ok_idx])][:cfg.mutation_parents]
            p = torch.as_tensor(np.repeat(parents, cfg.mutation_children), device=device)
            nb = len(p)
            R_new = rodrigues(cfg.mutation_rotation * torch.randn(nb, 3, generator=gen, device=device)) @ Rf[p]
            t_new = tf[p] + cfg.mutation_shift * torch.randn(nb, 3, generator=gen, device=device)
            swap = torch.rand(nb, generator=gen, device=device) < cfg.mutation_swap
            c_new = torch.where(swap, torch.randint(len(C), (nb,), generator=gen, device=device), conf_t[p])
            d_new = None
            if tors is not None:
                d_new = dlf[p] + cfg.mutation_torsion * torch.randn(nb, K, generator=gen, device=device)
                d_new = torch.where(swap[:, None], torch.zeros_like(d_new), d_new)
            Rc, tc, dc = polish(scorer, C, c_new, R_new, t_new, ctr, cfg, gen, cfg.mutation_steps, tors, d_new)
            sc_c, cl_c = score_population(scorer, C, c_new, Rc, tc, tors, dc)
            conf_t, Rf, tf = torch.cat([conf_t, c_new]), torch.cat([Rf, Rc]), torch.cat([tf, tc])
            if tors is not None:
                dlf = torch.cat([dlf, dc])
            sc, clash = np.concatenate([sc, sc_c]), np.concatenate([clash, cl_c])
            children += nb
        best_after = float(sc[~clash].min()) if (~clash).any() else None
        mutation = {"rounds": cfg.mutation_rounds, "children": children, "best_before": best_before,
                    "best_after": best_after}
    clock.lap("mutation")
    evolution = None
    if cfg.evolve_generations > 0:
        from qmdock.search.evolve import evolve
        conf_t, Rf, tf, dlf, sc, clash, evolution = evolve(scorer, C, ctr, cfg, gen, tors, anchor, conf_t, Rf, tf, dlf, sc, clash)
    clock.lap("evolve")
    Xf = []
    partners = torch.zeros(scorer.n_env, device=device)
    step = scorer.chunk(False, True)
    with torch.no_grad():
        for s in range(0, len(conf_t), step):
            sl = slice(s, s + step)
            X = place_flex(C, conf_t[sl], Rf[sl], tf[sl], dlf[sl] if tors is not None else None, tors)
            bad = torch.as_tensor(clash[sl], device=device)
            partners += scorer.clash_partners(X[bad]).float() if bool(bad.any()) else 0
            Xf.append(X.cpu().numpy())
    X, conf_pop = np.concatenate(Xf), conf_t.cpu().numpy()
    clock.lap("collect")
    outside = ~inside_radius(X, center, cfg.search_radius, cfg.radius_tolerance)
    ok = np.where(~clash & ~outside)[0]
    order = ok[np.argsort(sc[ok])]
    if (cfg.mutation_rounds > 0 or cfg.evolve_generations > 0) and len(order):
        order = np.array(diverse(X[:, heavy, :], order, cfg.mutation_dedupe, len(order)), dtype=int)
    if cfg.selection == "cluster":
        keep = [int(i) for i in order[:cfg.cluster_pool]]
    else:
        keep = diverse(X[:, heavy, :], order, cfg.diversity_rmsd, cfg.n_qm * 3)
    diag = {"random_clash_free": free / probe, "optimized": len(top), "optimized_clash_free": int((~clash[:len(top)]).sum()),
            "partners": partners.cpu().numpy(), "mutation": mutation, "evolution": evolution, "torsions": K,
            "void_points": n_voids, "void_buried": n_buried, "void_threshold": threshold,
            "outside_radius": int((~clash & outside).sum()), "timings": clock.marks}
    return PoseSet(X[keep].astype(float), conf_pop[keep], sc[keep].astype(float),
                   np.full(len(keep), site, dtype=int), diag)
