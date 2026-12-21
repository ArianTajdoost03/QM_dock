import math

import numpy as np
import torch

from qmdock.chem.anchor import Anchor
from qmdock.search.sampling import (adam_step, anchor_translations, place_flex, polish, random_rotations, rodrigues,
                                    score_population)


def growth_plan(tors, n_atoms):
    K = tors.K
    moving = [set(torch.nonzero(tors.masks[k, 0, :, 0]).flatten().tolist()) for k in range(K)]
    depth = [sum(1 for m in range(K) if m != k and moving[k] < moving[m]) for k in range(K)]
    order = sorted(range(K), key=lambda k: (depth[k], -len(moving[k])))
    core = set(range(n_atoms)) - (set().union(*moving) if K else set())
    frags = []
    for k in range(K):
        inner = [moving[m] for m in range(K) if m != k and moving[m] < moving[k]]
        frags.append(moving[k] - (set().union(*inner) if inner else set()))
    return order, core, frags


class Stage:
    def __init__(self, scorer, tors, placed, heavy_set, lh_pos, n_atoms):
        device = scorer.device
        gh = [a for a in sorted(placed) if a in heavy_set]
        self.gh = torch.as_tensor(gh, dtype=torch.long, device=device)
        self.grid = scorer.grid.subset(torch.as_tensor([lh_pos[a] for a in gh], dtype=torch.long, device=device))
        self.pi = self.pj = self.soft = None
        if tors.pairs:
            mask = torch.zeros(n_atoms, dtype=torch.bool, device=device)
            mask[list(placed)] = True
            keep = mask[tors.pi] & mask[tors.pj]
            self.pi, self.pj, self.soft = tors.pi[keep], tors.pj[keep], tors.soft[keep]

    def energy(self, X):
        e = self.grid(X[:, self.gh])
        if self.pi is not None and len(self.pi):
            d = (X[:, self.pi, :] - X[:, self.pj, :]).norm(dim=-1)
            e = e + 5.0 * torch.relu(self.soft - d).pow(2).sum(1)
        return e


def stage_scores(stage, scorer, tors, C, conf, R, t, dl, step):
    out = []
    with torch.no_grad():
        for s in range(0, len(conf), step):
            sl = slice(s, s + step)
            out.append(stage.energy(place_flex(C, conf[sl], R[sl], t[sl], dl[sl], tors)))
    return torch.cat(out)


def stage_polish(stage, scorer, tors, C, conf, R0, t0, dl0, active, ctr, cfg, gen, steps, step):
    device = scorer.device
    outR, outT, outD = [], [], []
    for s in range(0, len(conf), step):
        sl = slice(s, s + step)
        idx, R0b, t0b = conf[sl], R0[sl], t0[sl]
        w = 1e-3 * torch.randn(len(idx), 3, generator=gen, device=device)
        dt = torch.zeros(len(idx), 3, device=device)
        mw, vw, mt, vt = torch.zeros_like(w), torch.zeros_like(w), torch.zeros_like(dt), torch.zeros_like(dt)
        dl = dl0[sl].clone()
        md, vd = torch.zeros_like(dl), torch.zeros_like(dl)
        decay = 0.5 ** (1 / max(1, steps // 4))
        for k in range(1, steps + 1):
            w.requires_grad_(True)
            dt.requires_grad_(True)
            dl.requires_grad_(True)
            X = place_flex(C, idx, rodrigues(w) @ R0b, t0b + dt, dl, tors)
            excess = torch.relu((X.mean(1) - ctr).norm(dim=1) - cfg.search_radius)
            loss = stage.energy(X) + 10.0 * excess ** 2 + cfg.torsion_penalty * ((1 - torch.cos(dl)) * active).sum(1)
            gw, gt, gd = torch.autograd.grad(loss.sum(), [w, dt, dl])
            w, dt, dl = w.detach(), dt.detach(), dl.detach()
            adam_step(dl, gd * active, md, vd, k, cfg.torsion_lr * decay ** k)
            adam_step(w, gw, mw, vw, k, 0.05 * decay ** k)
            adam_step(dt, gt, mt, vt, k, 0.2 * decay ** k)
        with torch.no_grad():
            outR.append(rodrigues(w) @ R0b)
            outT.append(t0b + dt)
            outD.append(torch.atan2(torch.sin(dl), torch.cos(dl)))
    return torch.cat(outR), torch.cat(outT), torch.cat(outD)


def thin(stage, tors, C, conf, R, t, dl, scores, keep, cutoff, step):
    coords = []
    with torch.no_grad():
        for s in range(0, len(conf), step):
            sl = slice(s, s + step)
            X = place_flex(C, conf[sl], R[sl], t[sl], dl[sl], tors)[:, stage.gh]
            coords.append(X.reshape(len(X), -1).cpu().numpy())
    coords = np.concatenate(coords)
    scale = math.sqrt(len(stage.gh))
    chosen = []
    for i in np.argsort(scores.cpu().numpy()):
        if len(chosen) >= keep:
            break
        if chosen and (np.linalg.norm(coords[chosen] - coords[i], axis=1) / scale).min() < cutoff:
            continue
        chosen.append(int(i))
    return torch.as_tensor(chosen, dtype=torch.long, device=scores.device)


def grow_search(scorer, C, heavy, ctr, voids, cfg, gen, tors, anchor=None):
    device = scorer.device
    N, K = C.shape[1], tors.K
    order, core, frags = growth_plan(tors, N)
    heavy_set = set(np.nonzero(heavy)[0].tolist())
    lh_pos = {int(a): i for i, a in enumerate(torch.as_tensor(scorer.lh).tolist())}
    step = max(1, scorer.chunk_grid(N, K))
    placed, start = set(core), 0
    while start < K and len(placed & heavy_set) < cfg.grow_min_core:
        placed |= frags[order[start]]
        start += 1
    stage = Stage(scorer, tors, placed, heavy_set, lh_pos, N)
    n0 = cfg.grow_starts
    conf = torch.randint(len(C), (n0,), generator=gen, device=device)
    R = random_rotations(n0, gen, device)
    dl = torch.zeros(n0, K, device=device)
    X0 = place_flex(C, conf, R, torch.zeros(n0, 3, device=device), dl, tors)
    cen = X0[:, sorted(placed)].mean(1)
    if len(voids):
        p = voids[torch.randint(len(voids), (n0,), generator=gen, device=device)]
        v = torch.randn(n0, 3, generator=gen, device=device)
        v = v / v.norm(dim=1, keepdim=True) * cfg.search_radius * torch.rand(n0, 1, generator=gen, device=device) ** (1 / 3)
        p = torch.where((torch.rand(n0, 1, generator=gen, device=device) < 0.75), p, ctr + v)
    else:
        p = ctr + torch.randn(n0, 3, generator=gen, device=device)
    t = p - cen
    if anchor is not None and cfg.grow_anchor and cfg.anchor_fraction > 0:
        usable = [(i, w) for i, w in zip(anchor.donors.tolist(), anchor.weights.tolist()) if i in placed]
        if usable:
            sub = Anchor(anchor.metals, torch.as_tensor([i for i, _ in usable], dtype=torch.long, device=device),
                         torch.as_tensor([w for _, w in usable], dtype=torch.float32, device=device), anchor.voids)
            chosen = torch.randperm(n0, generator=gen, device=device)[:int(round(n0 * cfg.anchor_fraction))]
            t[chosen] = anchor_translations(sub, C, conf[chosen], R[chosen], dl[chosen], tors, gen, cfg)
    active = torch.zeros(K, device=device)
    for k in order[:start]:
        active[k] = 1.0
    sc = stage_scores(stage, scorer, tors, C, conf, R, t, dl, step)
    top = torch.argsort(sc)[:min(n0, 4 * cfg.grow_beam)]
    conf, R, t, dl = conf[top], R[top], t[top], dl[top]
    R, t, dl = stage_polish(stage, scorer, tors, C, conf, R, t, dl, active, ctr, cfg, gen, cfg.grow_steps * 2, step)
    sc = stage_scores(stage, scorer, tors, C, conf, R, t, dl, step)
    keep = thin(stage, tors, C, conf, R, t, dl, sc, cfg.grow_beam, cfg.grow_dedupe, step)
    conf, R, t, dl = conf[keep], R[keep], t[keep], dl[keep]
    A = cfg.grow_angles
    offs = torch.arange(A, device=device, dtype=torch.float32) * (2 * math.pi / A)
    for j in range(start, K):
        k = order[j]
        placed |= frags[k]
        stage = Stage(scorer, tors, placed, heavy_set, lh_pos, N)
        active[k] = 1.0
        b = len(conf)
        cand = dl[:, None, :].repeat(1, A, 1)
        cand[:, :, k] = offs[None, :]
        c_conf, c_R, c_t = conf.repeat_interleave(A), R.repeat_interleave(A, 0), t.repeat_interleave(A, 0)
        c_dl = cand.reshape(b * A, K)
        sc = stage_scores(stage, scorer, tors, C, c_conf, c_R, c_t, c_dl, step).reshape(b, A)
        pick = torch.topk(sc, min(cfg.grow_children, A), dim=1, largest=False).indices
        flat = (torch.arange(b, device=device)[:, None] * A + pick).reshape(-1)
        conf, R, t, dl = c_conf[flat], c_R[flat], c_t[flat], c_dl[flat]
        R, t, dl = stage_polish(stage, scorer, tors, C, conf, R, t, dl, active, ctr, cfg, gen, cfg.grow_steps, step)
        sc = stage_scores(stage, scorer, tors, C, conf, R, t, dl, step)
        keep = thin(stage, tors, C, conf, R, t, dl, sc, cfg.grow_beam, cfg.grow_dedupe, step)
        conf, R, t, dl = conf[keep], R[keep], t[keep], dl[keep]
    Rf, tf, dlf = polish(scorer, C, conf, R, t, ctr, cfg, gen, cfg.grow_final_steps, tors, dl)
    return conf, Rf, tf, dlf
