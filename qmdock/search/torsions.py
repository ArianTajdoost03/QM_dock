import math

import torch
from rdkit import Chem

from qmdock.chem.elements import VDW_RADII


class TorsionModel:
    def __init__(self, rotors, mol, device, soft=0.75, hard=0.7):
        self.K = len(rotors)
        self.device = device
        self.a = [r[0] for r in rotors]
        self.b = [r[1] for r in rotors]
        n = mol.GetNumAtoms()
        masks = torch.zeros(self.K, n, dtype=torch.bool)
        for k, r in enumerate(rotors):
            masks[k, list(r[2])] = True
        self.masks = masks.to(device)[:, None, :, None]
        ref_a, ref_b = [], []
        for r in rotors:
            def pick(atom, exclude, inside=None):
                found = [n.GetIdx() for n in mol.GetAtomWithIdx(atom).GetNeighbors()
                         if n.GetIdx() != exclude and (inside is None or n.GetIdx() in inside)]
                found.sort(key=lambda i: mol.GetAtomWithIdx(i).GetAtomicNum() == 1)
                return found[0] if found else -1
            ref_a.append(pick(r[0], r[1]))
            ref_b.append(pick(r[1], r[0], set(r[2])))
        self.ref_a = torch.tensor(ref_a, dtype=torch.long, device=device)
        self.ref_b = torch.tensor(ref_b, dtype=torch.long, device=device)
        self.defined = (self.ref_a >= 0) & (self.ref_b >= 0)
        self.axis_a = torch.tensor(self.a, dtype=torch.long, device=device)
        self.axis_b = torch.tensor(self.b, dtype=torch.long, device=device)
        elements = [a.GetSymbol() for a in mol.GetAtoms()]
        heavy = [i for i, e in enumerate(elements) if e != "H"]
        topo = Chem.GetDistanceMatrix(mol)
        pairs = [(i, j) for x, i in enumerate(heavy) for j in heavy[x + 1:] if topo[i][j] >= 4]
        self.pairs = len(pairs)
        if pairs:
            self.pi = torch.tensor([p[0] for p in pairs], device=device)
            self.pj = torch.tensor([p[1] for p in pairs], device=device)
            radii = torch.tensor([VDW_RADII.get(elements[i], 1.7) + VDW_RADII.get(elements[j], 1.7)
                                  for i, j in pairs], device=device)
            self.soft, self.hard = soft * radii, hard * radii

    def apply(self, X, delta):
        for k in range(self.K):
            pivot = X[:, self.a[k], :]
            axis = X[:, self.b[k], :] - pivot
            n = (axis / (axis.norm(dim=1, keepdim=True) + 1e-9))[:, None, :]
            rel = X - pivot[:, None, :]
            ang = delta[:, k][:, None, None]
            c, s = torch.cos(ang), torch.sin(ang)
            rot = rel * c + torch.cross(n.expand_as(rel), rel, dim=-1) * s + n * (rel * n).sum(-1, keepdim=True) * (1 - c)
            X = torch.where(self.masks[k], pivot[:, None, :] + rot, X)
        return X

    def dihedrals(self, X):
        if self.K == 0:
            return torch.zeros(len(X), 0, device=X.device)
        ra, rb = self.ref_a.clamp_min(0), self.ref_b.clamp_min(0)
        p0, p1, p2, p3 = X[:, ra], X[:, self.axis_a], X[:, self.axis_b], X[:, rb]
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1n = b1 / (b1.norm(dim=-1, keepdim=True) + 1e-9)
        v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
        w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
        return torch.atan2((torch.cross(b1n, v, dim=-1) * w).sum(-1), (v * w).sum(-1))

    def intra(self, X):
        if not self.pairs:
            zero = torch.zeros(len(X), device=X.device)
            return zero, zero.bool()
        d = (X[:, self.pi, :] - X[:, self.pj, :]).norm(dim=-1)
        return 5.0 * torch.relu(self.soft - d).pow(2).sum(1), (d < self.hard).any(1)

    def random_deltas(self, b, gen, fraction, active=None):
        d = (torch.rand(b, self.K, generator=gen, device=self.device) * 2 - 1) * math.pi
        keep = torch.rand(b, 1, generator=gen, device=self.device) < fraction
        if active:
            p = min(1.0, float(active) / max(1, self.K))
            chosen = torch.rand(b, self.K, generator=gen, device=self.device) < p
            first = torch.zeros_like(chosen)
            first[:, 0] = True
            chosen = chosen | (~chosen.any(dim=1, keepdim=True) & first)
            sparse = torch.rand(b, 1, generator=gen, device=self.device) < 0.5
            d = torch.where(sparse & ~chosen, torch.zeros_like(d), d)
        return torch.where(keep, d, torch.zeros_like(d))
