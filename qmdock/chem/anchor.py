from dataclasses import dataclass

import numpy as np
import torch

from qmdock.chem.elements import METALS

BIDENTATE_REACH = 3.0


@dataclass
class Anchor:
    metals: torch.Tensor
    donors: torch.Tensor
    weights: torch.Tensor
    voids: torch.Tensor = None


def donor_weights(mol):
    out = {}
    for atom in mol.GetAtoms():
        el = atom.GetSymbol()
        if el not in ("N", "O", "S"):
            continue
        charge = atom.GetFormalCharge()
        if charge > 0:
            continue
        has_h = atom.GetTotalNumHs(includeNeighbors=True) > 0
        double = any(b.GetBondTypeAsDouble() == 2.0 for b in atom.GetBonds())
        neighbors = list(atom.GetNeighbors())
        w = 0.0
        if el == "O":
            if charge < 0:
                w = 3.0
            elif has_h:
                w = 2.5
            elif double:
                w = 2.0
            else:
                w = 0.5
        elif el == "S":
            if charge < 0 or has_h:
                w = 3.0
            elif double:
                w = 0.8
            else:
                w = 0.5
        else:
            amide = any(n.GetSymbol() in ("C", "S", "P") and any(
                b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(n).GetSymbol() in ("O", "S")
                for b in n.GetBonds()) for n in neighbors)
            if charge < 0:
                w = 3.0
            elif atom.GetIsAromatic() and not has_h:
                w = 2.5
            elif amide:
                w = 0.3
            elif double:
                w = 1.5
            else:
                w = 1.0
        if w > 0:
            out[atom.GetIdx()] = w
    return out


def build_anchor(mol, env_elements, env_coords, center, radius, device):
    is_metal = np.isin(env_elements, METALS)
    if not is_metal.any():
        return None
    metals = env_coords[is_metal]
    near = np.linalg.norm(metals - np.asarray(center), axis=1) <= radius + BIDENTATE_REACH
    if not near.any():
        return None
    weights = donor_weights(mol)
    if not weights:
        return None
    idx = sorted(weights)
    return Anchor(torch.as_tensor(metals[near], dtype=torch.float32, device=device),
                  torch.as_tensor(idx, dtype=torch.long, device=device),
                  torch.as_tensor([weights[i] for i in idx], dtype=torch.float32, device=device))
