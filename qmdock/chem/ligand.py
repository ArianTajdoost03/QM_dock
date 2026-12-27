from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


@dataclass
class Conformers:
    mol: Chem.Mol
    coords: np.ndarray
    energies: np.ndarray


def plain_molecule(mol):
    rw = Chem.RWMol()
    for atom in mol.GetAtoms():
        new = Chem.Atom(atom.GetAtomicNum())
        new.SetFormalCharge(atom.GetFormalCharge())
        rw.AddAtom(new)
    for bond in mol.GetBonds():
        rw.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondType())
    rw.AddConformer(Chem.Conformer(mol.GetConformer()))
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistryFrom3D(out)
    return out


def load_ligand(path):
    mol = next(iter(Chem.SDMolSupplier(path, removeHs=False)), None)
    if mol is None:
        from qmdock.chem.repair import note, read_with_repair
        try:
            mol, changes = read_with_repair(path)
        except Exception as exc:
            raise ValueError(f"could not read ligand from {path}: {exc}") from None
        note(path, changes)
    if any(atom.HasQuery() for atom in mol.GetAtoms()):
        mol = plain_molecule(mol)
    return Chem.AddHs(mol, addCoords=True)


def build_conformers(mol, n, seed, window, prune, threads=0):
    work = Chem.Mol(mol)
    original = Chem.Conformer(work.GetConformer())
    work.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune
    params.numThreads = threads
    params.useRandomCoords = True
    AllChem.EmbedMultipleConfs(work, n, params)
    work.AddConformer(original, assignId=True)
    if AllChem.MMFFHasAllMoleculeParams(work):
        result = AllChem.MMFFOptimizeMoleculeConfs(work, numThreads=threads, maxIters=2000)
    else:
        result = AllChem.UFFOptimizeMoleculeConfs(work, numThreads=threads, maxIters=2000)
    energies = np.array([e for _, e in result])
    order = [int(i) for i in np.argsort(energies) if energies[i] - energies.min() <= window]
    out = Chem.Mol(work)
    out.RemoveAllConformers()
    for i in order:
        out.AddConformer(Chem.Conformer(work.GetConformer(i)), assignId=True)
    coords = np.array([c.GetPositions() for c in out.GetConformers()])
    return Conformers(out, coords, energies[order])


ROTOR = Chem.MolFromSmarts("[!D1&!$(*#*)]-&!@[!D1&!$(*#*)]")
AMIDE = Chem.MolFromSmarts("[CX3](=[OX1])-[NX3]")


def side_atoms(mol, start, blocked):
    seen, stack = {start}, [start]
    while stack:
        atom = stack.pop()
        for nb in mol.GetAtomWithIdx(atom).GetNeighbors():
            j = nb.GetIdx()
            if j != blocked and j not in seen:
                seen.add(j)
                stack.append(j)
    return seen


def rotatable_bonds(mol, max_torsions):
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    flat = Chem.RemoveHs(mol)
    if flat.GetNumAtoms() != len(heavy):
        return []
    amide = {frozenset((heavy[m[0]], heavy[m[2]])) for m in flat.GetSubstructMatches(AMIDE)}
    rotors = []
    for i, j in flat.GetSubstructMatches(ROTOR):
        a, b = heavy[i], heavy[j]
        if frozenset((a, b)) in amide:
            continue
        side_b, side_a = side_atoms(mol, b, a), side_atoms(mol, a, b)
        if len(side_b) > len(side_a):
            a, b, side_b = b, a, side_a
        rotors.append((a, b, sorted(side_b)))
    rotors.sort(key=lambda r: -len(r[2]))
    return rotors[:max_torsions]
