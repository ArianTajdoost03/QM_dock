"""Repair ligands whose SDF/mol2 files fail RDKit sanitization because charges were left out.

Typical cases (CASF-2016 and other files converted from Sybyl mol2): a carboxylate drawn C(=O)=O, a nitro group
N(=O)=O, a phosphate with three P=O, an ammonium nitrogen with four bonds, an amidine or guanidine carbon with two
double bonds. The 3D coordinates are never touched; only bond orders and formal charges change.
"""
import os
import sys

from rdkit import Chem
from rdkit.Chem import rdchem

TERMINAL_ACCEPTORS = (8, 16)          # O, S that may carry the negative charge
DOUBLE = rdchem.BondType.DOUBLE
SINGLE = rdchem.BondType.SINGLE


def _terminal_double(atom):
    """A double bond to a terminal O/S (and the neighbour atom), if the atom has one."""
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if (bond.GetBondType() == DOUBLE and other.GetAtomicNum() in TERMINAL_ACCEPTORS
                and other.GetDegree() == 1 and other.GetFormalCharge() == 0):
            return bond, other
    return None, None


def _fix_atom(mol, atom):
    z = atom.GetAtomicNum()
    valence = atom.GetExplicitValence()
    note = None
    if z in (6, 7, 15, 16):
        bond, other = _terminal_double(atom)
        if bond is not None and not (z == 7 and valence == 4):
            bond.SetBondType(SINGLE)
            other.SetFormalCharge(-1)
            return "%s%d: =%s -> single, %s-" % (atom.GetSymbol(), atom.GetIdx(), other.GetSymbol(), other.GetSymbol())
    if z == 7 and valence == 4 and atom.GetFormalCharge() == 0:
        atom.SetFormalCharge(1)
        return "N%d: +1" % atom.GetIdx()
    if z == 6 and valence >= 5:
        for bond in atom.GetBonds():
            other = bond.GetOtherAtom(atom)
            if bond.GetBondType() == DOUBLE and other.GetAtomicNum() in (7, 8, 16):
                bond.SetBondType(SINGLE)
                if other.GetFormalCharge() > 0:
                    other.SetFormalCharge(other.GetFormalCharge() - 1)
                return "C%d: =%s%d -> single" % (atom.GetIdx(), other.GetSymbol(), other.GetIdx())
    return note


def _strip_carbon_cations(mol):
    """Some converters put the ligand's charge on a carbon (carboxylate C+ with two C=O, guanidinium C+ next to N+).
    A carbon cation with four or more bonds is never real: remove its charge and let the valence rules place the
    charge on O or N instead."""
    done = []
    for atom in mol.GetAtoms():
        if (atom.GetAtomicNum() == 6 and atom.GetFormalCharge() > 0
                and sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) >= 3.5):
            atom.SetFormalCharge(0)
            done.append("C%d: spurious +1 removed" % atom.GetIdx())
    return done


def repair_valence(mol, max_steps=40):
    """Fix over-valent atoms in place until the molecule sanitizes. Returns the list of changes; raises if it cannot."""
    changes = _strip_carbon_cations(mol)
    for _ in range(max_steps):
        mol.UpdatePropertyCache(strict=False)
        problems = [p for p in Chem.DetectChemistryProblems(mol) if p.GetType() == "AtomValenceException"]
        if not problems:
            break
        done = _fix_atom(mol, mol.GetAtomWithIdx(problems[0].GetAtomIdx()))
        if done is None:
            raise ValueError("cannot repair %s" % problems[0].Message())
        changes.append(done)
    Chem.SanitizeMol(mol)
    odd = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and a.GetFormalCharge() != 0]
    if odd:
        raise ValueError("repaired molecule still has a charged carbon (atoms %s)" % odd[:4])
    if Chem.MolFromSmiles(Chem.MolToSmiles(Chem.RemoveHs(mol))) is None:
        raise ValueError("repaired molecule does not survive a SMILES round trip")
    return changes


def _read_sdf(path):
    with open(path, errors="replace") as fh:
        text = fh.read().replace("\r\n", "\n")
    text = "\n".join(l for l in text.split("\n") if not l.startswith("M  RAD"))
    mol = Chem.MolFromMolBlock(text.split("$$$$")[0], sanitize=False, removeHs=False)
    return mol


def read_with_repair(path):
    """Read an SDF that does not sanitize; try the repair, then the sibling .mol2 file. Returns (mol, changes)."""
    candidates = [("sdf", _read_sdf(path))]
    mol2 = os.path.splitext(path)[0] + ".mol2"
    if os.path.exists(mol2):
        candidates.append(("mol2", Chem.MolFromMol2File(mol2, sanitize=False, removeHs=False)))
    last = None
    for kind, mol in candidates:
        if mol is None:
            continue
        try:
            changes = repair_valence(mol)
            return mol, ["%s: %s" % (kind, c) for c in changes]
        except Exception as exc:
            last = exc
    raise ValueError("could not repair ligand %s (%s)" % (path, last))


def note(path, changes):
    if changes:
        sys.stderr.write("ligand %s repaired (%d changes: %s)\n" % (os.path.basename(path), len(changes),
                                                                    "; ".join(changes[:4])))
