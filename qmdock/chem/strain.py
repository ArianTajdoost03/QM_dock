import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

DIELECTRIC = 4.0


def mmff_field(mol, dielectric=DIELECTRIC):
    mol = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        return None
    props.SetMMFFDielectricConstant(dielectric)
    return AllChem.MMFFGetMoleculeForceField(mol, props)


def pose_energies(mol, coords, dielectric=DIELECTRIC):
    field = mmff_field(mol, dielectric)
    if field is None:
        return None
    return np.array([field.CalcEnergy(np.asarray(c, float).ravel().tolist()) for c in coords])


def relative_strain(mol, coords, dielectric=DIELECTRIC):
    energies = pose_energies(mol, coords, dielectric)
    if energies is None or not np.isfinite(energies).all():
        return None
    return energies - energies.min()
