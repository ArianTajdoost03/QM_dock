import numpy as np

K_B = 1.380649e-23
H_PLANCK = 6.62607015e-34
C_CM = 2.99792458e10
R_GAS = 8.314462618
N_A = 6.02214076e23
AMU = 1.66053906660e-27
ANGSTROM = 1e-10
CAL = 4.184
STANDARD_VOLUME = 1.0 / (1000.0 * N_A)
FREE_ROTOR_B = 1e-44
QRRHO_CUTOFF = 100.0
HESSIAN_STEP = 0.005
EH_PER_ANG2_AMU_TO_CM2 = 4.3597447222071e-18 / (1e-20 * AMU) / (2 * np.pi * C_CM) ** 2


def translational_entropy(mass_amu, temperature=298.15, volume=STANDARD_VOLUME):
    m = mass_amu * AMU
    q = (2 * np.pi * m * K_B * temperature / H_PLANCK ** 2) ** 1.5 * volume
    return R_GAS * (np.log(q) + 2.5)


def principal_moments(masses, coords):
    masses = np.asarray(masses, float)
    xyz = np.asarray(coords, float) * ANGSTROM
    com = (masses[:, None] * xyz).sum(0) / masses.sum()
    r = xyz - com
    inertia = np.zeros((3, 3))
    for m, v in zip(masses * AMU, r):
        inertia += m * (np.dot(v, v) * np.eye(3) - np.outer(v, v))
    return np.sort(np.linalg.eigvalsh(inertia))


def rotational_entropy(masses, coords, temperature=298.15, symmetry=1.0):
    moments = principal_moments(masses, coords)
    if moments[0] < 1e-50:
        i = moments[2]
        q = 8 * np.pi ** 2 * i * K_B * temperature / (symmetry * H_PLANCK ** 2)
        return R_GAS * (np.log(q) + 1.0)
    q = (np.sqrt(np.pi) / symmetry) * (8 * np.pi ** 2 * K_B * temperature / H_PLANCK ** 2) ** 1.5 * np.sqrt(np.prod(moments))
    return R_GAS * (np.log(q) + 1.5)


def vibrational_entropy(freq_cm, temperature=298.15, cutoff=QRRHO_CUTOFF):
    freq = np.maximum(np.asarray(freq_cm, float), 1.0)
    x = H_PLANCK * C_CM * freq / (K_B * temperature)
    s_vib = R_GAS * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
    nu = C_CM * freq
    mu = H_PLANCK / (8 * np.pi ** 2 * nu)
    mu_eff = mu * FREE_ROTOR_B / (mu + FREE_ROTOR_B)
    s_rot = R_GAS * (0.5 + np.log(np.sqrt(8 * np.pi ** 3 * mu_eff * K_B * temperature / H_PLANCK ** 2)))
    weight = 1.0 / (1.0 + (cutoff / freq) ** 4)
    return weight * s_vib + (1.0 - weight) * s_rot


def entropy_terms(masses, coords, freq_cm, temperature=298.15, soft_cutoff=100.0, scale=0.6):
    freq = np.asarray(freq_cm, float)
    real = freq[freq > 0]
    per_mode = vibrational_entropy(real, temperature)
    soft = per_mode[real < soft_cutoff].sum()
    t_kcal = temperature / CAL / 1000.0
    ts_trans = t_kcal * translational_entropy(float(np.sum(masses)), temperature)
    ts_rot = t_kcal * rotational_entropy(masses, coords, temperature)
    ts_soft = t_kcal * soft
    return {"ts_trans": ts_trans, "ts_rot": ts_rot, "ts_soft": ts_soft, "ts_vib_free": t_kcal * per_mode.sum(),
            "n_soft_modes": int((real < soft_cutoff).sum()), "n_imaginary": int((freq <= 0).sum()),
            "minus_tds": scale * (ts_trans + ts_rot + ts_soft)}


def vibrational_frequencies(hessian, masses, coords):
    n = len(masses)
    m3 = np.repeat(np.sqrt(np.asarray(masses, float)), 3)
    mw = hessian / np.outer(m3, m3)
    com = (np.asarray(masses)[:, None] * coords).sum(0) / np.sum(masses)
    r = coords - com
    basis = []
    for axis in range(3):
        v = np.zeros((n, 3))
        v[:, axis] = 1.0
        basis.append((v * np.sqrt(masses)[:, None]).ravel())
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1.0
        basis.append((np.cross(e, r) * np.sqrt(masses)[:, None]).ravel())
    q, rank_r = np.linalg.qr(np.array(basis).T)
    keep = np.abs(np.diag(rank_r)) > 1e-8
    q = q[:, keep]
    projector = np.eye(3 * n) - q @ q.T
    mw = projector @ mw @ projector
    values = np.linalg.eigvalsh((mw + mw.T) / 2)
    values = values[np.argsort(np.abs(values))][q.shape[1]:]
    freq = np.sign(values) * np.sqrt(np.abs(values) * EH_PER_ANG2_AMU_TO_CM2)
    return np.sort(freq)
