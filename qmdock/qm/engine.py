import os

os.environ["OMP_NUM_THREADS"] = os.environ.get("QMDOCK_THREADS", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("OMP_STACKSIZE", "128M")

import subprocess
import sys
import time

import numpy as np
from scipy.optimize import minimize
from tblite.interface import Calculator

from qmdock.config import BOHR_TO_ANG, HARTREE_TO_KCAL

LADDER = (
    {"max-iter": 250},
    {"mixer-damping": 0.3, "max-iter": 200},
    {"mixer-damping": 0.1, "max-iter": 200, "guess": 0},
)


PROBE = (
    "import sys, numpy as np; from tblite.interface import Calculator;"
    "c = Calculator('GFN2-xTB', np.array([8,1,1]), np.array([[0,0,0],[1.8,0,0],[-.5,1.7,0]]), charge=0.0, uhf=0);"
    "c.set('verbosity', 0);"
    "len(sys.argv) > 2 and c.add(sys.argv[1] + '-solvation', sys.argv[2]);"
    "print(c.singlepoint().get('energy'))"
)


def preflight(solvent=None, model="alpb"):
    if solvent:
        r = subprocess.run([sys.executable, "-c", PROBE, model, solvent], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise ValueError(f"solvent '{solvent}' is not available for the {model} model in tblite: "
                             f"{r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(
            "tblite crashes on a water single point in this environment (exit code "
            f"{r.returncode}). This is an installation problem, usually MKL/OpenMP conflicts with other "
            "QM packages. Create a clean environment: conda env create -f environment.yml -n qmdock")


def init_worker():
    try:
        import resource

        hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
        resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
    except (ImportError, ValueError, OSError):
        pass


class ConvergenceError(RuntimeError):
    pass


def check_parity(numbers, charge, uhf):
    electrons = int(np.sum(numbers)) - int(charge)
    if (electrons - int(uhf)) % 2:
        raise ValueError(f"{electrons} electrons is incompatible with uhf={uhf}")


def solve(numbers, pos_ang, charge, uhf, gradient=False, accuracy=1.0, solv=None, spinpol=0.0):
    numbers = np.asarray(numbers, dtype=np.int32)
    check_parity(numbers, charge, uhf)
    last = None
    for attempt, opts in enumerate(LADDER):
        try:
            calc = Calculator("GFN2-xTB", numbers, np.asarray(pos_ang) / BOHR_TO_ANG,
                              charge=float(charge), uhf=int(uhf))
            calc.set("verbosity", 0)
            if accuracy != 1.0:
                calc.set("accuracy", float(accuracy))
            for key, value in opts.items():
                calc.set(key, value)
            if solv:
                calc.add(f"{solv[0]}-solvation", solv[1])
            if int(uhf) and spinpol:
                calc.add("spin-polarization", float(spinpol))
            res = calc.singlepoint()
            grad = np.array(res.get("gradient")) if gradient else None
            return float(res.get("energy")), grad, attempt
        except RuntimeError as exc:
            last = exc
    raise ConvergenceError(f"SCF failed after {len(LADDER)} attempts: {last}")


class Evaluator:
    def __init__(self, numbers, charge, uhf, accuracy, solv, spinpol=0.0):
        self.spinpol = spinpol
        self.numbers = np.asarray(numbers, dtype=np.int32)
        self.charge = charge
        self.uhf = uhf
        self.accuracy = accuracy
        self.solv = solv
        self.calc = None
        self.res = None

    def build(self, pos_ang):
        calc = Calculator("GFN2-xTB", self.numbers, np.asarray(pos_ang) / BOHR_TO_ANG,
                          charge=float(self.charge), uhf=int(self.uhf))
        calc.set("verbosity", 0)
        if self.accuracy != 1.0:
            calc.set("accuracy", float(self.accuracy))
        for key, value in LADDER[0].items():
            calc.set(key, value)
        if self.solv:
            calc.add(f"{self.solv[0]}-solvation", self.solv[1])
        if int(self.uhf) and self.spinpol:
            calc.add("spin-polarization", float(self.spinpol))
        return calc

    def __call__(self, pos_ang):
        try:
            if self.calc is None:
                self.calc = self.build(pos_ang)
            else:
                self.calc.update(positions=np.asarray(pos_ang) / BOHR_TO_ANG)
            self.res = self.calc.singlepoint(self.res)
            return float(self.res.get("energy")), np.array(self.res.get("gradient")), 0
        except RuntimeError:
            self.calc, self.res = None, None
            return solve(self.numbers, pos_ang, self.charge, self.uhf, gradient=True, accuracy=self.accuracy,
                         solv=self.solv, spinpol=self.spinpol)


def relax(numbers, pos_ang, movable, charge, uhf, max_steps, fmax, accuracy=1.0, solv=None, restraint=None, info=None,
          spinpol=0.0):
    pos = np.array(pos_ang, dtype=float)
    movable = np.asarray(movable)
    worst = [0]
    first, trace = [], []
    held, anchor, stiffness = None, None, 0.0
    if restraint is not None:
        atoms, stiffness = restraint
        atoms = np.asarray(atoms)
        where = {int(m): i for i, m in enumerate(movable)}
        held = np.array([where[int(a)] for a in atoms])
        anchor = pos[atoms].copy()

    check_parity(numbers, charge, uhf)
    evaluate = Evaluator(numbers, charge, uhf, accuracy, solv, spinpol)

    def fun(x):
        p = pos.copy()
        p[movable] = x.reshape(-1, 3)
        e, g, a = evaluate(p)
        worst[0] = max(worst[0], a)
        if not first:
            first.append(e)
        grad = g[movable] / BOHR_TO_ANG
        trace.append((e, float(np.abs(grad).max())))
        if held is not None:
            d = x.reshape(-1, 3)[held] - anchor
            e = e + 0.5 * stiffness * float((d ** 2).sum())
            grad[held] += stiffness * d
        return e, grad.ravel()

    res = minimize(fun, pos[movable].ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_steps, "gtol": fmax / BOHR_TO_ANG, "maxcor": 10})
    out = pos.copy()
    out[movable] = res.x.reshape(-1, 3)
    energy = float(res.fun)
    if held is not None:
        energy = solve(numbers, out, charge, uhf, accuracy=accuracy, solv=solv, spinpol=spinpol)[0]
    if info is not None:
        info["e_start"] = first[0]
        info["trace"] = trace
        info["converged"] = bool(res.success)
        info["gmax"] = trace[-1][1] * BOHR_TO_ANG
    return out, energy, int(res.nit), worst[0]


def hessian(numbers, pos_ang, charge, uhf, steps, fmax, accuracy, solv, spinpol=0.0, step=0.005):
    n = len(numbers)
    pos, energy, nit, _ = relax(numbers, pos_ang, np.arange(n), charge, uhf, steps, fmax, accuracy, solv, spinpol=spinpol)
    evaluate = Evaluator(numbers, charge, uhf, accuracy, solv, spinpol)
    matrix = np.zeros((3 * n, 3 * n))
    for i in range(3 * n):
        rows = []
        for sign in (1.0, -1.0):
            shifted = pos.copy()
            shifted[i // 3, i % 3] += sign * step
            rows.append(evaluate(shifted)[1].ravel() / BOHR_TO_ANG)
        matrix[i] = (rows[0] - rows[1]) / (2 * step)
    return pos, energy, nit, (matrix + matrix.T) / 2


def run_job(job):
    t0 = time.time()
    solv = (job.get("model", "alpb"), job["solvent"]) if job.get("solvent") else None
    try:
        if job["kind"] == "energy":
            e, _, a = solve(job["numbers"], job["pos"], job["charge"], job["uhf"],
                            accuracy=job["accuracy"], solv=solv, spinpol=job.get("spinpol", 0.0))
            out = {"energy": e, "attempt": a}
        elif job["kind"] == "freq":
            pos, e, steps, matrix = hessian(job["numbers"], job["pos"], job["charge"], job["uhf"], job["steps"],
                                            job["fmax"], job["accuracy"], solv, job.get("spinpol", 0.0), job["step"])
            out = {"energy": e, "pos": pos, "steps": steps, "hessian": matrix}
        else:
            info = {}
            pos, e, steps, a = relax(job["numbers"], job["pos"], job["movable"], job["charge"],
                                     job["uhf"], job["steps"], job["fmax"], job["accuracy"], solv,
                                     job.get("restraint"), info, job.get("spinpol", 0.0))
            out = {"energy": e, "pos": pos, "steps": steps, "attempt": a, "e_start": info["e_start"],
                   "converged": info["converged"], "gmax": info["gmax"]}
            if "lig_slice" in job:
                lo, hi = job["lig_slice"]
                e_lig, _, _ = solve(job["numbers"][lo:hi], pos[lo:hi], job["lig_charge"],
                                    job.get("lig_uhf", 0), accuracy=job["accuracy"], solv=solv)
                out["lig_energy"] = e_lig
        out["ok"] = True
    except (RuntimeError, ValueError) as exc:
        out = {"ok": False, "error": str(exc)[:200]}
    out["key"] = job["key"]
    out["seconds"] = time.time() - t0
    return out


def to_kcal(hartree):
    return hartree * HARTREE_TO_KCAL
