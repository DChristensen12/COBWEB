import logging
import os
from itertools import combinations_with_replacement, permutations, product
from math import factorial
import numpy as np
from pyscf import dft, gto
from pyscf.data import nist
from pyscf.geomopt.geometric_solver import optimize
from pyscf.hessian import thermo
from scipy.linalg import eigh

HARTREE_TO_CM = nist.HARTREE2WAVENUMBER
AMU_TO_ME = nist.AMU2AU
ANGSTROM_TO_BOHR = 1 / nist.BOHR
METHOD = dict(xc="b3lyp", basis="6-31+g(d,p)")

# Starting geometries in angstrom, which geomeTRIC then optimizes
VIBRATIONS = {
    "water": "O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467",
    # Trans conformer, with the hydroxyl hydrogen on the carbonyl side
    "formic_acid": "C 0 0 0; O 0 -1.064 0.554; O 0 1.189 0.619; H 0 0 -1.100; H 0 1.012 1.573",
    # The two R-CH2-COOH acids from the logo, R = H and R = Cl. Both start from the
    # same trans carboxyl group as formic acid. Acetic acid has one methyl hydrogen
    # in the plane, eclipsing the C=O
    "acetic_acid": "C 0 0 0; O 0.711 0.979 0; O 0.487 -1.270 0; H 1.453 -1.185 0; "
    "C -1.500 0 0; H -1.873 1.024 0; H -1.873 -0.512 0.887; H -1.873 -0.512 -0.887",
    # Chloroacetic acid puts the chlorine where that hydrogen was, in the plane and
    # eclipsing the C=O, the cis-syn conformer the gas-phase studies find lowest
    "chloroacetic_acid": "C 0 0 0; O 0.711 0.979 0; O 0.487 -1.270 0; H 1.453 -1.185 0; "
    "C -1.500 0 0; Cl -2.181 1.644 0; H -1.864 -0.514 0.890; H -1.864 -0.514 -0.890",
}

# VCI basis size per molecule. Formic acid stops at 4 because its quartic force
# field has a hole: the torsion couples so strongly to the O-H stretch that the
# potential turns negative at q of about 2.5, where B3LYP is still about 6600 cm-1
# above the minimum.
# Bigger bases reach into it, and the fundamentals stop converging.
# The two logo acids also use 4. Their fundamentals still move by about 100 to
# 200 cm-1 going from 3 to 4 quanta, as formic acid's do, so 4 is the same
# compromise and not a converged answer
MAX_QUANTA = {"water": 6, "formic_acid": 4, "acetic_acid": 4, "chloroacetic_acid": 4}

# Lowest modes left out of the VCI. For both acids that is the torsion of the
# whole CH2R group. Straight-line normal coordinates cannot follow a rotation, so
# the quartic force field blows up along it. Acetic acid's 71 cm-1 methyl torsion
# has a quartic constant of about 45600 cm-1, and with it in, VCI fundamentals come
# out hundreds to thousands of cm-1 off. Chloroacetic acid's 51 cm-1 CH2Cl torsion
# is milder, but it still pushes its own fundamental to about 220 cm-1, against
# about 62 from the microwave spectrum.
# Nejad and Crittenden, Phys. Chem. Chem. Phys. 22, 20588 (2020),
# https://doi.org/10.1039/D0CP03515G, tested this on 19 four-atom molecules and
# found that dropping the mode from the force field entirely works best. It costs
# up to about 15 cm-1 in the stretches it couples to and about 5 cm-1 elsewhere.
# The saved force field keeps every mode, and only the VCI leaves these out
LEFT_OUT = {"acetic_acid": 1, "chloroacetic_acid": 1}

# Measured fundamentals in cm-1, lowest to highest, gas phase unless noted
EXPERIMENT = {
    "water": [1595, 3657, 3756],
    # Trans-HCOOH, from Table I of Nejad and Sibert, J. Chem. Phys. 154, 064301
    # (2021), https://doi.org/10.1063/5.0039237, not the older NIST list
    "formic_acid": [
        626.17,
        640.73,
        1033.47,
        1104.85,
        1306.2,
        1379.05,
        1776.83,
        2942.06,
        3570.5,
    ],
    # Trans-CH3COOH, from the gas-phase jet and cell spectra of Goubet et al., Phys.
    # Chem. Chem. Phys. 17, 7477 (2015), https://doi.org/10.1039/C4CP05684A, as
    # listed in Table S21 of Käser et al., arXiv:2103.05491. The methyl torsion is
    # in LEFT_OUT, so it is not listed. The two methyl bends are not resolved,
    # which is why 1430 shows up twice
    "acetic_acid": [
        424.0,
        534.5,
        581.5,
        642.0,
        847.0,
        991.0,
        1049.0,
        1184.0,
        1266.0,
        1384.5,
        1430.0,
        1430.0,
        1792.0,
        2944.0,
        2996.0,
        3051.0,
        3585.5,
    ],
    # Cis-syn ClCH2COOH. We could not find a full gas-phase set, so these are the
    # 10 bands Nieminen, Pettersson and Räsänen, J. Phys. Chem. 97, 10925 (1993)
    # measured in an argon matrix, as adopted by the NIST-JANAF tables, Dorofeeva
    # et al., J. Phys. Chem. Ref. Data 30, 475 (2001). Those tables fill in the other
    # 8 modes from ab initio and microwave estimates, which we leave out rather than
    # mix in. The matrix shifts bands a little from the gas phase, so these are only
    # a rough check
    "chloroacetic_acid": [
        492.0,
        611.0,
        792.0,
        891.0,
        929.0,
        1111.0,
        1354.0,
        1428.0,
        1806.0,
        3566.0,
    ],
}


def run_scf(mol):

    mf = dft.RKS(mol, xc=METHOD["xc"])
    mf.grids.level = 4  # finite differences of Hessians need a smooth grid
    mf.conv_tol = 1e-11
    return mf.run()


def equilibrium(name: str):
    """Optimized geometry for one molecule at the level in METHOD"""

    mol = gto.M(atom=VIBRATIONS[name], basis=METHOD["basis"], verbose=0)
    logging.disable(logging.CRITICAL)  # geomeTRIC logs every step
    mol = optimize(run_scf(mol), maxsteps=100)
    logging.disable(logging.NOTSET)
    return mol


def normal_modes(mol, mf):
    """Harmonic frequencies in hartree and mass-weighted mode vectors, one per row"""

    result = thermo.harmonic_analysis(mol, mf.Hessian().kernel())
    assert (
        result["freq_error"] == 0
    ), "imaginary frequency, the geometry is not a minimum"
    mass = mol.atom_mass_list(isotope_avg=True)
    modes = result["norm_mode"] * np.sqrt(mass)[None, :, None]
    omega = result["freq_au"].real / np.sqrt(AMU_TO_ME)
    modes = modes.reshape(len(omega), -1)

    # Each mode can come back with either sign from one Hessian to the next, which
    # flips its cubic constants. We make its first entry above 0.6 of the largest
    # positive, so a scan along a mode matches a force field from another run.
    # Mirror-image atoms tie for the largest, so the largest alone is not enough
    first = np.argmax(np.abs(modes) > 0.6 * np.abs(modes).max(1, keepdims=True), 1)
    modes = modes * np.sign(modes[np.arange(len(omega)), first])[:, None]
    return omega, modes, mass


def hessian_in_modes(mol, coords, modes, omega, mass):
    """Second derivatives along each pair of dimensionless normal coordinates, in hartree"""

    displaced = mol.copy()
    displaced.set_geom_(coords, unit="Bohr")
    hess = run_scf(displaced).Hessian().kernel()
    hess = hess.transpose(0, 2, 1, 3).reshape(3 * mol.natm, 3 * mol.natm)
    w = 1 / np.sqrt(np.repeat(mass, 3) * AMU_TO_ME)
    return modes @ (hess * np.outer(w, w)) @ modes.T / np.sqrt(np.outer(omega, omega))


def quartic_force_field(name: str, step: float = 0.025):
    """Harmonic frequencies, cubic and semi-diagonal quartic force constants, in cm-1"""
    # Third derivatives from first differences of Hessians along each mode, and
    # fourth derivatives of the form ijkk from second differences, as in
    # Barone, J. Chem. Phys. 122, 014108 (2005), with his step of 0.025 angstrom amu^1/2

    mol = equilibrium(name)
    omega, modes, mass = normal_modes(mol, run_scf(mol))
    coords = mol.atom_coords()
    n = len(omega)
    K0 = hessian_in_modes(mol, coords, modes, omega, mass)

    cubic, quartic = {}, {}
    for k in range(n):
        step_q = step * ANGSTROM_TO_BOHR * np.sqrt(AMU_TO_ME * omega[k])
        dx = (modes[k] / np.sqrt(np.repeat(mass, 3) * AMU_TO_ME)).reshape(-1, 3)
        dx = dx * step_q / np.sqrt(omega[k])
        Kp = hessian_in_modes(mol, coords + dx, modes, omega, mass)
        Km = hessian_in_modes(mol, coords - dx, modes, omega, mass)
        first = (Kp - Km) / (2 * step_q)
        second = (Kp + Km - 2 * K0) / step_q**2
        for i, j in product(range(n), repeat=2):
            cubic.setdefault(tuple(sorted((i, j, k))), []).append(first[i, j])
            quartic.setdefault(tuple(sorted((i, j, k, k))), []).append(second[i, j])

    # Most constants come out of more than one displacement, so we average them
    phi3, phi4 = np.zeros((n,) * 3), np.zeros((n,) * 4)
    for idx, values in cubic.items():
        for perm in set(permutations(idx)):
            phi3[perm] = np.mean(values)
    for idx, values in quartic.items():
        for perm in set(permutations(idx)):
            phi4[perm] = np.mean(values)

    return omega * HARTREE_TO_CM, phi3 * HARTREE_TO_CM, phi4 * HARTREE_TO_CM


def drop_lowest(omega, phi3, phi4, n: int):
    """The same force field without its n lowest-frequency modes"""

    # Dropping the mode after the normal mode transformation, the V_drop model of
    # Nejad and Crittenden, so every other constant stays as computed
    keep = np.sort(np.argsort(omega)[n:])
    return (
        omega[keep],
        phi3[np.ix_(keep, keep, keep)],
        phi4[np.ix_(keep, keep, keep, keep)],
    )


def ho_q_matrix(size: int) -> np.ndarray:
    """Dimensionless position q in the first size harmonic oscillator states"""

    n = np.arange(1, size)
    return np.diag(np.sqrt(n / 2), 1) + np.diag(np.sqrt(n / 2), -1)


def vci_basis(n_modes: int, max_quanta: int) -> np.ndarray:
    """Every product state with at most max_quanta quanta in total, one row per state"""

    labels = []
    for total in range(max_quanta + 1):
        for modes in combinations_with_replacement(range(n_modes), total):
            labels.append(np.bincount(modes, minlength=n_modes))
    return np.array(labels).reshape(-1, n_modes)


def vci_hamiltonian(omega, phi3, phi4, max_quanta: int):
    """VCI matrix in the harmonic oscillator product basis, in cm-1"""

    n = len(omega)
    labels = vci_basis(n, max_quanta)
    H = np.diag((labels + 0.5) @ omega)

    # Powers of q come from a bigger basis, so truncation does not touch the ones we keep
    q = ho_q_matrix(max_quanta + 5)
    keep = slice(0, max_quanta + 1)
    power = {c: np.linalg.matrix_power(q, c)[keep, keep] for c in range(1, 5)}

    base = (max_quanta + 1) ** np.arange(n)
    keys = labels @ base
    order = np.argsort(keys)

    # Summing phi_S / prod(c!) times prod(q^c) over every multiset S of modes is the
    # same as the full Taylor sum with its 1/3! and 1/4!, once permutations are counted
    terms = [(s, phi3[s]) for s in combinations_with_replacement(range(n), 3)]
    terms += [(s, phi4[s]) for s in combinations_with_replacement(range(n), 4)]
    for s, phi in terms:
        if abs(phi) < 1e-10:
            continue
        mode, count = np.unique(s, return_counts=True)
        coeff = phi / np.prod([factorial(c) for c in count])
        for shift in product(*[range(-c, c + 1, 2) for c in count]):
            target = labels.copy()
            target[:, mode] += shift
            ok = (target >= 0).all(1) & (target.sum(1) <= max_quanta)
            rows = order[np.searchsorted(keys, target[ok] @ base, sorter=order)]
            value = np.prod(
                [power[c][target[ok, m], labels[ok, m]] for m, c in zip(mode, count)], 0
            )
            H[rows, np.where(ok)[0]] += coeff * value

    return H, labels


def fundamentals(E: np.ndarray, C: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fundamental of each mode, from the state with the largest weight on one quantum in it"""

    freq = []
    for i in range(labels.shape[1]):
        row = np.where((labels.sum(1) == 1) & (labels[:, i] == 1))[0][0]
        state = np.argmax(C[row, 1:] ** 2) + 1
        freq.append(E[state] - E[0])
    return np.array(freq)


def converged_quanta(
    omega, phi3, phi4, tol: float = 1.0, start: int = 2, stop: int = 6
):
    """Smallest max_quanta whose fundamentals move by less than tol when it goes up by one"""

    # stop is the biggest basis we build, so the answer is at most stop - 1
    previous = None
    for max_quanta in range(start, stop + 1):
        H, labels = vci_hamiltonian(omega, phi3, phi4, max_quanta)
        nu = fundamentals(*eigh(H), labels)
        if previous is not None and np.max(np.abs(nu - previous)) < tol:
            return max_quanta - 1, previous
        previous = nu
    raise RuntimeError(
        f"fundamentals still move by {tol} cm-1 or more at max_quanta = {stop}"
    )


def main(results_dir: str, molecule: str, max_quanta: int, overwrite: bool):

    max_quanta = max_quanta or MAX_QUANTA[molecule]
    ff_path = f"{results_dir}/forcefields/{molecule}.npz"
    out_path = f"{results_dir}/hamiltonians/{molecule}.npz"
    if os.path.exists(out_path) and not overwrite:
        print(f"Skipping {out_path}, already done")
        return

    # The force field is the slow part, so we keep it even when the matrix is redone
    if not os.path.exists(ff_path):
        print(f"{molecule}: computing the quartic force field, this takes a while")
        omega, phi3, phi4 = quartic_force_field(molecule)
        os.makedirs(os.path.dirname(ff_path), exist_ok=True)
        np.savez(ff_path, omega=omega, phi3=phi3, phi4=phi4)
    ff = np.load(ff_path)
    omega, phi3, phi4 = ff["omega"], ff["phi3"], ff["phi4"]
    n_drop = LEFT_OUT.get(molecule, 0)
    if n_drop:
        print(f"{molecule}: leaving out {np.round(np.sort(omega)[:n_drop])} cm-1")
    omega, phi3, phi4 = drop_lowest(omega, phi3, phi4, n_drop)

    H, labels = vci_hamiltonian(omega, phi3, phi4, max_quanta)
    assert np.allclose(H, H.T), "hamiltonian is not symmetric"
    print(f"{molecule}: {len(omega)} modes, H has a shape of {H.shape}")

    E, C = eigh(H)
    nu = fundamentals(E, C, labels)
    print(f"Harmonic     {np.round(np.sort(omega))}")
    print(f"Fundamentals {np.round(np.sort(nu))}")
    if molecule in EXPERIMENT:
        measured = np.array(EXPERIMENT[molecule])
        print(f"Measured     {measured}")
        if len(measured) < len(nu):
            print(
                f"Only {len(measured)} of {len(nu)} modes are measured, so the rows do not line up"
            )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(
        out_path, H=H, labels=labels, E=E, c0=C[:, 0], units="cm-1", omega=omega, nu=nu
    )


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("-m", "--molecule", type=str, default="water")
    parser.add_argument("-q", "--max-quanta", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    _args = parser.parse_args()
    main(**vars(_args))
