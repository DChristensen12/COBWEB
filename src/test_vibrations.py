from math import comb
from types import SimpleNamespace
import numpy as np
import pytest
from pyscf import gto
from pyscf.hessian import thermo
from scipy.linalg import eigh
from hamiltonians import dvr_kinetic
from vibrations import (
    EXPERIMENT,
    HARTREE_TO_CM,
    LEFT_OUT,
    METHOD,
    VIBRATIONS,
    converged_quanta,
    drop_lowest,
    equilibrium,
    fundamentals,
    ho_q_matrix,
    normal_modes,
    quartic_force_field,
    run_scf,
    vci_basis,
    vci_hamiltonian,
)


@pytest.fixture(scope="module")
def water():
    # The force field takes about a minute, so every test shares one
    return quartic_force_field("water")


def dihedral(a, b, c, d):
    """Angle in degrees between the planes through a, b, c and through b, c, d"""

    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - b0 @ b1 * b1, b2 - b2 @ b1 * b1
    return np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w))


def carboxyl(mol):
    """Carboxyl carbon, carbonyl oxygen, hydroxyl oxygen and hydroxyl hydrogen, in angstrom"""

    xyz = mol.atom_coords(unit="Angstrom")
    el = np.array(mol.elements)
    oxygens = xyz[el == "O"]
    # The carboxyl carbon is the one sitting between the two oxygens
    c = min(xyz[el == "C"], key=lambda p: np.linalg.norm(oxygens - p, axis=1).sum())
    carbonyl, hydroxyl = sorted(oxygens, key=lambda o: np.linalg.norm(o - c))
    h = min(xyz[el == "H"], key=lambda p: np.linalg.norm(p - hydroxyl))
    return c, carbonyl, hydroxyl, h


def test_ho_q_matrix():

    # In the harmonic oscillator, <n|q^2|n> = n + 1/2
    q = ho_q_matrix(10)
    assert np.allclose(np.diag(q @ q)[:-1], np.arange(9) + 0.5)


def test_vci_basis_size():

    for n_modes, max_quanta in [(3, 6), (9, 4), (17, 4)]:
        assert len(vci_basis(n_modes, max_quanta)) == comb(
            n_modes + max_quanta, max_quanta
        )


def test_vci_matches_grid_for_one_mode():

    # One anharmonic mode, solved in the harmonic oscillator basis and on a grid
    omega, phi3, phi4 = (
        np.array([1500.0]),
        np.full((1,) * 3, -150.0),
        np.full((1,) * 4, 60.0),
    )
    H, _ = vci_hamiltonian(omega, phi3, phi4, 30)
    E_vci = eigh(H, eigvals_only=True)

    x = np.linspace(-6, 6, 201)
    V = 0.5 * omega[0] * x**2 + phi3[0, 0, 0] * x**3 / 6 + phi4[0, 0, 0, 0] * x**4 / 24
    E_grid = eigh(
        dvr_kinetic(len(x), x[1] - x[0], 1 / omega[0]) + np.diag(V), eigvals_only=True
    )
    assert np.allclose(E_vci[:4], E_grid[:4], rtol=0, atol=1e-6)


def test_water_harmonic_matches_pyscf():

    mol = equilibrium("water")
    mf = run_scf(mol)
    # A second Hessian run differs by CPHF noise that can pass 1e-6 cm-1 on other
    # machines, so normal_modes gets the same Hessian as the reference
    hess = mf.Hessian().kernel()
    mf.Hessian = lambda: SimpleNamespace(kernel=lambda: hess)
    omega, modes, _ = normal_modes(mol, mf)
    ref = thermo.harmonic_analysis(mol, hess)["freq_wavenumber"].real
    assert np.allclose(omega * HARTREE_TO_CM, ref, rtol=0, atol=1e-6)
    assert np.allclose(modes @ modes.T, np.eye(len(omega)))


def test_water_fundamentals_near_experiment(water):

    omega, phi3, phi4 = water
    H, labels = vci_hamiltonian(omega, phi3, phi4, 6)
    assert np.allclose(H, H.T)
    E, C = eigh(H)
    nu = np.sort(fundamentals(E, C, labels))
    assert np.all(np.abs(nu - EXPERIMENT["water"]) < 80)


def test_converged_quanta(water):

    omega, phi3, phi4 = water
    max_quanta, nu = converged_quanta(omega, phi3, phi4)
    H, labels = vci_hamiltonian(omega, phi3, phi4, max_quanta + 1)
    E, C = eigh(H)
    assert np.max(np.abs(fundamentals(E, C, labels) - nu)) < 1.0


def test_formic_acid_is_set_up():

    assert "formic_acid" in VIBRATIONS, "add formic acid to VIBRATIONS in vibrations.py"
    mol = gto.M(atom=VIBRATIONS["formic_acid"], basis=METHOD["basis"], verbose=0)
    assert sorted(mol.elements) == ["C", "H", "H", "O", "O"]

    # The geometry should be the trans conformer, with the hydroxyl hydrogen on
    # the same side as the carbonyl oxygen, a dihedral near zero
    c, carbonyl, hydroxyl, h = carboxyl(mol)
    assert (
        abs(dihedral(carbonyl, c, hydroxyl, h)) < 30
    ), "use the trans conformer, O-H hydrogen next to the C=O oxygen"

    measured = EXPERIMENT["formic_acid"]
    assert len(measured) == 9 and list(measured) == sorted(measured)
    assert any(abs(m - 1306) < 5 for m in measured), "the O-H bend sits at 1306 cm-1"


# The logo molecule is R-CH2-COOH, and these are its R = H and R = Cl versions.
# Each has 18 modes with the torsion left out of the VCI, so acetic acid lists the
# other 17. Only 10 of chloroacetic acid's have been measured
@pytest.mark.parametrize(
    "name, r, n_measured", [("acetic_acid", "H", 17), ("chloroacetic_acid", "Cl", 10)]
)
def test_logo_acid_is_set_up(name, r, n_measured):

    assert name in VIBRATIONS, f"add {name} to VIBRATIONS in vibrations.py"
    mol = gto.M(atom=VIBRATIONS[name], basis=METHOD["basis"], verbose=0)
    assert sorted(mol.elements) == sorted(["C", "C", "O", "O", "H", "H", "H", r])

    # Same trans carboxyl group as formic acid
    c, carbonyl, hydroxyl, h = carboxyl(mol)
    assert (
        abs(dihedral(carbonyl, c, hydroxyl, h)) < 30
    ), "use the trans conformer, O-H hydrogen next to the C=O oxygen"

    # R sits in the carboxyl plane, eclipsing the C=O. For acetic acid R is one of
    # the three methyl hydrogens, and the other two sit above and below the plane
    xyz = mol.atom_coords(unit="Angstrom")
    el = np.array(mol.elements)
    alpha = max(xyz[el == "C"], key=lambda p: np.linalg.norm(p - c))
    bonded = [p for p, e in zip(xyz, el) if e == r and np.linalg.norm(p - alpha) < 2.0]
    assert len(bonded) == (3 if r == "H" else 1)
    assert (
        min(abs(dihedral(carbonyl, c, alpha, p)) for p in bonded) < 30
    ), "put R in the plane, on the same side as the C=O oxygen"

    measured = EXPERIMENT[name]
    assert len(measured) == n_measured and list(measured) == sorted(measured)
    assert n_measured <= 3 * mol.natm - 6 - LEFT_OUT[name]
    assert any(1750 < m < 1850 for m in measured), "the C=O stretch sits near 1800 cm-1"


def test_dropping_an_uncoupled_mode():

    # A mode with no couplings adds its own quanta and nothing else, so leaving it
    # out should not move the other fundamentals at all
    rng = np.random.default_rng(0)
    omega = np.array([1200.0, 60.0, 1700.0, 3100.0])
    phi3 = rng.normal(0, 30, (4,) * 3)
    phi4 = np.abs(rng.normal(0, 10, (4,) * 4))
    for phi in (phi3, phi4):
        idx = np.indices(phi.shape).reshape(phi.ndim, -1).T
        for i in idx:
            phi[tuple(i)] = phi[tuple(sorted(i))]  # symmetric in every index
        phi[np.any(np.indices(phi.shape) == 1, axis=0)] = 0.0  # mode 1 is uncoupled

    small = drop_lowest(omega, phi3, phi4, 1)
    assert np.array_equal(small[0], [1200.0, 1700.0, 3100.0])

    H, labels = vci_hamiltonian(omega, phi3, phi4, 4)
    nu = fundamentals(*eigh(H), labels)
    H, labels = vci_hamiltonian(*small, 4)
    assert np.allclose(fundamentals(*eigh(H), labels), nu[[0, 2, 3]], atol=1e-8)


def test_vci_harmonic_limit():

    # Three different frequencies, so swapping two modes would change the energies
    omega = np.array([1600.0, 3700.0, 3800.0])
    n = len(omega)
    H, labels = vci_hamiltonian(omega, np.zeros((n,) * 3), np.zeros((n,) * 4), 4)

    assert np.array_equal(H, np.diag(np.diag(H))), "H is not diagonal"
    expected = [sum(w * (v + 0.5) for w, v in zip(omega, row)) for row in labels]
    assert np.allclose(np.diag(H), expected, rtol=0, atol=1e-9)
