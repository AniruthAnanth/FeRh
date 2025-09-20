#!/usr/bin/env python3
"""
FeRh epitaxial strain workflow with vasppy + phonopy.

High-level steps:
- build CsCl (bcc-like) FeRh structure and CuAu-like structure variants
- create input folders for FM and AFM-II magnetic configurations
- loop over biaxial strains: constrain a and b, relax c by energy scan (single-point static relax approach)
- create POSCAR/INCAR/KPOINTS with PBE, ENCUT=550, MAGMOM settings
- collect energies via vasppy Calculation parser after VASP runs
- phonon workflow: produce displaced supercells (phonopy), create POSCAR-{N} files for VASP force calculations
- nonlinear elasticity fit: fit energy(η) expansion up to 5th order with simulated annealing + least squares

Note: you MUST provide POTCAR files (POTCAR_DIR).
"""

import os
import shutil
import subprocess
import itertools
import numpy as np
from math import isclose
from pathlib import Path
import json
from typing import List, Tuple, Dict

# vasppy + pymatgen
from vasppy.poscar import Poscar
from vasppy.calculation import Calculation
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar as PMGPoscar
from pymatgen.io.vasp.outputs import Vasprun

# phonopy
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.interface.vasp import get_displacements_and_supercells, parse_vasp, write_vasp
# fitting
from scipy.optimize import least_squares

# -------------------------
# User-editable parameters
# -------------------------
PBE_INCAR_DEFAULT = {
    "SYSTEM": "FeRh",
    "ENCUT": 550,
    "ISMEAR": 1,
    "SIGMA": 0.2,
    "ISPIN": 2,
    "ALGO": "Normal",
    "EDIFF": 1e-6,
    "EDIFFG": -0.01,        # For ionic relaxations (if you choose to relax)
    "IBRION": 2,
    "NSW": 99,
    "ISIF": 4,              # relax ions + cell shape/volume (you may change for constrained runs)
    "LREAL": "Auto",
    "LWAVE": False,
    "LCHARG": False,
    # add LDAU if you want; for base PBE we omit +U here
}

POTCAR_DIR = "/path/to/your/potcars"   # <- EDIT to your POTCAR dir (contains Fe, Rh POTCAR files)
VASP_CMD = "vasp_std"                  # or "mpirun -np 24 vasp_std" on your cluster

# high-precision kpoints
KPOINTS_2ATOM = (19, 19, 19)
KPOINTS_16ATOM = (11, 11, 11)

# strain grid for biaxial epitaxial strain (relative changes)
STRAIN_GRID = np.linspace(-0.04, 0.04, 17)  # -4%..+4% in 0.5% steps (adjustable)
OUTDIR = Path("FeRh_strain_study")
OUTDIR.mkdir(exist_ok=True)

# magnetic initializations (MAGMOM strings)
MAGMOM_FM = "3.3 1.0"  # Fe Rh approx; VASP expects list per atom; we'll expand later
MAGMOM_AFM_II = None   # we'll set site-specific moments per POSCAR

# -------------------------
# Helper functions
# -------------------------
def make_cscl_fe_rh(a_angstrom: float = 2.99) -> Structure:
    """
    Build CsCl (CsCl/simple B2) structure of FeRh in pymatgen Structure.
    Fe at (0,0,0), Rh at (0.5,0.5,0.5) in cubic cell of lattice a.
    Default a value is an initial guess; relax with DFT.
    """
    lattice = Lattice.cubic(a_angstrom)
    # Fe at origin, Rh at body center
    species = ["Fe", "Rh"]
    coords = [[0,0,0], [0.5,0.5,0.5]]
    s = Structure(lattice, species, coords)
    return s

def make_cuau_like(a: float = 3.0, c: float = 3.0) -> Structure:
    """
    Example CuAu-like (L1_0 / fcc-like) variant; place Fe/Rh on alternating sites.
    We'll just return a primitive tetragonal cell as a starting point.
    """
    lattice = Lattice.from_parameters(a, a, c, 90, 90, 90)
    # Place Fe at (0,0,0), Rh at (0.5,0.5,0.5) to mimic CuAu ordering
    species = ["Fe", "Rh"]
    coords = [[0,0,0], [0.5,0.5,0.5]]
    s = Structure(lattice, species, coords)
    return s

def expand_magmom_for_structure(struct: Structure, sign_pattern: List[int]) -> List[float]:
    """
    Create MAGMOM list for structure where Fe sites get ±3.0 depending on sign_pattern.
    sign_pattern should be len == number of Fe sites and contain 1 or -1 for each Fe.
    Non-Fe get 0.0 or small values.
    """
    mags = []
    fe_index = 0
    for site in struct:
        if site.specie.symbol == "Fe":
            mags.append(3.0 * sign_pattern[fe_index])
            fe_index += 1
        elif site.specie.symbol == "Rh":
            mags.append(0.1)  # small initial moment
        else:
            mags.append(0.0)
    return mags

def write_vasp_inputs(dirpath: Path, structure: Structure, incar_dict: dict,
                      kpoints_tuple=(11,11,11), magmom: List[float]=None,
                      potcar_elements: List[str]=None):
    """
    Write POSCAR, INCAR, KPOINTS in dirpath using pymatgen writers.
    POTCAR is copied from POTCAR_DIR based on potcar_elements list.
    """
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    pos = PMGPoscar(structure)
    pos.write_file(dirpath / "POSCAR")

    incar = Incar(incar_dict)
    if magmom is not None:
        incar["MAGMOM"] = magmom
    incar.write_file(dirpath / "INCAR")

    k = Kpoints(grid_density=kpoints_tuple, style='Gamma')
    # Kpoints(grid_density) constructor expects density, but we'll write a mesh explicitly:
    k = Kpoints.monkhorst_automatic(kpoints_tuple)
    k.write_file(dirpath / "KPOINTS")

    # POTCAR: the script will attempt to cat POTCARs from POTCAR_DIR in element order.
    if potcar_elements:
        potcars = []
        for el in potcar_elements:
            pot_path = Path(POTCAR_DIR) / el / "POTCAR"
            if not pot_path.exists():
                # we also accept direct files named POTCAR_{element} or POTCAR.{el}
                alt = Path(POTCAR_DIR) / f"POTCAR_{el}"
                if alt.exists():
                    pot_path = alt
                else:
                    raise FileNotFoundError(f"POTCAR for {el} not found. Looked at {pot_path}")
            potcars.append(pot_path.read_bytes())
        # write merged POTCAR
        with open(dirpath / "POTCAR", "wb") as f:
            for p in potcars:
                f.write(p)

def run_vasp(workdir: Path, vasp_cmd: str = VASP_CMD):
    """
    Run VASP in the given directory. This is a thin wrapper around subprocess.
    You may need to adapt this to your scheduler (e.g., sbatch, mpirun).
    """
    oldcwd = Path.cwd()
    os.chdir(workdir)
    try:
        print(f"Running VASP in {workdir} with command: {vasp_cmd}")
        # this call blocks until VASP finishes
        subprocess.run(vasp_cmd.split(), check=True)
    finally:
        os.chdir(oldcwd)

def parse_energy_from_outdir(outdir: Path) -> float:
    """
    Use vasppy Calculation / Vasprun to read final energy (eV) from VASP run.
    """
    outdir = Path(outdir)
    vasprun_xml = outdir / "vasprun.xml"
    if vasprun_xml.exists():
        vr = Vasprun(str(vasprun_xml))
        # final total energy in eV
        return vr.final_energy
    # fallback to vasppy Calculation if CONTCAR/OUTCAR present
    calc = Calculation(outdir)
    energy = None
    try:
        energy = calc.get_energy()
    except Exception:
        pass
    if energy is None:
        raise FileNotFoundError(f"No energy detected in {outdir}. Check VASP outputs.")
    # vasppy returns strings like "-123.456 eV" sometimes; convert
    if isinstance(energy, str):
        return float(energy.split()[0])
    return float(energy)

# -------------------------
# Epitaxial (biaxial) strain loop
# -------------------------
def apply_biaxial_strain_and_write_jobs(base_struct: Structure,
                                        strains: np.ndarray,
                                        base_outdir: Path,
                                        magnetic_state: str = "FM",
                                        relax_c_by_scan: bool = True,
                                        potcar_elements: List[str] = ["Fe", "Rh"]):
    """
    For each biaxial strain (applied to a,b), create a folder and write INCAR/KPOINTS/POSCAR.
    If relax_c_by_scan=True: for each strained a,b we sweep c around the scaled c to find minimum energy
    (this is a simple 1D scan, not a full relaxation).
    """
    base_outdir.mkdir(parents=True, exist_ok=True)
    # choose kpoints based on cell size
    is_primitive_2atom = len(base_struct) == 2
    kpoints = KPOINTS_2ATOM if is_primitive_2atom else KPOINTS_16ATOM

    for eps in strains:
        # create strained lattice: scale a and b, keep original c initially
        s = base_struct.copy()
        a0, b0, c0 = s.lattice.abc
        new_a = a0 * (1.0 + eps)
        new_b = b0 * (1.0 + eps)
        # construct new lattice keeping angles same
        lattice = Lattice.from_parameters(new_a, new_b, c0, *s.lattice.angles)
        s.modify_lattice(lattice)

        folder = base_outdir / f"strain_{eps:.4f}"
        folder.mkdir(parents=True, exist_ok=True)

        # magnetic initialization
        if magnetic_state.upper() == "FM":
            # simple uniform MAGMOM: Fe ~3.3, Rh ~1.0
            magmom = []
            for site in s:
                if site.specie.symbol == "Fe":
                    magmom.append(3.3)
                elif site.specie.symbol == "Rh":
                    magmom.append(1.0)
                else:
                    magmom.append(0.0)
        elif magnetic_state.upper() == "AFM2" or magnetic_state.upper() == "AFM-II" or magnetic_state.upper() == "AFM":
            # simple AFM-II pattern: alternate Fe up/down. This assumes the Fe sites are
            # placed such that alternating sign makes sense. Expand as needed for supercells.
            # create pattern: + - + - for Fe sites
            fe_sites = [i for i,site in enumerate(s) if site.specie.symbol == "Fe"]
            # naive alternating pattern
            sign_pattern = [1 if (i % 2 == 0) else -1 for i in range(len(fe_sites))]
            magmom = []
            fe_idx = 0
            for site in s:
                if site.specie.symbol == "Fe":
                    magmom.append(3.0 * sign_pattern[fe_idx])
                    fe_idx += 1
                elif site.specie.symbol == "Rh":
                    magmom.append(0.1)
                else:
                    magmom.append(0.0)
        else:
            magmom = None

        # If relax_c_by_scan: generate several c values around c0, write jobs for each
        if relax_c_by_scan:
            # percent scan for c
            c_scales = np.linspace(0.98, 1.02, 9)  # small scan ±2%
            for sc in c_scales:
                s2 = s.copy()
                new_c = c0 * sc
                lat = Lattice.from_parameters(new_a, new_b, new_c, *s.lattice.angles)
                s2.modify_lattice(lat)
                subdir = folder / f"cscan_{sc:.4f}"
                pot_elems = potcar_elements
                # INCAR: for constrained relax we want to allow ions to relax but keep a,b fixed.
                incar = PBE_INCAR_DEFAULT.copy()
                # Constrain a,b: use ISIF = 4 for VASP to relax ions + c lattice parameter? 
                # Practical approach: use fixed cell shape but allow ions to relax (ISIF=2) and
                # run single-point energies for each c; or run full relaxation with
                # selective dynamics if wanting only c to relax — here we do energy scan (single-point).
                incar["ISIF"] = 2   # relax ions only if you set NSW>0, but we'll keep NSW=0 for single-point
                incar["NSW"] = 0
                # write inputs
                write_vasp_inputs(subdir, s2, incar, kpoints_tuple=kpoints, magmom=magmom, potcar_elements=pot_elems)
                # user will run VASP here (call run_vasp(subdir) if available)

        else:
            # single point with current c
            incar = PBE_INCAR_DEFAULT.copy()
            write_vasp_inputs(folder, s, incar, kpoints_tuple=kpoints, magmom=magmom, potcar_elements=potcar_elements)

# -------------------------
# Collect energies and find minimum c for each biaxial strain point
# -------------------------
def collect_min_energy_vs_strain(base_outdir: Path, strains: np.ndarray) -> Dict[float, Tuple[float, float]]:
    """
    For each strain directory, read energies for cscan_* subdirs and return dict:
    {strain: (min_energy_eV, optimal_c_scale)}
    """
    results = {}
    for eps in strains:
        folder = base_outdir / f"strain_{eps:.4f}"
        if not folder.exists():
            print(f"Warning: {folder} missing - skip")
            continue
        energies = []
        c_scales = []
        for sub in sorted(folder.glob("cscan_*")):
            try:
                e = parse_energy_from_outdir(sub)
            except Exception as exc:
                print(f"Could not parse energy from {sub}: {exc}")
                continue
            # extract c scale from dirname
            sc = float(sub.name.split("_")[1])
            energies.append(e)
            c_scales.append(sc)
        if len(energies) == 0:
            results[eps] = (np.nan, np.nan)
            continue
        energies = np.array(energies)
        c_scales = np.array(c_scales)
        idx = energies.argmin()
        results[eps] = (float(energies[idx]), float(c_scales[idx]))
    return results

# -------------------------
# Phonon workflow with phonopy
# -------------------------
def phonopy_generate_supercells_and_poscars(structure: Structure, supercell_matrix=(2,2,2), displacement_distance=0.01, outdir: Path = Path("phonopy_job")):
    """
    Use phonopy to generate displaced supercells and write POSCAR-{n} files into outdir.
    After you run VASP on each POSCAR-{n} and collect forces (i.e., run VASP and produce vasprun.xml
    or OUTCAR files), phonopy can collect FORCE_SETS and compute phonons.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # convert pymatgen Structure to phonopy Atoms
    positions = [site.coords for site in structure]
    symbols = [site.specie.symbol for site in structure]
    cell = (structure.lattice.matrix, symbols, positions)
    phonopy_atoms = PhonopyAtoms(symbols=symbols, cell=structure.lattice.matrix, scaled_positions=structure.frac_coords)

    phonon = Phonopy(phonopy_atoms, supercell_matrix)
    # get displacements and supercells
    phonon.generate_displacements(distance=displacement_distance)
    supercells = phonon.get_supercells_with_displacements()

    # write POSCAR-{i} for each supercell
    for i, sc in enumerate(supercells):
        sc_pmg = PhonopyAtoms(symbols=sc.get_chemical_symbols(),
                              cell=sc.get_cell(),
                              scaled_positions=sc.get_scaled_positions())
        poscar_path = outdir / f"POSCAR-{i:03d}"
        write_vasp(poscar_path.as_posix(), sc_pmg)  # writes VASP POSCAR style
        # You must run VASP for each POSCAR-{i} to produce FORCE_SETS input (i.e., vasprun.xml or OUTCAR with forces)
    # Also write a STANDARD POSCAR for reference:
    PMGPoscar(structure).write_file(outdir / "POSCAR")
    print(f"Wrote {len(supercells)} displaced supercells to {outdir}. Run VASP on each POSCAR-### to gather forces.")

    # Save phonopy object to disk (pickle-like) for later analysis if desired:
    phonopy_pickle = outdir / "phonopy.pickle"
    try:
        import pickle
        with open(phonopy_pickle, "wb") as f:
            pickle.dump(phonon, f)
    except Exception:
        pass

    return outdir

# -------------------------
# Nonlinear elasticity fit (polynomial in Lagrangian strain up to 5th order)
# -------------------------
def lagrangian_strain_from_engineering_strain(eps):
    """
    For small finite strains, Lagrangian (Green) strain η is:
    η = 0.5*( (1+ε)^2 - 1 ) = ε + 0.5 ε^2
    for uniaxial engineering strain ε. For biaxial states we'll compute appropriate invariants.
    We'll implement 1D version per-mode: user should supply η array.
    """
    return eps + 0.5 * eps**2

def energy_polynomial(eta, coeffs):
    """
    Energy(η) = Σ_{n=2..N} c_n * η^n
    We can include constant and quadratic terms; for elasticity the linear term in η should be zero if
    energy reference is at zero strain; include c0 for offset and c1 if you want a linear term.
    coeffs: [c0, c1, c2, c3, c4, c5] -> energy = c0 + c1*η + c2*η^2 + ...
    """
    c0 = coeffs[0]
    value = c0 + coeffs[1]*eta
    for n, c in enumerate(coeffs[2:], start=2):
        value += c * (eta**n)
    return value

def fit_energy_polynomial_simulated_annealing(eta_array, energy_array, order=5, niter=2000):
    """
    Fit energy vs η using simple simulated annealing to find initial guess, then refine with least_squares.
    Returns coeffs array length order+1 (including c0, c1).
    """
    assert order <= 5, "Script designed for up to 5th order"
    # normalize energy and eta for numerical stability
    eta_mean = np.mean(eta_array)
    eta_scale = np.max(np.abs(eta_array - eta_mean)) or 1.0
    E_mean = np.mean(energy_array)
    E_scale = np.max(np.abs(energy_array - E_mean)) or 1.0

    eta_norm = (eta_array - eta_mean) / eta_scale
    E_norm = (energy_array - E_mean) / E_scale

    # coefficients vector: c0..c_order  (initial guess zeros)
    m = order + 1
    best = np.zeros(m)
    # random-start SA
    rng = np.random.default_rng(42)
    # initialize with least squares polynomial of degree=order
    poly_init = np.polyfit(eta_norm, E_norm, order)
    # polyfit returns highest-first; convert to c vector low-to-high
    # compute coefficients for increasing powers
    init_coeffs = np.array([0.0]*(m))
    # Evaluate poly_init to get c's by expanding poly into monomials:
    # easiest: set up Vandermonde matrix and solve linear least squares for coefficients with monomials
    V = np.vander(eta_norm, N=m)[:, ::-1]  # columns: eta^0, eta^1, ...
    # solve V @ c = E_norm
    c_ls, *_ = np.linalg.lstsq(V, E_norm, rcond=None)
    best = c_ls.copy()
    best_err = np.sum((V.dot(best) - E_norm)**2)

    T0 = 1.0
    Tmin = 1e-6
    for i in range(niter):
        T = T0 * (0.001 ** (i / (niter - 1))) + Tmin
        # propose small gaussian step
        prop = best + rng.normal(scale=0.1 * (1.0/(1+i/1000.0)), size=best.shape)
        err = np.sum((V.dot(prop) - E_norm)**2)
        if err < best_err or rng.random() < np.exp((best_err - err) / T):
            best = prop
            best_err = err

    # refine with least_squares for final fit (un-normalize back)
    def residuals(c):
        return V.dot(c) - E_norm

    res = least_squares(residuals, best, verbose=0)
    c_final = res.x
    # convert back to original scales: E_norm = (E - E_mean)/E_scale; eta_norm = (eta-eta_mean)/eta_scale.
    # Energy polynomial in original variables can be reconstructed, but for simplicity, return coefficients
    # for polynomial in eta_norm. We'll convert them below to coefficients for original η by performing
    # polynomial basis change if needed. For now, return c_final and scalers to the caller to translate.
    return {
        "coeffs_in_normalized_eta_basis": c_final,
        "eta_mean": eta_mean, "eta_scale": eta_scale,
        "E_mean": E_mean, "E_scale": E_scale,
        "V": V,
        "residual": best_err,
        "fit_result": res
    }

# -------------------------
# Example usage / main
# -------------------------
def main():
    # 1) Build base structures
    cscl = make_cscl_fe_rh(a_angstrom=2.99)   # starting lattice parameter (replace with your relaxed value)
    cuau = make_cuau_like(a=3.0, c=3.0)

    # 2) Prepare directories and write VASP inputs for FM and AFM-II
    fm_dir = OUTDIR / "FM"
    afm_dir = OUTDIR / "AFM-II"
    fm_dir.mkdir(exist_ok=True)
    afm_dir.mkdir(exist_ok=True)

    # Write jobs: biaxial strain scan
    print("Writing FM biaxial strain jobs...")
    apply_biaxial_strain_and_write_jobs(cscl, STRAIN_GRID, fm_dir, magnetic_state="FM", relax_c_by_scan=True)

    print("Writing AFM-II biaxial strain jobs...")
    apply_biaxial_strain_and_write_jobs(cscl, STRAIN_GRID, afm_dir, magnetic_state="AFM-II", relax_c_by_scan=True)

    # After this point: run VASP on each POSCAR (subfolders) externally or call run_vasp() if you have vasp_cmd set.
    print("Input files written. Now run VASP for each subdirectory's POSCAR/INCAR/KPOINTS stacks to generate energies.")

    # 3) (Manual) Run VASP externally or loop run_vasp for each job (careful: requires VASP license)
    # e.g.:
    # for d in fm_dir.rglob("cscan_*"):
    #     run_vasp(d, vasp_cmd=VASP_CMD)

    # 4) After VASP runs: collect min energy vs strain (example)
    # results_fm = collect_min_energy_vs_strain(fm_dir, STRAIN_GRID)
    # results_afm = collect_min_energy_vs_strain(afm_dir, STRAIN_GRID)
    # Save for inspection
    # with open(OUTDIR / "fm_min_energies.json", "w") as f:
    #     json.dump(results_fm, f, indent=2)
    # with open(OUTDIR / "afm_min_energies.json", "w") as f:
    #     json.dump(results_afm, f, indent=2)

    # 5) Phonon: create displaced supercells for one structure/strain point as example
    phon_out = OUTDIR / "phonopy_example"
    phonopy_generate_supercells_and_poscars(cscl, supercell_matrix=(2,2,2), displacement_distance=0.01, outdir=phon_out)
    print("Phonon POSCARs written to", phon_out)

    print("Workflow ready. Next steps (manual or scripted): run VASP on displaced supercells to collect forces, then use phonopy to build FORCE_SETS and compute phonon band structures / DOS.")

if __name__ == "__main__":
    main()