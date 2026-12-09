"""Evaluate VIBFREQ spectra after relaxing the released molecular geometries."""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.optimize import BFGS

from lambench.tasks.calculator.molecule_utils import molecule_atoms, read_jsonl

if TYPE_CHECKING:
    from ase.calculators.calculator import Calculator

    from lambench.models.ase_models import ASEModel

logger = logging.getLogger(__name__)

# Convert sqrt(eV / Å² / amu) from angular frequency to cm⁻¹.
CM1_FACTOR = math.sqrt(1.602176634e-19 / (1e-20 * 1.66053906660e-27)) / (
    2 * math.pi * 29979245800
)


def run_inference(model: ASEModel, test_data: Path) -> dict[str, float | None]:
    manifest = json.loads((test_data / "manifest.json").read_text())
    if manifest["suite_id"] != "vibfreq" or manifest["readiness"] != "ready":
        raise ValueError(f"Invalid VIBFREQ release at {test_data}")
    cases = _load_cases(test_data, manifest)
    protocol = manifest["protocol"]
    bond_protocol = manifest["molecule_count_protocol"]

    calc = model.calc
    harmonic_errors = []
    experimental_errors = []
    for frame, modes in cases:
        try:
            frequencies = _molecule_frequencies(
                model, calc, frame, protocol, bond_protocol
            )
        except (ValueError, RuntimeError) as exc:
            logger.warning("VIBFREQ %s failed: %s", frame["id"], exc)
            continue
        for harmonic, mode in zip(frequencies.tolist(), modes, strict=True):
            harmonic_errors.append(abs(harmonic - mode["reference"]))
            experimental_errors.append(abs(harmonic - mode["reference_experimental"]))

    successful_modes = len(harmonic_errors)
    return {
        "harmonic_mae_cm1": mean(harmonic_errors) if successful_modes else None,
        "experimental_mae_cm1": mean(experimental_errors) if successful_modes else None,
        "success_rate": successful_modes / manifest["observations"],
    }


def _load_cases(test_data: Path, manifest: dict) -> list[tuple[dict, list[dict]]]:
    frames = list(read_jsonl(test_data / "frames.jsonl.gz"))
    observables = list(read_jsonl(test_data / "observables.jsonl.gz"))
    modes_by_molecule = defaultdict(list)
    for mode in observables:
        modes_by_molecule[mode["terms"][0][0]].append(mode)

    if (
        len(frames) != manifest["structures"]
        or {frame["id"] for frame in frames} != modes_by_molecule.keys()
        or not observables
        or len(observables) != manifest["observations"]
        or len({mode["id"] for mode in observables}) != len(observables)
    ):
        raise ValueError("Incomplete VIBFREQ release coverage")

    cases = []
    for frame in frames:
        molecule_id = frame["id"]
        modes = sorted(
            modes_by_molecule[molecule_id], key=lambda mode: mode["harmonic_rank"]
        )
        if [mode["harmonic_rank"] for mode in modes] != list(
            range(frame["expected_modes"])
        ):
            raise ValueError(f"Incomplete VIBFREQ mode labels for {molecule_id}")
        cases.append((frame, modes))
    return cases


def _bonds(
    atoms: Atoms, radii: dict[str, float], cutoff: float
) -> list[tuple[int, int]]:
    distances = atoms.get_all_distances()
    symbols = atoms.get_chemical_symbols()
    return [
        (i, j)
        for i in range(len(atoms))
        for j in range(i + 1, len(atoms))
        if distances[i, j] <= cutoff * (radii[symbols[i]] + radii[symbols[j]])
    ]


def _relax(atoms: Atoms, protocol: dict) -> None:
    """Apply the VIBFREQ BFGS protocol with force and displacement thresholds."""
    start = previous = atoms.get_positions()
    max_steps = protocol["max_steps"]
    with BFGS(atoms, logfile=None, maxstep=protocol["max_step_angstrom"]) as optimizer:
        for step in range(max_steps + 1):
            positions = atoms.get_positions()
            if (
                not np.isfinite(positions).all()
                or np.linalg.norm(positions - start) > 50
            ):
                raise ValueError("geometry_diverged")
            forces = atoms.get_forces()
            if not np.isfinite(forces).all():
                raise ValueError("nonfinite_forces")
            displacement = positions - previous
            if (
                np.linalg.norm(forces, axis=1).max() <= protocol["fmax_eV_angstrom"]
                and np.sqrt(np.mean(forces**2)) <= protocol["frms_eV_angstrom"]
                and np.abs(displacement).max() <= protocol["displacement_max_angstrom"]
                and np.sqrt(np.mean(displacement**2))
                <= protocol["displacement_rms_angstrom"]
            ):
                return
            if step < max_steps:
                previous = positions
                optimizer.step()
    raise ValueError("optimization_not_converged")


def _finite_hessian(atoms: Atoms, step: float) -> np.ndarray:
    start = atoms.get_positions()
    hessian = np.empty((start.size, start.size))
    displaced = atoms.positions.reshape(-1)
    try:
        for axis, center in enumerate(start.ravel()):
            displaced[axis] = center + step
            force_plus = atoms.get_forces().ravel()
            displaced[axis] = center - step
            force_minus = atoms.get_forces().ravel()
            displaced[axis] = center
            # Forces are the negative energy gradient. The derivative gives a column.
            hessian[:, axis] = (force_minus - force_plus) / (2 * step)
    finally:
        atoms.positions[:] = start
    if not np.isfinite(hessian).all():
        raise ValueError("invalid_Hessian")
    return (hessian + hessian.T) / 2


def _vibrational_spectra(
    atoms: Atoms, linear: bool, steps: list[float]
) -> list[np.ndarray]:
    """Use the same mass weighting and vibrational basis for both step sizes."""
    masses = atoms.get_masses()
    roots = np.sqrt(masses)
    centered = atoms.positions - atoms.get_center_of_mass()
    axes = np.eye(3)
    translations = [np.tile(axis, (len(atoms), 1)) for axis in axes]
    rotations = [np.cross(centered, axis) for axis in axes]
    rigid = [(mode * roots[:, None]).ravel() for mode in translations + rotations]
    vectors, singular, _ = np.linalg.svd(np.stack(rigid, axis=1), full_matrices=True)
    rank = 5 if linear else 6
    if linear and singular[-1] > max(singular[0], 1) * 1e-4:
        raise ValueError("linear_reference_became_bent")
    if singular[rank - 1] < singular[0] * 1e-7:
        raise ValueError("rigid_mode_rank_mismatch")

    basis = vectors[:, rank:]
    mass_weights = np.repeat(roots, 3)
    spectra = []
    for step in steps:
        hessian = _finite_hessian(atoms, step)
        weighted = hessian / mass_weights[:, None] / mass_weights[None, :]
        eigenvalues = np.linalg.eigvalsh(basis.T @ weighted @ basis)
        spectra.append(np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * CM1_FACTOR)
    return spectra


def _molecule_frequencies(
    model: ASEModel, calc: Calculator, frame: dict, protocol: dict, bond_protocol: dict
) -> np.ndarray:
    atoms = molecule_atoms(
        model,
        calc,
        frame["symbols"],
        frame["positions"],
        frame["charge"],
        frame["multiplicity"],
        masses=frame["masses"],
    )
    radii = bond_protocol["radii_angstrom"]
    cutoff = bond_protocol["cutoff_multiplier"]
    source_bonds = sorted(tuple(sorted(pair)) for pair in frame["source_bonds"])
    if _bonds(atoms, radii, cutoff) != source_bonds:
        raise ValueError("starting_geometry_graph_mismatch")
    _relax(atoms, protocol)
    if _bonds(atoms, radii, cutoff) != source_bonds:
        raise ValueError("optimized_connectivity_changed")
    for check in frame.get("conformer_checks", []):
        angle = atoms.get_dihedral(*check["indices"])
        error = (angle - check["target_degrees"] + 180) % 360 - 180
        if abs(error) > check["tolerance_degrees"]:
            raise ValueError("specified_conformer_changed")

    coarse, fine = _vibrational_spectra(
        atoms, frame["linear"], protocol["finite_difference_steps_angstrom"]
    )
    if len(fine) != frame["expected_modes"]:
        raise ValueError("vibrational_mode_count_mismatch")
    tolerance = protocol["frequency_convergence_abs_cm1"] + protocol[
        "frequency_convergence_relative"
    ] * np.abs(fine)
    if (np.abs(coarse - fine) > tolerance).any():
        raise ValueError("finite_difference_not_converged")
    if fine.min() < protocol["imaginary_failure_below_cm1"]:
        raise ValueError("imaginary_vibrational_mode")
    return fine
