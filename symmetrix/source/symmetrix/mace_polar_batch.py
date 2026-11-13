"""Batched evaluation of independent MACE-POLAR-1 structures.

The functions here are bound as methods of
:class:`symmetrix.calculator.Symmetrix`. They group structures by periodicity
and evaluate each group in one native call through the family adapter's
``evaluate_batch``.
"""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import all_changes

_REFUSALS = (
    "resolve different long-range solvers",
    "particle-mesh solver evaluates one",
)


def calculate_polar_batch(calculator, structures, properties=("energy", "forces")):
    """Evaluate independent MACE-POLAR-1 structures in shared native calls.

    Returns one dictionary per structure with ``energy``, ``free_energy``,
    and the requested ``forces``, ``stress``, and ``dipole``, equal to
    :meth:`calculate` on each structure alone to rounding. Structures with
    the same periodicity are evaluated in one native call, in which every
    structure keeps its own cell, charge, spin, and field and resolves the
    long-range solver it would resolve alone. A group whose structures
    resolve different solvers, or the particle-mesh solver, is evaluated
    one structure at a time. The calculator's own results are reset,
    because a batch replaces the evaluator's prepared graph.
    """

    if calculator._native_model_type != "MACE_Polar":
        raise ValueError("calculate_polar_batch requires a MACE_Polar model.")
    adapter = calculator._family_frontend_adapter
    structures = list(structures)
    properties = list(dict.fromkeys(("energy", *properties)))
    groups = {}
    for index, atoms in enumerate(structures):
        key = tuple(bool(value) for value in atoms.pbc)
        groups.setdefault(key, []).append(index)
    results = [None] * len(structures)
    try:
        for indices in groups.values():
            members = [structures[index] for index in indices]
            try:
                values = adapter.evaluate_batch(calculator, members, properties)
            except ValueError as error:
                if not any(refusal in str(error) for refusal in _REFUSALS):
                    raise
                values = [
                    _calculate_alone(calculator, atoms, properties) for atoms in members
                ]
            else:
                add_corrections(calculator, members, values, properties)
            for index, value in zip(indices, values):
                results[index] = value
    finally:
        _reset(calculator)
    return results


def add_corrections(calculator, members, values, properties):
    # The native batch evaluates the model only; corrections such as D3 are
    # added per structure, as calculate() adds them to a single evaluation.
    if not calculator._correction_pipeline:
        return
    from .calculator import _FIELD_ADDITIVE_PROPERTIES

    additive = [name for name in properties if name in _FIELD_ADDITIVE_PROPERTIES]
    for atoms, value in zip(members, values):
        calculator._correction_pipeline.add_results(atoms, value, additive)


def _calculate_alone(calculator, atoms, properties):
    _reset(calculator)
    calculator.calculate(atoms.copy(), properties, all_changes)
    result = {}
    for name in ("energy", "free_energy", "forces", "stress", "dipole"):
        if name in calculator.results and (name in properties or name == "free_energy"):
            value = calculator.results[name]
            result[name] = (
                np.array(value, dtype=float, copy=True)
                if isinstance(value, np.ndarray)
                else float(value)
            )
    return result


def _reset(calculator):
    # The batch prepared its own joined graph on the evaluator; the next
    # single evaluation must prepare its graph again.
    calculator.reset()
    calculator._neighbor_cache = None
    calculator._polar_graph_inputs = None
