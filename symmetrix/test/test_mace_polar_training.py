"""Weight gradients of MACE-POLAR-1 energies for native training.

The gradients are compared with central finite differences of the energy, in
which single weights of the model JSON are perturbed and the model is loaded
again, so the check does not depend on the reverse code it tests.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from ase import Atoms
from symmetrix.calculator import Symmetrix
from test_mace_polar_frontend import (  # noqa: F401 (pytest fixtures)
    polar_jit_cache,
    polar_model_path,
    polar_models,
)


def _structures():
    rng = np.random.default_rng(7)
    cluster = Atoms(
        "SiHSiH",
        positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.6, 0], [0.2, 0.1, 1.5]],
        pbc=False,
    )
    cluster.positions += rng.normal(0.0, 0.05, (4, 3))
    cluster.center(vacuum=5.0)
    crystal = Atoms(
        "SiH",
        scaled_positions=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        cell=np.diag([3.4, 3.6, 3.8]),
        pbc=True,
    ).repeat((1, 1, 2))
    crystal.rattle(0.05, seed=3)
    return {"isolated": cluster, "periodic": crystal}


def _energy(model, atoms):
    atoms = atoms.copy()
    atoms.calc = Symmetrix(model, dtype="float64")
    return atoms.get_potential_energy()


def _mlp_parameters(model):
    """(layer index, field) of every parameter block in packed order."""

    blocks = []
    for index, layer in enumerate(
        model["polar"]["local_electron_energy"]["mlp"]["layers"]
    ):
        if layer["type"] in ("linear", "layer_norm"):
            blocks += [(index, "weight"), (index, "bias")]
    return blocks


@pytest.mark.parametrize("name", ("isolated", "periodic"))
def test_local_electron_mlp_gradients_match_finite_differences(
    polar_model_path, tmp_path, name
):
    atoms = _structures()[name]
    calculator = Symmetrix(str(polar_model_path), dtype="float64")
    probe = atoms.copy()
    probe.calc = calculator
    probe.get_potential_energy()
    gradients = np.asarray(calculator.evaluator._local_electron_mlp_energy_gradients())

    model = json.loads(polar_model_path.read_text())
    layers = model["polar"]["local_electron_energy"]["mlp"]["layers"]
    offset = 0
    checked = 0
    rng = np.random.default_rng(11)
    step = 1e-4
    for index, field in _mlp_parameters(model):
        count = len(layers[index][field]["values"])
        for element in rng.choice(count, size=min(2, count), replace=False):
            energies = []
            for sign in (1.0, -1.0):
                perturbed = copy.deepcopy(model)
                values = perturbed["polar"]["local_electron_energy"]["mlp"]["layers"][
                    index
                ][field]["values"]
                values[element] += sign * step
                path = tmp_path / f"perturbed-{index}-{field}-{element}-{sign}.json"
                path.write_text(json.dumps(perturbed))
                energies.append(_energy(str(path), atoms))
            expected = (energies[0] - energies[1]) / (2.0 * step)
            assert gradients[offset + element] == pytest.approx(
                expected, rel=1e-5, abs=1e-8
            ), (index, field, int(element))
            checked += 1
        offset += count
    assert offset == len(gradients)
    assert checked >= 8
