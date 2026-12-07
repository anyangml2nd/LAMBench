from unittest.mock import Mock, sentinel

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.filters import FrechetCellFilter

from lambench.models import ase_models


@pytest.mark.parametrize("relax_cell", [False, True])
@pytest.mark.parametrize("run_error", [None, RuntimeError("relaxation failed")])
def test_run_ase_relaxation_preserves_existing_callers(
    monkeypatch, run_error, relax_cell
):
    atoms = bulk("Cu")
    filtered_atoms = atoms.copy()
    calculator = EMT()
    observer = Mock()
    optimizer = Mock(spec=["atoms", "insert_observer", "run"])
    optimizer.atoms = sentinel.optimizer_atoms
    fire = Mock(return_value=optimizer)
    monkeypatch.setattr(ase_models, "FIRE", fire)

    def run(**kwargs):
        if run_error is not None:
            raise run_error
        if relax_cell:
            target = fire.call_args.args[0]
            assert target.atoms is atoms
            target.atoms = filtered_atoms
        return False

    optimizer.run.side_effect = run
    result = ase_models.ASEModel.run_ase_relaxation(
        atoms, calculator, 1e-3, 0, False, relax_cell, observer
    )

    (target,), kwargs = fire.call_args
    if relax_cell:
        assert isinstance(target, FrechetCellFilter)
    else:
        assert target is atoms
    assert atoms.calc is calculator
    assert kwargs == {"trajectory": None, "logfile": None}
    optimizer.insert_observer.assert_called_once_with(observer, atoms=optimizer.atoms)
    optimizer.run.assert_called_once_with(fmax=1e-3, steps=0)
    expected_atoms = filtered_atoms if relax_cell else atoms
    assert result is (expected_atoms if run_error is None else None)
