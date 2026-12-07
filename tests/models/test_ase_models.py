from unittest.mock import Mock, sentinel

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.filters import FrechetCellFilter

from lambench.models import ase_models


@pytest.mark.parametrize("run_error", [None, RuntimeError("relaxation failed")])
def test_run_ase_relaxation_preserves_existing_callers(monkeypatch, run_error):
    atoms = bulk("Cu")
    calculator = EMT()
    observer = Mock()
    optimizer = Mock(spec=["atoms", "insert_observer", "run"])
    optimizer.atoms = sentinel.optimizer_atoms
    optimizer.run.return_value = False
    optimizer.run.side_effect = run_error
    fire = Mock(return_value=optimizer)
    monkeypatch.setattr(ase_models, "FIRE", fire)

    result = ase_models.ASEModel.run_ase_relaxation(
        atoms, calculator, 1e-3, 0, False, True, observer
    )

    (target,), kwargs = fire.call_args
    assert isinstance(target, FrechetCellFilter)
    assert target.atoms is atoms
    assert atoms.calc is calculator
    assert kwargs == {"trajectory": None, "logfile": None}
    optimizer.insert_observer.assert_called_once_with(observer, atoms=optimizer.atoms)
    optimizer.run.assert_called_once_with(fmax=1e-3, steps=0)
    assert result is (atoms if run_error is None else None)
