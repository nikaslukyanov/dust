"""An estimator option recorded only when changed must still block a resume that drops it.

Run: python -m pytest new_implementation/test_resume_options.py
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dust import train  # noqa: E402
from test_local_horizon import CONFIG, NREP, tiny_recipe  # noqa: E402


def run(output, steps, resume=False, **options):
    rows = torch.randint(0, CONFIG.vocab_size, (16, 9), generator=torch.Generator().manual_seed(0))
    return train(CONFIG, tiny_recipe(NREP), rows, rows[:4], None, output, steps=steps, eval_interval=1, seed=0, batch_size=4,
                 checkpoint_interval=1, resume=resume, echo=lambda *args: None, **options)


@pytest.mark.parametrize('option', [dict(reward_baseline='running'), dict(reward_baseline='clean'),
                                    dict(local_credit='exact'), dict(site_resume=True), dict(antithetic=True)])
def test_resume_refuses_a_dropped_option(tmp_path, option):
    run(tmp_path, 2, **option)
    with pytest.raises(ValueError, match=f'differs from the checkpoint in .*{next(iter(option))}'):
        run(tmp_path, 3, resume=True)
    run(tmp_path, 3, resume=True, **option)  # the same option continues


def test_stock_run_records_no_local_credit(tmp_path):
    result = run(tmp_path, 1)
    assert 'local_credit' not in result
    assert 'local_credit' not in json.loads((tmp_path / 'config.json').read_text())
    saved = torch.load(tmp_path / 'state.pt', weights_only=False)['extra']['fingerprint']
    assert 'local_credit' not in saved
