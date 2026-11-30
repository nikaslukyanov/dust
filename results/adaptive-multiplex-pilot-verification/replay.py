"""Replay calibration decisions with the verified frozen allocator source."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys


@dataclass
class Recipe:
    writers: list[int]
    hidden: list[int]
    hubs: list[int]
    embedding: int
    head: int
    local: dict[str, int]
    nrep: int
    lr: float
    momentum: float
    gamma: float


def replay(cells, allocator_type, options):
    for cell in cells:
        record = cell['calibration']
        initial = Recipe(**cell['initial_recipe'])
        allocator = allocator_type(initial, policy=cell['policy'], code_order=4 if cell['code'] else None,
                                   weights=record['update_weights'], **options)
        method = f'{cell["checkpoint"] or "initialized"} {cell["method"]}'
        if allocator.layout() != record['layout'] or allocator.state_dict() != record['initial_state']:
            raise ValueError(f'{method}: allocator initial state or layout differs')
        for row in record['samples']:
            actual = asdict(allocator.recipe(initial))
            if actual != row['recipe']:
                raise ValueError(f'{method}: allocator used recipe differs at step {row["step"]}')
            allocator.observe(row['split_statistics'])
            changed = allocator.update(row['step'])
            if (changed is not row['changed'] or asdict(allocator.recipe(initial)) != row['next_recipe']
                    or allocator.state_dict() != row['allocator_state']):
                raise ValueError(f'{method}: allocator decision, state, or next recipe differs at step {row["step"]}')


def main():
    source = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(source))
    from allocation import Allocator

    cells, options = json.load(sys.stdin)
    try:
        replay(cells, Allocator, options)
    except (KeyError, TypeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
