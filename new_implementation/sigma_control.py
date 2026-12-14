from dataclasses import asdict, dataclass


SCALES = (0.1, 0.2, 0.4)
INITIAL_SIGMA = 0.2


def fraction(value):
    return type(value) in (int, float) and 0 <= value <= 1


@dataclass(frozen=True)
class SigmaConfig:
    kind: str
    scales: tuple = ()
    decay: float = 0.0
    low: float = 0.0
    high: float = 0.0
    update_interval: int = 1
    minimum_valid_observations: int = 1

    @classmethod
    def parse(cls, value, blocks):
        if value is None or value == {'kind': 'stock'}:
            return None
        if not isinstance(value, dict):
            raise ValueError('Expected a sigma configuration object')
        if value.keys() == {'kind', 'scales'} and value['kind'] == 'fixed':
            scales = value['scales']
            if (isinstance(scales, (list, tuple)) and len(scales) == blocks
                    and all(type(scale) in (int, float) and scale in SCALES for scale in scales)):
                return cls('fixed', tuple(scales))
            raise ValueError('Fixed sigma requires one scale from {0.1, 0.2, 0.4} per block')
        fields = {'kind', 'decay', 'low', 'high', 'update_interval', 'minimum_valid_observations'}
        if value.keys() == fields and value['kind'] == 'ema':
            if (all(fraction(value[key]) for key in ('decay', 'low', 'high'))
                    and value['decay'] < 1 and value['low'] < value['high']
                    and all(type(value[key]) is int and value[key] > 0
                            for key in ('update_interval', 'minimum_valid_observations'))):
                return cls(**value)
        raise ValueError('Invalid EMA sigma configuration')

    def to_json(self):
        if self.kind == 'fixed':
            return dict(kind=self.kind, scales=list(self.scales))
        return {key: value for key, value in asdict(self).items() if key != 'scales'}


@dataclass(frozen=True)
class SigmaBlock:
    block: int
    draws: int
    used_sigma: float
    prior_ema: float | None
    zero_count: int | None
    valid_count: int | None
    ema: float | None
    next_sigma: float


def fixed_records(scales, draws):
    return tuple(SigmaBlock(block, count, scale, None, None, None, None, scale)
                 for block, (scale, count) in enumerate(zip(scales, draws, strict=True)))


class SigmaController:
    def __init__(self, config, draws):
        self.config, self.draws = config, tuple(draws)
        self.position, self.committed, self.pending = 0, None, None

    @property
    def scales(self):
        if self.committed is None:
            return (INITIAL_SIGMA,) * len(self.draws)
        return tuple(block.next_sigma for block in self.committed)

    def _transition(self, block, draws, sigma, ema, zero, valid, position):
        updated, next_sigma = ema, sigma
        if valid >= self.config.minimum_valid_observations:
            signal = zero / valid
            updated = signal if ema is None else self.config.decay * ema + (1 - self.config.decay) * signal
            if position % self.config.update_interval == 0:
                change = int(updated > self.config.high) - int(updated < self.config.low)
                next_sigma = SCALES[min(len(SCALES) - 1, max(0, SCALES.index(sigma) + change))]
        return SigmaBlock(block, draws, sigma, ema, zero, valid, updated, next_sigma)

    def stage(self, counts, valid_tokens):
        prior = (None,) * len(self.draws) if self.committed is None else tuple(block.ema for block in self.committed)
        self.pending = tuple(
            self._transition(block, draws, sigma, ema, zero, valid_tokens * draws, self.position + 1)
            for block, (draws, sigma, ema, zero) in enumerate(zip(self.draws, self.scales, prior, counts, strict=True))
        )

    def commit(self):
        if self.pending is not None:
            self.position += 1
            self.committed, self.pending = self.pending, None

    def state_dict(self):
        return dict(schema_version=1, position=self.position,
                    blocks=None if self.committed is None else [asdict(block) for block in self.committed])

    def load_state_dict(self, state, *, step=None):
        error = 'Invalid sigma controller checkpoint state'
        if not isinstance(state, dict) or state.keys() != {'schema_version', 'position', 'blocks'}:
            raise ValueError(error)
        position, rows = state['position'], state['blocks']
        if (type(state['schema_version']) is not int or state['schema_version'] != 1
                or type(position) is not int or position < 0 or (step is not None and position != step)):
            raise ValueError(error)
        blocks = None
        if position == 0:
            if rows is not None:
                raise ValueError(error)
        else:
            if not isinstance(rows, list) or len(rows) != len(self.draws):
                raise ValueError(error)
            blocks = []
            for block, (row, draws) in enumerate(zip(rows, self.draws, strict=True)):
                if not isinstance(row, dict) or row.keys() != SigmaBlock.__dataclass_fields__.keys():
                    raise ValueError(error)
                sigma, ema, zero, valid = (row[key] for key in ('used_sigma', 'prior_ema', 'zero_count', 'valid_count'))
                if (type(sigma) not in (int, float) or sigma not in SCALES
                        or (ema is not None and not fraction(ema))
                        or type(zero) is not int or type(valid) is not int or not 0 <= zero <= valid
                        or type(row['block']) is not int or type(row['draws']) is not int
                        or (row['ema'] is not None and not fraction(row['ema']))
                        or type(row['next_sigma']) not in (int, float)
                        or valid % draws or (position == 1 and (sigma != INITIAL_SIGMA or ema is not None))):
                    raise ValueError(error)
                expected = self._transition(block, draws, sigma, ema, zero, valid, position)
                if asdict(expected) != row:
                    raise ValueError(error)
                blocks.append(expected)
            if len({block.valid_count // block.draws for block in blocks}) != 1:
                raise ValueError(error)
        self.position, self.committed, self.pending = position, None if blocks is None else tuple(blocks), None
