"""Closed, causal entry proposal format for private synthetic research only."""

import json
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from sys import float_info
from types import MappingProxyType

# Feature -> allowed lag/window lengths and dimensionless thresholds.
VOCABULARY = MappingProxyType({
    "close_return": ((1, 3, 10), (-0.02, 0.0, 0.02)),
    "relative_volume": ((5, 20), (0.8, 1.2, 1.5)),
    "close_location": ((None,), (0.25, 0.5, 0.75)),
    "relative_range": ((5, 20), (0.8, 1.2, 1.5)),
    "floor_distance": ((5, 20), (-0.01, 0.0, 0.01)),
})
OPS = (">=", "<=")
OHLCV = ("open", "high", "low", "close", "volume")
MAX_PROPOSAL_BYTES = 512


def _valid_bar(bar):
    if type(bar) is not dict or bar.get("bar_valid") is not True:
        return False
    values = [bar.get(key) for key in OHLCV]
    if any(type(value) not in (int, float) or not 0 < value <= float_info.max
           for value in values):
        return False
    o, h, low, c, _ = values
    return low <= min(o, c) <= max(o, c) <= h


def _ratio(numerator, denominator):
    if not math.isfinite(denominator) or denominator <= 0:
        return None
    ratio = numerator / denominator
    return ratio if math.isfinite(ratio) else None


def _mean(values, n):
    # Scale each term first so a finite average doesn't require a finite raw sum.
    try:
        return math.fsum(value / n for value in values)
    except OverflowError:
        return math.inf


@dataclass(frozen=True)
class Atom:
    feature: str
    window: int | None
    op: str
    threshold: float

    def __post_init__(self):
        if type(self.feature) is not str or self.feature not in VOCABULARY:
            raise ValueError("unknown feature")
        windows, thresholds = VOCABULARY[self.feature]
        if (self.window is not None and type(self.window) is not int) or self.window not in windows:
            raise ValueError("window outside grammar")
        if type(self.op) is not str or self.op not in OPS:
            raise ValueError("operator outside grammar")
        if type(self.threshold) not in (int, float) or self.threshold not in thresholds:
            raise ValueError("threshold outside grammar")
        # Equal numeric representations, including -0.0, use one canonical identity.
        object.__setattr__(self, "threshold", thresholds[thresholds.index(self.threshold)])

    @property
    def key(self):
        return self.feature, self.window if self.window is not None else 0, self.op, self.threshold

    def value(self, previous, current):
        """Caller supplies release-cut prior bars and the current completed signal close."""
        if not _valid_bar(current):
            return None
        if self.feature == "close_location":
            return _ratio(current["close"] - current["low"], current["high"] - current["low"])
        n = self.window
        if len(previous) < n:
            return None
        prior = previous[-n:]
        if not all(_valid_bar(row) for row in prior):
            return None
        if self.feature == "close_return":
            ratio = _ratio(current["close"], prior[0]["close"])
        elif self.feature == "relative_volume":
            return _ratio(current["volume"], _mean((row["volume"] for row in prior), n))
        elif self.feature == "relative_range":
            return _ratio(current["high"] - current["low"], _mean((row["high"] - row["low"] for row in prior), n))
        else:  # floor_distance; validation excludes any other feature.
            ratio = _ratio(current["low"], min(row["low"] for row in prior))
        return None if ratio is None else ratio - 1.0

    def matches(self, previous, current):
        value = self.value(previous, current)
        if value is None:
            return False
        return value >= self.threshold if self.op == ">=" else value <= self.threshold


def allowed_atoms():
    return tuple(
        Atom(feature, window, op, threshold)
        for feature, (windows, thresholds) in sorted(VOCABULARY.items())
        for window in windows for op in OPS for threshold in thresholds
    )


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _reject_constant(_):
    raise ValueError("non-finite JSON number")


@dataclass(frozen=True)
class EntryExpression:
    atoms: tuple[Atom, ...]

    def __post_init__(self):
        if type(self.atoms) is not tuple or len(self.atoms) not in (1, 2) or any(
            type(atom) is not Atom for atom in self.atoms
        ):
            raise ValueError("expression requires one or two atoms")
        atoms = tuple(sorted(self.atoms, key=lambda atom: atom.key))
        if len(atoms) == 2:
            left, right = atoms
            if left == right:
                raise ValueError("duplicate atom")
            if (left.feature, left.window) == (right.feature, right.window):
                bounds = {atom.op: atom.threshold for atom in atoms}
                if len(bounds) == 2 and bounds[">="] > bounds["<="]:
                    raise ValueError("contradictory atoms")
        object.__setattr__(self, "atoms", atoms)

    @classmethod
    def from_settings(cls, value):
        if type(value) is not dict or set(value) != {"atoms"} or type(value["atoms"]) is not list:
            raise ValueError("expression requires an atoms array")
        if not 1 <= len(value["atoms"]) <= 2 or any(
            type(atom) is not dict or set(atom) != {"feature", "window", "op", "threshold"} for atom in value["atoms"]
        ):
            raise ValueError("invalid atom schema")
        return cls(tuple(Atom(**atom) for atom in value["atoms"]))

    @classmethod
    def from_json(cls, raw):
        if type(raw) is not bytes or not 1 <= len(raw) <= MAX_PROPOSAL_BYTES:
            raise ValueError("proposal must be bounded UTF-8 JSON bytes")
        try:
            value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("invalid proposal JSON") from exc
        return cls.from_settings(value)

    def settings(self):
        return {"atoms": [asdict(atom) for atom in self.atoms]}

    def canonical_bytes(self):
        return json.dumps(self.settings(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def digest(self):
        return sha256(self.canonical_bytes()).hexdigest()

    def matches(self, previous, current):
        return all(atom.matches(previous, current) for atom in self.atoms)
