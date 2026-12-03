"""Replay stand-in for the E-Z play generator.

The E-Z model is under review for publication, so its equations and code are not in this repository.
This package has the same interface the project's scripts use (load_triplets, EZSampler, SieveSampler,
generate_series), but instead of running the model it replays the toy sequences the real model produced
for every session these scripts draw. The recordings are in ../data/recorded_series.npz.

A sampler is identified by its model (E-Z or random), the integer seed of its random generator, the
number of toys N, the handling rate S and the session length T. Any combination that the scripts in this
repository draw with their default settings is recorded; anything else raises an error. For new sessions,
please reach out by email for the model code, and put it in place of this package.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
_TABLE = None


@dataclass
class EpisodeParams:
    N: int
    T: int
    S: float
    label: str = ""


def load_triplets(path=None) -> list[EpisodeParams]:
    """Session settings (N toys, T five-second bins, S share of bins with a toy in hand) for the 75 sessions."""
    p = Path(path) if path is not None and Path(path).exists() else DATA / "session_settings.csv"
    with open(p, newline="") as f:
        return [EpisodeParams(int(r["N"]), int(r["T"]), float(r["S"])) for r in csv.DictReader(f)]


class _Replay:
    kind = None

    def __init__(self, n_objects: int, S: float, rng: Optional[np.random.Generator] = None, **_):
        if rng is None:
            raise ValueError("replay needs a generator built as np.random.default_rng(<int seed>)")
        self.n_objects, self.S, self.rng = n_objects, S, rng

    def key(self, T):
        return (self.kind, int(self.rng.bit_generator.seed_seq.entropy), int(T), int(self.n_objects), float(self.S))


class EZSampler(_Replay):
    kind = 0


class SieveSampler(_Replay):
    kind = 1


def _table():
    global _TABLE
    if _TABLE is None:
        d = np.load(DATA / "recorded_series.npz")
        ends = np.append(d["offset"][1:], len(d["data"]))
        _TABLE = {(int(k), int(s), int(t), int(n), float(sv)): (int(o), int(e))
                  for k, s, t, n, sv, o, e in zip(d["kind"], d["seed"], d["T"], d["N"], d["S"], d["offset"], ends)}
        _TABLE["data"] = d["data"]
    return _TABLE


def generate_series(sampler: _Replay, T: int) -> list[Optional[int]]:
    """Toy picked in each of T bins (None = no toy handled in that bin), as recorded from the real model."""
    tab = _table()
    k = sampler.key(T)
    if k not in tab:
        raise KeyError("This session was not recorded. The recordings cover the default settings of the scripts "
                       "in this repository; for other sessions, please reach out by email for the E-Z code.")
    o, e = tab[k]
    return [None if v == 255 else int(v) for v in tab["data"][o:e]]
