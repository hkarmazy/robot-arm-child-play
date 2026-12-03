"""Play sessions for the memory learner: which toy the arm meets at each token, and what it looks like.

One token = one non-idle 5 s child bin = one 2 s arm reach (as in phase3_bc). E-Z or Sieve picks the toy.
Re-picking the toy in hand gives a repeated token (the arm keeps holding it).

GUESS (appeal): E-Z's favourite toy is different in every session, so across sessions every toy is
about equally frequent and "frequent vs rare toy" (and logit adjustment) would mean nothing. Here each
session's toys are named in order of first touch: the 1st new toy touched becomes a draw from a
global Zipf "appeal" ranking (rank k weight k^(-1/1.8), the ICDL exponent), the 2nd new toy the next draw,
and so on (Plackett-Luce). The sampler's dynamics are untouched. With E-Z the early toys get most
of the repeats, so toy 0 ends up globally frequent; with Sieve nearly every toy is touched about equally,
so global frequencies stay close to flat. --appeal off turns this off.

GUESS (appearance): there is no camera yet. Each toy gets a fixed 512-d "frozen encoder" vector
(8 look-alike families of 4 toys); each encounter is that vector plus noise drawn from a fixed bank
(450 train, 50 validation, 100 test views per toy, like the CIFAR split) and a small per-encounter jitter.
Noise is set so a classifier on one view alone is about 65-70% correct, close to the ICDL "alone" numbers.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ez_reach"))
sys.path.insert(0, str(ROOT / "phase1_arm"))
from ez_reach import load_triplets, EZSampler, SieveSampler, generate_series  # noqa: E402

N_TOYS, FEAT, MAX_TOK = 32, 512, 180
ZIPF_EXP = 1 / 1.8
TRIPLETS = ROOT / "ez_reach" / "data" / "child_triplets.csv"


def appearance(sigma=6.0, fam_w=1.0, own_w=0.45, jitter=0.25, seed=2026):
    """Toy prototypes and view banks. Same for every run (the 'encoder' is frozen and shared)."""
    rng = np.random.default_rng(seed)
    fam = rng.normal(0, 1, (8, FEAT))
    own = rng.normal(0, 1, (N_TOYS, FEAT))
    # GUESS: toy k belongs to family k % 8, so look-alikes are spread over the appeal ranks.
    proto = fam_w * fam[np.arange(N_TOYS) % 8] + own_w * own
    banks = {}
    for name, n in (("train", 450), ("val", 50), ("test", 100)):
        banks[name] = (proto[:, None, :] + sigma * rng.normal(0, 1, (N_TOYS, n, FEAT))).astype(np.float32)
    return dict(proto=proto.astype(np.float32), banks=banks, jitter=jitter, sigma=sigma)


def toy_names(series, rng, appeal=True):
    """Map sampler object ids to toy ids: k-th new toy touched -> k-th draw of a Plackett-Luce appeal order."""
    if not appeal:
        return list(series)
    w = (np.arange(N_TOYS) + 1.0) ** (-ZIPF_EXP)
    order = np.argsort(-(np.log(w) + rng.gumbel(size=N_TOYS)))
    m = {}
    for o in series:
        if o not in m:
            m[o] = int(order[len(m)])
    return [m[o] for o in series]


def make_sessions(cond, n, seed, appeal=True):
    """n sessions (cycling over the 75 child triplets in a seeded random order). Returns list of int arrays."""
    trip = load_triplets(TRIPLETS)
    rng = np.random.default_rng([seed, {"ez": 0, "sieve": 1}[cond]])
    out = []
    picks = np.concatenate([rng.permutation(len(trip)) for _ in range(n // len(trip) + 1)])[:n]
    for i in picks:
        p = trip[i]
        S = EZSampler if cond == "ez" else SieveSampler
        ser = [o for o in generate_series(S(p.N, p.S, rng=np.random.default_rng(rng.integers(2**63))), p.T)
               if o is not None]
        if len(ser) < 3:  # GUESS: very short sessions (a few tokens) carry no sequence; redraw.
            ser = ser + [o for o in generate_series(S(p.N, max(p.S, .5), rng=np.random.default_rng(rng.integers(2**63))), 40)
                         if o is not None]
        out.append(np.array(toy_names(ser, rng, appeal)[:MAX_TOK], np.int64))
    return out


def views(sessions, app, bank, rng, fresh=False):
    """Feature tensor (B, T, 512), labels (B, T) padded with -1, lengths.
    fresh=True: every encounter is a brand-new view (prototype + noise), no finite bank."""
    B, T = len(sessions), max(len(s) for s in sessions)
    X = np.zeros((B, T, FEAT), np.float32)
    Y = np.full((B, T), -1, np.int64)
    L = np.array([len(s) for s in sessions])
    bk = app["banks"][bank]
    for b, s in enumerate(sessions):
        if fresh:
            X[b, :len(s)] = app["proto"][s] + app["sigma"] * rng.normal(0, 1, (len(s), FEAT))
        else:
            idx = rng.integers(0, bk.shape[1], len(s))
            X[b, :len(s)] = bk[s, idx] + app["jitter"] * rng.normal(0, 1, (len(s), FEAT))
        Y[b, :len(s)] = s
    return X, Y, L
