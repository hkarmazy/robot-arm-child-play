"""Phase 5: the embedding memory inside the arm's reach loop.

Each reach the arm gets:
  - what the toy looks like (512-d view, the phase4 synthetic "camera"; GUESS until there is a camera)
  - where it sees the toy: true position + vision noise (GUESS: 2 cm per axis, independent each reach;
    touching needs the fingertip within 1 cm, so seeing alone usually is not enough)
After the reach it records what happened: touched or not, where the hand ended up (a touch reveals the
toy's true position, GUESS), and how long it took.

The memory (ICDL architecture: view -> 64-d embedding, GRU 256 over the session's reaches) reads every
past reach with its outcome. Before each reach, a belief head reads [memory, current view embedding,
seen position] and says where the toy really is; the ICDL identity head names the toy (logit adjusted).
The motor policy (phase3 behaviour-cloning MLP, memoryless) then reaches for the believed position.
So the arm's own past reaches, stored in the memory, steer where it reaches next.

Training is on the arm's own reaches: the outcome of each reach is computed from the arm's own belief
(touch if the believed position is within 1 cm of the toy, as the phase3 motor policy is ~100% accurate),
so the memory learns from what its own reaches produced, not from an oracle. Gradients do not pass
through outcomes.

No-memory control: identical network with the memory state zeroed.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase4_memory"))
sys.path.insert(0, str(ROOT / "phase1_arm"))
import sessions as S  # noqa: E402
from ezarm import toy_layout  # noqa: E402

N_TOYS = 32
NOISE_CM = 2.0      # GUESS: vision noise, cm per axis
TOUCH_CM = 1.0      # success tolerance of the arm (phase1/phase3)
CM = 100.0


def make_data(cond, n_sessions, seed, app, view_rng, layout_base):
    """Sessions -> dict of padded arrays (B, R, ...) in cm. Toy ids follow the confirmed global appeal."""
    sess = S.make_sessions(cond, n_sessions, seed, appeal=True)
    B, R = len(sess), max(len(s) for s in sess)
    X, Y, L = S.views(sess, app, "test", view_rng, fresh=True)
    true = np.zeros((B, R, 2), np.float32)
    for b, s in enumerate(sess):
        lay = toy_layout(n=32, seed=layout_base + b) * CM
        true[b, :len(s)] = lay[s]
    seen = true + NOISE_CM * view_rng.normal(0, 1, true.shape).astype(np.float32)
    return dict(X=X, Y=Y, L=L, true=true, seen=seen, sess=sess)


class ReachMemory(nn.Module):
    """ICDL learner + an episodic store of the arm's own reaches, read through the embedding space.

    First pilot (GRU state alone carrying toy positions) did not learn to use past reaches in 1,500
    updates, so past reaches are also kept as entries (embedding, seen position, where the hand ended,
    touched) and read by similarity in the learned embedding plus closeness of the seen positions.
    The GRU (ICDL) still carries session context for naming the toy.
    """

    def __init__(self, feat=512, memory=True):
        super().__init__()
        self.memory = memory
        self.proj = nn.Sequential(nn.Linear(feat, 128), nn.ReLU(), nn.Linear(128, 64))      # ICDL emb
        self.gru = nn.GRUCell(64 + 2 + 6, 256)                                               # ICDL memory
        self.mix = nn.Sequential(nn.Linear(256 + 64 + 2, 256), nn.ReLU(), nn.Linear(256, 64))  # ICDL out
        self.cls = nn.Linear(64, N_TOYS)
        self.key = nn.Linear(64, 32)
        self.log_pos_scale = nn.Parameter(torch.tensor(np.log(2.0), dtype=torch.float32))   # cm
        self.null = nn.Parameter(torch.tensor(0.0))                                           # "no match" score
        self.where = nn.Sequential(nn.Linear(64 + 7, 128), nn.ReLU(), nn.Linear(128, 2))
        self.reset_store()

    def reset_store(self):
        self.store = None

    def step(self, h, x, seen):
        e = self.proj(x)
        hm = h if self.memory else torch.zeros_like(h)
        out = self.mix(torch.cat([hm, e, seen / 10], -1))
        read = torch.zeros(len(x), 7)
        if self.memory and self.store is not None:
            K, P, Hd, T, M = self.store            # keys (B,J,32), seen (B,J,2), hand (B,J,2), touched (B,J), valid (B,J)
            q = self.key(out)
            sim = (K * q[:, None]).sum(-1) / np.sqrt(32)
            sc = sim - ((P - seen[:, None]) ** 2).sum(-1) / (2 * torch.exp(self.log_pos_scale) ** 2)
            sc = sc.masked_fill(~M, -1e9)
            sc = torch.cat([sc, self.null.expand(len(x), 1)], 1)
            w = torch.softmax(sc, 1)[:, :-1]
            mass = w.sum(1, keepdim=True)
            rel_hand = ((w[..., None] * (Hd - seen[:, None])).sum(1))
            rel_seen = ((w[..., None] * (P - seen[:, None])).sum(1))
            tmass = (w * T).sum(1, keepdim=True)
            read = torch.cat([rel_hand, rel_seen, mass, tmass, (w * T * 0 + w).max(1, keepdim=True)[0]], -1)
        belief = seen + self.where(torch.cat([out, read], -1))
        self._last = (out, e)
        return e, out, self.cls(out), belief

    def update(self, h, e, seen, touched, hand, steps, valid):
        if not self.memory:
            return h
        out, _ = self._last
        k = self.key(out)
        entry = (k[:, None], seen[:, None], hand[:, None], touched[:, None], valid[:, None])
        self.store = entry if self.store is None else tuple(torch.cat([a, b], 1) for a, b in zip(self.store, entry))
        u = torch.cat([e, seen / 10, touched[:, None], hand / 10, (hand - seen) / 10, steps[:, None]], -1)
        return self.gru(u, h)


def outcome_from_belief(belief, true):
    """Self-generated outcome: the motor policy reaches the believed point. Touch if within 1 cm;
    a touch reveals the true position. Steps: GUESS, proportional to search distance (only used as an input)."""
    d = (belief - true).norm(dim=-1)
    touched = (d < TOUCH_CM).float()
    hand = torch.where(touched[:, None] > 0, true, belief)
    return touched, hand, torch.clamp(d / 10, 0, 1)


def unroll(model, D, idx, freq_log=None, compensation="logit", train=True):
    X = torch.from_numpy(D["X"][idx]); Y = torch.from_numpy(D["Y"][idx])
    true = torch.from_numpy(D["true"][idx]); seen = torch.from_numpy(D["seen"][idx])
    B, R = Y.shape
    h = torch.zeros(B, 256)
    model.reset_store()
    loss_w, loss_c, n = 0.0, 0.0, 0
    rec = dict(belief=[], touched=[], out=[], emb=[], scores=[])
    for r in range(R):
        m = Y[:, r] >= 0
        if not m.any():
            break
        e, out, sc, belief = model.step(h, X[:, r], seen[:, r])
        if train:
            lw = ((belief - true[:, r]) ** 2).sum(-1)
            adj = sc + freq_log if (compensation == "logit" and freq_log is not None) else sc
            lc = F.cross_entropy(adj, Y[:, r].clamp(min=0), reduction="none")
            loss_w = loss_w + (lw * m).sum(); loss_c = loss_c + (lc * m).sum(); n += int(m.sum())
        with torch.no_grad():
            touched, hand, steps = outcome_from_belief(belief.detach(), true[:, r])
        h_new = model.update(h, e, seen[:, r], touched, hand, steps, m)
        h = torch.where(m[:, None], h_new, h)
        for k, v in (("belief", belief), ("touched", touched), ("out", out), ("emb", e), ("scores", sc)):
            rec[k].append(v.detach())
    rec = {k: torch.stack(v, 1).numpy() for k, v in rec.items()}
    return ((loss_w / n, loss_c / n) if n else (None, None)), rec
