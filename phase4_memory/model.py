"""The ICDL learner (sg_logit_adjust), rebuilt from logit_adjust_shuffled_graph.md, plus a next-toy head.

Sections refer to that document. Anything not in it is marked GUESS.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_TOYS = 32


class HoldingPlayEmbedder(nn.Module):
    """Section 2. features(512) -> emb(64) -> GRU(256) -> [h, emb t-1, emb t-2, prior 32] -> out(64) -> 32 scores.

    GUESS: the GRU reads emb at t itself (otherwise the current view would never reach the scores).
    Extra (not in the tested model): `next_head`, Linear 256->32 on the GRU state, predicting the toy at t+1.
    It is trained on a detached GRU state so it cannot change the learner (section 8, point 2).
    """

    def __init__(self, feat=512):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat, 128), nn.ReLU(), nn.Linear(128, 64))
        self.gru = nn.GRU(64, 256, batch_first=True)
        self.mix = nn.Sequential(nn.Linear(256 + 64 + 64 + N_TOYS, 256), nn.ReLU(), nn.Linear(256, 64))
        self.cls = nn.Linear(64, N_TOYS)
        self.next_head = nn.Linear(256, N_TOYS)

    def forward(self, x):
        emb = self.proj(x)                                   # (B, T, 64)
        h, _ = self.gru(emb)                                 # (B, T, 256)
        e1 = F.pad(emb, (0, 0, 1, 0))[:, :-1]                # emb at t-1 (zeros at t=0)
        e2 = F.pad(emb, (0, 0, 2, 0))[:, :-2]                # emb at t-2
        prior = torch.full(emb.shape[:2] + (N_TOYS,), 1.0 / N_TOYS)   # prior_mode none: flat slots
        out = self.mix(torch.cat([h, e1, e2, prior], -1))
        return dict(emb=emb, h=h, out=out, scores=self.cls(out), next_scores=self.next_head(h.detach()))


def consolidate(model, X, Y, L):
    """Section 3: the learner's own frequency and transition estimates from its beliefs.
    Every token is named in this first version, so beliefs = names (true counts of the training sessions).
    GUESS: +1 smoothing so log(freq) is finite for a toy never seen."""
    cnt = np.ones(N_TOYS); tr = np.ones((N_TOYS, N_TOYS)) * 1e-3
    for y, l in zip(Y, L):
        s = y[:l]
        np.add.at(cnt, s, 1)
        np.add.at(tr, (s[:-1], s[1:]), 1)
    freq = cnt / cnt.sum()
    trans = tr / tr.sum(1, keepdims=True)
    return freq, trans


def link_weights(freq, trans, thr=0.02):
    """Section 4: linked when transition exceeds the frequency alone, symmetrised, above 0.02."""
    ex = trans - freq[None, :]
    ex = (ex + ex.T) / 2
    np.fill_diagonal(ex, 0)
    return np.where(ex > thr, ex, 0.0)


class HoldingAttractorLoss:
    """Section 4: L = L_cls (logit adjusted) + surprise * 0.3 * L_attract, plus (GUESS) the next-toy CE."""

    def __init__(self, lam2=0.3, decay=0.95, scale=0.5, compensation="logit"):
        self.lam2, self.decay, self.scale, self.comp = lam2, decay, scale, compensation
        self.centres = torch.zeros(N_TOYS, 64); self.seen = torch.zeros(N_TOYS, dtype=torch.bool)
        self.run_cls = None
        self.set_stats(np.full(N_TOYS, 1 / N_TOYS), np.full((N_TOYS, N_TOYS), 1 / N_TOYS))

    def set_stats(self, freq, trans):
        self.logf = torch.tensor(np.log(freq), dtype=torch.float32)
        self.W = torch.tensor(link_weights(freq, trans), dtype=torch.float32)

    def __call__(self, o, Y):
        m = Y >= 0
        s = o["scores"][m]; y = Y[m]
        adj = s + self.logf if self.comp == "logit" else s
        l_cls = F.cross_entropy(adj, y)
        # next toy: target is the toy at t+1 within the session
        ny = F.pad(Y, (0, 1), value=-1)[:, 1:]
        nm = ny >= 0
        l_next = F.cross_entropy(o["next_scores"][nm], ny[nm])
        # attraction between linked toys, using batch means of out (running centre if absent)
        out = o["out"][m]
        means = torch.zeros(N_TOYS, 64); present = torch.zeros(N_TOYS, dtype=torch.bool)
        for k in torch.unique(y):
            means[k] = out[y == k].mean(0); present[k] = True
        with torch.no_grad():
            upd = present & self.seen
            self.centres[upd] = self.decay * self.centres[upd] + (1 - self.decay) * means[upd].detach()
            new = present & ~self.seen
            self.centres[new] = means[new].detach(); self.seen |= present
        C = torch.where(present[:, None], means, self.centres)
        iu = torch.triu_indices(N_TOYS, N_TOYS, 1)
        w = self.W[iu[0], iu[1]]
        if (w > 0).any():
            d2 = ((C[iu[0]] - C[iu[1]]) ** 2).sum(-1)
            pair = w * d2 * (1 - torch.exp(-d2 / self.scale))
            l_att = pair[w > 0].mean()
        else:
            l_att = torch.zeros(())
        with torch.no_grad():
            lc = float(l_cls)
            self.run_cls = lc if self.run_cls is None else self.decay * self.run_cls + (1 - self.decay) * lc
            surprise = float(np.clip((lc / self.run_cls) ** 1.5, 0.5, 3.0))
        total = l_cls + surprise * self.lam2 * l_att + l_next
        return total, dict(cls=lc, att=float(l_att.detach()), next=float(l_next), surprise=surprise)
