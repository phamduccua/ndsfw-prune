"""Nested-Domain Stochastic Frank-Wolfe (ND-SFW) channel pruner.

Variables: for every prunable channel c, x_c = (gamma_c, beta_c) of the unit's BatchNorm. All other weights
are trained by SGD (hybrid scheme).

Domain at step t
  global budget: C_t = {x : supp(x) ⊆ S_t, ||x_c|| <= tau, sum_c w_c ||x_c|| <= kfrac * W(S_t) * tau}
                 w_c = marginal FLOPs of channel c (cost='flops') or 1 (cost='count'), W(S) = sum_{c∈S} w_c
  layer budget : per unit u, C_t^u = {x : supp ⊆ S_t^u, ||x_c|| <= tau, sum_c ||x_c|| <= ceil(kfrac |S_t^u|) tau}
LMO (global) : fractional knapsack over S_t ordered by ||d_c|| / w_c (d = momentum-averaged gradient);
               s_c = -a_c d_c / ||d_c||, a_c ∈ [0, tau].
Update       : x <- (1 - gamma_t) x + gamma_t s.
Support      : S_{t+1} ⊆ S_t; every `shrink_every` steps the channels with the lowest LMO-selection frequency
               (EMA of a_c / tau) are dropped until cost(S_t) <= B_t (cubic schedule from 1 to `keep`).
Drain        : channels outside S_t receive s_c = 0, so ||x_c|| decays as (1-gamma)^n; gamma is held at gamma0
               until T_end + L with L = ceil(ln(tau/eps)/gamma0), which guarantees every channel dropped from
               the support reaches ||x_c|| <= eps (then it is removed: x_c := 0, channel cut).
Removal      : with natural_death='never' (default) a channel is removed ONLY after it has been dropped from the
               support and drained (||x_c|| <= eps), so the pace of pruning is set by the nested budget schedule and
               the final cost equals cost(S) <= budget exactly. natural_death='before_end' (v6 behaviour, kept for the
               ablation) also removes in-support channels whose norm falls below eps before T_end.
"""
import math
import numpy as np
import torch

from .surgery import slice_unit


class NDSFW:
    def __init__(self, model, units, cost, cfg, device):
        self.units, self.cost, self.cfg, self.dev = units, cost, cfg, device
        self.bns = [model.get_submodule(b) for _, b, _ in units]
        self.C0 = [bn.num_features for bn in self.bns]
        self.U = len(units)
        self.alive = [torch.ones(c, dtype=torch.bool, device=device) for c in self.C0]
        self.S = [a.clone() for a in self.alive]
        self.freq = [torch.full((c,), 0.5, device=device) for c in self.C0]
        self.mg = [torch.zeros(c, device=device) for c in self.C0]
        self.mb = [torch.zeros(c, device=device) for c in self.C0]
        self.min_ch = [max(2, math.ceil(cfg.min_frac * c)) for c in self.C0]
        self.stats = dict(cut_natural=0, cut_drained=0, blocked_by_min=0, max_norm=0.0)
        self.F0 = cost.flops(self.C0)
        self.COST0 = self.cost_of(self.C0)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def cnt(masks):
        return [int(m.sum()) for m in masks]

    def cost_of(self, counts):
        return self.cost.flops(counts) if self.cfg.cost == 'flops' else float(sum(counts))

    def marginal(self, counts):
        return self.cost.marginal(counts) if self.cfg.cost == 'flops' else [1.0] * self.U

    # ------------------------------------------------------------------ support shrinking
    @torch.no_grad()
    def shrink_support(self, r):
        if self.cfg.budget == 'layer':
            for u in range(self.U):
                n_drop = int(self.S[u].sum()) - max(self.min_ch[u], math.ceil(r * self.C0[u]))
                if n_drop > 0:
                    idx = self.freq[u].masked_fill(~self.S[u], float('inf')).topk(n_drop, largest=False).indices
                    self.S[u][idx] = False
            return
        self._drop_to_budget(r)

    def _drop_to_budget(self, r):
        """Remove lowest-frequency channels from S until cost(S) <= r * COST0 (respecting min widths)."""
        target = r * self.COST0
        offs = np.cumsum([0] + [len(f) for f in self.freq])
        while True:
            counts = self.cnt(self.S)
            cur = self.cost_of(counts)
            if cur <= target:
                break
            chunk = max(1, int(sum(counts) * (cur - target) / cur * 0.2))
            cand = torch.cat([self.freq[u].masked_fill(~self.S[u] | (counts[u] <= self.min_ch[u]), float('inf'))
                              for u in range(self.U)])
            n_cand = int((~torch.isinf(cand)).sum())
            if n_cand == 0:
                break
            idx = cand.topk(min(chunk, n_cand), largest=False).indices.tolist()
            for g in idx:
                u = int(np.searchsorted(offs, g, side='right') - 1)
                if int(self.S[u].sum()) > self.min_ch[u]:
                    self.S[u][g - offs[u]] = False

    # ------------------------------------------------------------------ Frank-Wolfe step
    @torch.no_grad()
    def step(self, gamma, after_end, rho=None):
        cfg = self.cfg
        rho = cfg.fw_rho if rho is None else rho           # momentum of the gradient estimator (may vary)
        norms = []
        for u, bn in enumerate(self.bns):
            if bn.weight.grad is None:
                norms.append(torch.zeros_like(self.mg[u])); continue
            self.mg[u].mul_(rho).add_(bn.weight.grad, alpha=1 - rho)
            self.mb[u].mul_(rho).add_(bn.bias.grad, alpha=1 - rho)
            norms.append(torch.sqrt(self.mg[u] ** 2 + self.mb[u] ** 2))

        if cfg.budget == 'layer':
            amps = []
            for u in range(self.U):
                a = torch.zeros_like(norms[u])
                k = max(1, math.ceil(cfg.fw_kfrac * int(self.S[u].sum())))
                a[norms[u].masked_fill(~self.S[u], -1.0).topk(k).indices] = cfg.fw_tau
                a[~self.S[u]] = 0
                amps.append(a)
        else:
            mc = self.marginal(self.cnt(self.alive))
            mbar = sum(mc) / self.U
            w = torch.cat([torch.full_like(norms[u], mc[u] / mbar) for u in range(self.U)])
            n = torch.cat(norms)
            Sm = torch.cat(self.S)
            order = torch.argsort((n / w).masked_fill(~Sm, -1.0), descending=True)[:int(Sm.sum())]
            budget = cfg.fw_kfrac * float(w[Sm].sum())
            cw = torch.cumsum(w[order], 0)
            full = cw <= budget
            amp = torch.zeros_like(n)
            amp[order[full]] = cfg.fw_tau
            j = int(full.sum())
            if j < len(order):
                prev = float(cw[j - 1]) if j > 0 else 0.0
                amp[order[j]] = cfg.fw_tau * max(0.0, budget - prev) / float(w[order[j]])
            amps = list(torch.split(amp, [len(x) for x in norms]))

        for u, bn in enumerate(self.bns):
            a = amps[u]
            self.freq[u].mul_(cfg.freq_decay).add_(a / cfg.fw_tau, alpha=1 - cfg.freq_decay)
            scale = -a / norms[u].clamp_min(1e-12)
            bn.weight.mul_(1 - gamma).add_(scale * self.mg[u], alpha=gamma)
            bn.bias.mul_(1 - gamma).add_(scale * self.mb[u], alpha=gamma)
            gn = torch.sqrt(bn.weight ** 2 + bn.bias ** 2)
            self.stats['max_norm'] = max(self.stats['max_norm'], float(gn.max()))
            dead = self.alive[u] & (gn <= cfg.fw_eps)
            if getattr(cfg, 'natural_death', 'never') == 'never' or after_end:
                dead &= ~self.S[u]          # only drained (out-of-support) channels are removed
            room = int(self.alive[u].sum()) - self.min_ch[u]
            nd = int(dead.sum())
            if nd > room:                   # never shrink a unit below its minimum width
                self.stats['blocked_by_min'] += nd - max(room, 0)
                dead[dead.nonzero().flatten()[max(room, 0):]] = False
            if bool(dead.any()):
                self.stats['cut_natural'] += int((dead & self.S[u]).sum())
                self.stats['cut_drained'] += int((dead & ~self.S[u]).sum())
                self.alive[u] &= ~dead
                self.S[u] &= ~dead
                bn.weight[dead] = 0
                bn.bias[dead] = 0

    # ------------------------------------------------------------------ physical shrinking
    @torch.no_grad()
    def compact(self, model, on_slice=None):
        changed = False
        for u, unit in enumerate(self.units):
            if bool(self.alive[u].all()):
                continue
            changed = True
            keep = self.alive[u].nonzero().flatten()
            slice_unit(model, unit, keep, on_slice)
            self.alive[u] = self.alive[u][keep]
            self.S[u] = self.S[u][keep]
            self.freq[u] = self.freq[u][keep]
            self.mg[u] = self.mg[u][keep].clone()
            self.mb[u] = self.mb[u][keep].clone()
        if changed:
            self.bns = [model.get_submodule(b) for _, b, _ in self.units]
        return changed

    def rebind(self, model):
        self.bns = [model.get_submodule(b) for _, b, _ in self.units]

    # ------------------------------------------------------------------ reporting / state
    def summary(self):
        ca = self.cnt(self.alive)
        return dict(flops_frac=self.cost.flops(ca) / self.F0,
                    params_frac=self.cost.params(ca) / self.cost.params(self.C0),
                    support_cost_frac=self.cost_of(self.cnt(self.S)) / self.COST0,
                    alive=sum(ca), draining=sum(ca) - sum(int((x & s).sum()) for x, s in zip(self.alive, self.S)),
                    **self.stats)

    def state_dict(self):
        return dict(alive=self.alive, S=self.S, freq=self.freq, mg=self.mg, mb=self.mb,
                    C0=self.C0, stats=self.stats)

    def load_state_dict(self, sd):
        mv = lambda xs: [x.to(self.dev) for x in xs]
        self.alive, self.S, self.freq = mv(sd['alive']), mv(sd['S']), mv(sd['freq'])
        self.mg, self.mb = mv(sd['mg']), mv(sd['mb'])
        self.stats = dict(sd['stats'])
        assert list(sd['C0']) == self.C0
