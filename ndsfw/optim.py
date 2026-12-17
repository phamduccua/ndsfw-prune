"""Optimisers for the non-Frank-Wolfe parameters, with state keyed by parameter *name* so that it survives
physical channel surgery (parameters are re-created; their state tensors are sliced alongside).

NamedSGD   : torch.optim.SGD semantics (dampening 0, optional Nesterov, L2 weight decay added to the gradient).
NamedAdamW : torch.optim.AdamW semantics (decoupled weight decay, bias correction, amsgrad=False).
"""
import torch
import torch.nn as nn


class _Named:
    def __init__(self, model, exclude, weight_decay, bn_weight_decay):
        self.model, self.exclude = model, set(exclude)
        self.wd, self.bn_wd = weight_decay, bn_weight_decay
        self.state = {}          # name -> dict of tensors
        self.refresh()

    def refresh(self):
        """Re-collect parameters (call after surgery)."""
        bn_names = {n for n, m in self.model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)}
        self.params = []
        for n, p in self.model.named_parameters():
            if n in self.exclude or not p.requires_grad:
                continue
            owner = n.rsplit('.', 1)[0]
            self.params.append((n, p, self.bn_wd if owner in bn_names else self.wd))

    def zero_grad(self):
        for p in self.model.parameters():
            p.grad = None

    def on_slice(self, name, keep, dim):
        st = self.state.get(name)
        if st is None:
            return
        for k, v in st.items():
            if torch.is_tensor(v) and v.dim() > dim:
                st[k] = v.index_select(dim, keep.to(v.device)).clone()

    def state_dict(self):
        return {'state': self.state}

    def load_state_dict(self, sd, device):
        self.state = {n: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in st.items()}
                      for n, st in sd['state'].items()}


class NamedSGD(_Named):
    def __init__(self, model, exclude=(), weight_decay=5e-4, momentum=0.9, nesterov=False, bn_weight_decay=0.0):
        self.m, self.nesterov = momentum, nesterov
        super().__init__(model, exclude, weight_decay, bn_weight_decay)

    @torch.no_grad()
    def step(self, lr):
        for n, p, wd in self.params:
            if p.grad is None:
                continue
            d = p.grad.add(p, alpha=wd) if wd else p.grad.clone()
            if self.m == 0:
                p.sub_(d, alpha=lr); continue
            st = self.state.setdefault(n, {})
            b = st.get('buf')
            if b is None:
                b = st['buf'] = d.clone()
            else:
                b.mul_(self.m).add_(d)
            p.sub_(d.add(b, alpha=self.m) if self.nesterov else b, alpha=lr)


class NamedAdamW(_Named):
    def __init__(self, model, exclude=(), weight_decay=1e-2, betas=(0.9, 0.999), eps=1e-8, bn_weight_decay=None):
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        super().__init__(model, exclude, weight_decay, weight_decay if bn_weight_decay is None else bn_weight_decay)

    @torch.no_grad()
    def step(self, lr):
        for n, p, wd in self.params:
            if p.grad is None:
                continue
            st = self.state.setdefault(n, {})
            if 'exp_avg' not in st:
                st['step'] = 0
                st['exp_avg'] = torch.zeros_like(p)
                st['exp_avg_sq'] = torch.zeros_like(p)
            st['step'] += 1
            g = p.grad
            if wd:
                p.mul_(1 - lr * wd)
            st['exp_avg'].mul_(self.b1).add_(g, alpha=1 - self.b1)
            st['exp_avg_sq'].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            bc1 = 1 - self.b1 ** st['step']
            bc2 = 1 - self.b2 ** st['step']
            denom = (st['exp_avg_sq'] / bc2).sqrt_().add_(self.eps)
            p.addcdiv_(st['exp_avg'], denom, value=-lr / bc1)


def build_optimizer(a, model, exclude):
    if a.optimizer == 'sgd':
        return NamedSGD(model, exclude, a.weight_decay, a.momentum, bool(a.nesterov), a.bn_weight_decay)
    if a.optimizer == 'adamw':
        return NamedAdamW(model, exclude, a.weight_decay, (a.adam_beta1, a.adam_beta2), 1e-8, a.bn_weight_decay)
    raise ValueError(a.optimizer)
