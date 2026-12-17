"""Cost model (FLOPs/params as a function of unit widths) and physical channel surgery."""
import torch
import torch.nn as nn


class CostModel:
    """Conv/Linear multiply-accumulates as a polynomial in the unit widths.

    ops: list of (in_src, out_src, k, spatial) where a src is ('u', unit) or ('f', fixed_channels);
    MACs(op) = in * out * k * spatial  (k = kh*kw for convs, 1 for linear).
    """

    def __init__(self, model, units, input_size, device='cpu'):
        name_of = {m: n for n, m in model.named_modules()}
        prod = {p: u for u, (p, _, _) in enumerate(units)}
        cons = {c: u for u, (_, _, c) in enumerate(units)}
        ops, hooks = [], []

        def hook(m, inp, out):
            n = name_of[m]
            if isinstance(m, nn.Conv2d):
                if m.groups != 1:
                    assert n not in prod and n not in cons, f'grouped conv {n} cannot be part of a unit'
                    k = m.kernel_size[0] * m.kernel_size[1] // m.groups
                else:
                    k = m.kernel_size[0] * m.kernel_size[1]
                spatial = out.shape[2] * out.shape[3]
                cin, cout = m.in_channels, m.out_channels
            else:
                k, spatial, cin, cout = 1, 1, m.in_features, m.out_features
            ops.append((('u', cons[n]) if n in cons else ('f', cin),
                        ('u', prod[n]) if n in prod else ('f', cout), k, spatial))

        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                hooks.append(m.register_forward_hook(hook))
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, input_size, input_size, device=device))
        model.train(was_training)
        for h in hooks:
            h.remove()
        self.ops, self.U = ops, len(units)

    @staticmethod
    def _val(s, counts):
        return counts[s[1]] if s[0] == 'u' else s[1]

    def flops(self, counts):
        return sum(self._val(a, counts) * self._val(b, counts) * k * sp for a, b, k, sp in self.ops)

    def params(self, counts):
        return sum(self._val(a, counts) * self._val(b, counts) * k for a, b, k, sp in self.ops)

    def marginal(self, counts):
        """d FLOPs / d n_u (identical for every channel of unit u)."""
        mc = [0.0] * self.U
        for a, b, k, sp in self.ops:
            if a[0] == 'u': mc[a[1]] += self._val(b, counts) * k * sp
            if b[0] == 'u': mc[b[1]] += self._val(a, counts) * k * sp
        return mc


def _slice_param(module, attr, keep, dim, on_slice=None, prefix=''):
    old = getattr(module, attr)
    if old is None:
        return
    new = nn.Parameter(old.data.index_select(dim, keep).clone(), requires_grad=old.requires_grad)
    setattr(module, attr, new)
    if on_slice is not None:
        on_slice(f'{prefix}.{attr}', keep, dim)


@torch.no_grad()
def slice_unit(model, unit, keep, on_slice=None):
    """Keep only channels `keep` (LongTensor) of a unit. on_slice(param_name, keep, dim) lets the
    optimizer slice its per-parameter state consistently."""
    pn, bn_name, cn = unit
    prod, bn, cons = (model.get_submodule(n) for n in unit)
    keep = keep.to(bn.weight.device)
    _slice_param(prod, 'weight', keep, 0, on_slice, pn)
    _slice_param(prod, 'bias', keep, 0, on_slice, pn)
    prod.out_channels = len(keep)
    _slice_param(bn, 'weight', keep, 0, on_slice, bn_name)
    _slice_param(bn, 'bias', keep, 0, on_slice, bn_name)
    bn.running_mean = bn.running_mean.index_select(0, keep).clone()
    bn.running_var = bn.running_var.index_select(0, keep).clone()
    bn.num_features = len(keep)
    _slice_param(cons, 'weight', keep, 1, on_slice, cn)
    if isinstance(cons, nn.Conv2d):
        cons.in_channels = len(keep)
    else:
        cons.in_features = len(keep)


def resize_to_widths(model, units, widths):
    """Shape-only resize (used before load_state_dict when resuming a compacted model)."""
    for unit, w in zip(units, widths):
        bn = model.get_submodule(unit[1])
        if bn.num_features != w:
            slice_unit(model, unit, torch.arange(w, device=bn.weight.device))


def unit_widths(model, units):
    return [model.get_submodule(b).num_features for _, b, _ in units]
