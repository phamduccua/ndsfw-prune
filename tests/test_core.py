"""CPU unit tests: surgery exactness, cost model vs. Torch-Pruning counter, LMO budget, checkpoint resize.
Run: python -m pytest -q tests  (or python tests/test_core.py)"""
import math
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ndsfw.models import build_model, INPUT_SIZE           # noqa: E402
from ndsfw.optim import NamedSGD                            # noqa: E402
from ndsfw.pruner import NDSFW                              # noqa: E402
from ndsfw.surgery import CostModel, resize_to_widths, unit_widths  # noqa: E402

CASES = [('resnet56', 'cifar10'), ('vgg19', 'cifar100'), ('resnet50', 'imagenet')]


def cfg(**kw):
    d = dict(keep=0.4, budget='global', cost='flops', min_frac=0.05, fw_tau=5.0, fw_kfrac=0.5, fw_rho=0.9,
             fw_eps=0.02, freq_decay=0.999)
    d.update(kw)
    return SimpleNamespace(**d)


def _setup(arch, ds):
    torch.manual_seed(0)
    m = build_model(arch, ds, pretrained=False).eval()
    for mod in m.modules():          # non-trivial BN statistics
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5); mod.running_var.uniform_(0.5, 2)
            mod.weight.data.uniform_(0.5, 1.5); mod.bias.data.uniform_(-0.2, 0.2)
    units = m.prunable_units()
    cost = CostModel(m, units, INPUT_SIZE[ds])
    return m, units, cost


def test_surgery_exact():
    for arch, ds in CASES:
        m, units, cost = _setup(arch, ds)
        pr = NDSFW(m, units, cost, cfg(), 'cpu')
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for u, bn in enumerate(pr.bns):         # kill ~40% of channels of every unit (keep >= 2)
                dead = torch.rand(bn.num_features, generator=g) < 0.4
                dead[:2] = False
                bn.weight[dead] = 0; bn.bias[dead] = 0
                pr.alive[u] &= ~dead; pr.S[u] &= ~dead
        x = torch.randn(2, 3, INPUT_SIZE[ds], INPUT_SIZE[ds])
        with torch.no_grad():
            ref = m(x)
        opt = NamedSGD(m, set())
        assert pr.compact(m, opt.on_slice)
        with torch.no_grad():
            out = m(x)
        err = (out - ref).abs().max().item()
        assert err < 1e-4 * max(1.0, ref.abs().max().item()), (arch, err)
        assert unit_widths(m, units) == pr.cnt(pr.alive)


def test_cost_model_matches_torch_pruning():
    try:
        import torch_pruning as tp
    except ImportError:
        print('torch_pruning not installed: skipped'); return
    for arch, ds in CASES:
        m, units, cost = _setup(arch, ds)
        macs, _ = tp.utils.count_ops_and_params(m, torch.zeros(1, 3, INPUT_SIZE[ds], INPUT_SIZE[ds]))
        ours = cost.flops(unit_widths(m, units))
        assert abs(ours - macs) / macs < 0.03, (arch, ours, macs)     # tp also counts BN/ReLU/pool


def test_marginal_cost_is_exact_derivative():
    m, units, cost = _setup('resnet56', 'cifar10')
    w = unit_widths(m, units)
    mc = cost.marginal(w)
    for u in (0, 10, 26):
        w2 = list(w); w2[u] -= 1
        assert math.isclose(cost.flops(w) - cost.flops(w2), mc[u], rel_tol=1e-9)


def test_lmo_budget_and_shrink():
    m, units, cost = _setup('resnet56', 'cifar10')
    pr = NDSFW(m, units, cost, cfg(keep=0.4), 'cpu')
    pr.shrink_support(0.4)
    assert pr.cost_of(pr.cnt(pr.S)) <= 0.4 * pr.COST0 + 1e-6
    assert all(int(s.sum()) >= mn for s, mn in zip(pr.S, pr.min_ch))
    x = torch.randn(8, 3, 32, 32)
    m.train()
    torch.nn.functional.cross_entropy(m(x), torch.randint(0, 10, (8,))).backward()
    before = [bn.weight.detach().clone() for bn in pr.bns]
    pr.step(gamma=0.5, after_end=True)
    for u, bn in enumerate(pr.bns):     # out-of-support channels only shrink (s_c = 0)
        out = ~pr.S[u] & pr.alive[u]
        assert torch.allclose(bn.weight[out], 0.5 * before[u][out], atol=1e-6)


def test_resize_and_reload():
    m, units, cost = _setup('vgg19', 'cifar100')
    pr = NDSFW(m, units, cost, cfg(), 'cpu')
    with torch.no_grad():
        for u, bn in enumerate(pr.bns):
            pr.alive[u][::3] = False; bn.weight[::3] = 0; bn.bias[::3] = 0
    pr.compact(m)
    sd, widths = m.state_dict(), unit_widths(m, units)
    m2 = build_model('vgg19', 'cifar100', pretrained=False).eval()
    resize_to_widths(m2, m2.prunable_units(), widths)
    m2.load_state_dict(sd)
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(m.eval()(x), m2(x), atol=1e-5)


def test_optimizer_state_survives_surgery():
    from ndsfw.optim import NamedAdamW
    for Opt in (NamedSGD, NamedAdamW):
        m, units, cost = _setup('resnet56', 'cifar10')
        m.train()
        pr = NDSFW(m, units, cost, cfg(), 'cpu')
        excl = {f'{b}.{w}' for _, b, _ in units for w in ('weight', 'bias')}
        opt = Opt(m, excl)
        torch.nn.functional.cross_entropy(m(torch.randn(4, 3, 32, 32)), torch.tensor([0, 1, 2, 3])).backward()
        opt.step(0.01)
        with torch.no_grad():
            for u, bn in enumerate(pr.bns):
                pr.alive[u][::2] = False; bn.weight[::2] = 0; bn.bias[::2] = 0
        pr.compact(m, opt.on_slice)
        opt.refresh()
        for n, p, _ in opt.params:          # every state tensor must match its parameter's new shape
            for v in opt.state.get(n, {}).values():
                if torch.is_tensor(v):
                    assert v.shape == p.shape, (Opt.__name__, n, v.shape, p.shape)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(torch.randn(4, 3, 32, 32)), torch.tensor([0, 1, 2, 3])).backward()
        opt.step(0.01)


def test_resrep_conversion_names():
    from ndsfw.convert import _resrep_name
    assert _resrep_name('stage1.conv1.conv.weight') == 'conv1.weight'
    assert _resrep_name('stage1.conv1.bn.running_var') == 'bn1.running_var'
    assert _resrep_name('stage2.projection.conv.weight') == 'layer2.0.downsample.0.weight'
    assert _resrep_name('stage3.projection.bn.bias') == 'layer3.0.downsample.1.bias'
    assert _resrep_name('stage3.block8.conv2.bn.weight') == 'layer3.8.bn2.weight'
    assert _resrep_name('linear.bias') == 'fc.bias'
    path = os.environ.get('RESREP_HDF5')          # optional: full check against a real ResRep checkpoint
    if path and os.path.exists(path):
        from ndsfw.convert import load_init
        m = build_model('resnet56', 'cifar10')
        missing, unexpected = load_init(m, path, 'resrep_hdf5')
        assert not missing and not unexpected


def test_natural_death_modes():
    for mode, expect_cut in (('never', False), ('before_end', True)):
        m, units, cost = _setup('resnet56', 'cifar10')
        m.train()
        pr = NDSFW(m, units, cost, cfg(natural_death=mode), 'cpu')
        with torch.no_grad():                       # one in-support channel with a tiny BN norm
            pr.bns[5].weight[3] = 1e-4; pr.bns[5].bias[3] = 0.0
        torch.nn.functional.cross_entropy(m(torch.randn(4, 3, 32, 32)), torch.tensor([0, 1, 2, 3])).backward()
        pr.bns[5].weight.grad[3] = 0; pr.bns[5].bias.grad[3] = 0   # LMO gives it no mass -> it stays tiny
        pr.step(gamma=0.01, after_end=False)
        assert (not bool(pr.alive[5][3])) == expect_cut, mode
        if not expect_cut:
            assert bool(pr.S[5][3]), mode               # still in the support, untouched


def test_coupled_rho_schedule():
    from ndsfw.train import get_args, Schedules
    a = get_args(['--config', os.path.join(os.path.dirname(__file__), '..', 'configs', 'table2_pretrained',
                                           'depgraph_c10_r56_2.11x.yaml'), '--fw_rho_schedule', 'coupled'])
    S = Schedules(a, 390)
    rho = [S.rho(t) for t in range(S.total)]
    assert rho[0] == a.fw_rho and abs(rho[-1] - a.fw_rho_max) < 1e-9
    assert all(r2 >= r1 - 1e-12 for r1, r2 in zip(rho, rho[1:]))                       # non-decreasing
    assert all(rho[t + 1] * (1 - rho[t]) <= (1 - rho[t + 1]) + 1e-15 for t in range(S.total - 1))  # theorem
    a2 = get_args(['--config', os.path.join(os.path.dirname(__file__), '..', 'configs', 'table2_pretrained',
                                            'depgraph_c10_r56_2.11x.yaml')])
    assert Schedules(a2, 390).rho(1000) == a2.fw_rho                                    # const = old behaviour


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
