"""Compatibility / engineering patches applied to the OFFICIAL baseline repos (after checkout at the pinned
commit). Rules: no change to the algorithm, its hyper-parameters or its evaluation. Every patch is idempotent,
asserts that the original text is present, carries a `[bench patch]` comment, and the full diff is saved next to
the checkout (<work>/third_party/<repo>.patches.diff) and must be reported in the paper.

Torch-Pruning : (Windows only) persistent DataLoader workers (spawn MemoryError); nothing on Linux.
ResRep        : `.view(-1)` -> `.reshape(-1)` in the accuracy helper (torch>=1.13 raises on non-contiguous view).
AutoTrainOnce : (a) two modules imported by the official code are MISSING from the repository:
                imgnet_models/imgnet_utils.py (only provides torchvision's old `load_state_dict_from_url`, re-exported
                from torch.hub) and imgnet_models/mobilentv2.py (MobileNet only; empty stub, unused for ResNet-50) and
                imgnet_models/mobilenetv3.py (Hswish/Hsigmoid, only used in isinstance checks; placeholder classes) and
                imgnet_models/sampler.py (imported, never used; placeholder raising if used);
                (b) per-epoch save/restore of the full training state (the official code saves only at the end, has
                an unused --resume flag) -> needed to survive Colab/server interruptions in a 245-epoch run.
HALP          : NVIDIA APEX (amp O1 + apex DDP) replaced by native torch.cuda.amp autocast/GradScaler and torch DDP
                (APEX's amp no longer builds against torch 2.x; torch 1.4 cannot run on Ampere GPUs), the data
                prefetcher keeps fp32 inputs (autocast casts inside the network), per-epoch resume, and HALP's
                stand-alone profile.py is renamed halp_profile.py (it shadows the stdlib `profile` module that
                torch 2.x imports via cProfile; nothing imports it).
Shared shims (PYTHONPATH, bench/runners/shims): empty `imp` module (Python 3.12), numpy aliases np.int/float/bool.
"""
import os
import re

TAG = '[bench patch]'


def _edit(path, pairs, marker=None):
    s = open(path, encoding='utf-8').read()
    if marker and marker in s:
        return False                       # already applied
    for old, new in pairs:
        if isinstance(old, re.Pattern):
            s2, n = old.subn(new, s, count=1)
            assert n == 1, f'{path}: pattern not found: {old.pattern[:80]}'
            s = s2
        else:
            assert s.count(old) >= 1, f'{path}: text not found: {old[:80]!r}'
            s = s.replace(old, new)
    open(path, 'w', encoding='utf-8').write(s)
    return True


# ----------------------------------------------------------------------------- Torch-Pruning (DepGraph)
def torch_pruning(root):
    if os.name != 'nt':
        return
    _edit(os.path.join(root, 'reproduce', 'main.py'), [
        ("""        num_workers=4,
        drop_last=True,
        shuffle=True,
    )""", """        num_workers=4,
        drop_last=True,
        shuffle=True,
        persistent_workers=True,  # [bench patch] Windows spawn: MemoryError when re-spawning workers each epoch
    )"""),
        ("val_dst, batch_size=args.batch_size, num_workers=4\n",
         "val_dst, batch_size=args.batch_size, num_workers=4, persistent_workers=True  # [bench patch]\n"),
    ], marker=TAG)


# ----------------------------------------------------------------------------- ResRep
def resrep(root):
    _edit(os.path.join(root, 'utils', 'misc.py'), [
        ("is_correct_i = is_correct[:i].view(-1).float().sum(0, keepdim=True)",
         "is_correct_i = is_correct[:i].reshape(-1).float().sum(0, keepdim=True)  # [bench patch] torch>=1.13"),
    ], marker=TAG)


# ----------------------------------------------------------------------------- AutoTrainOnce (ATO)
ATO_RESUME_LOAD = '''
    # [bench patch] per-epoch resume (engineering only; the official code saves once at the end)
    def _sch_state(s):
        d = {k: v for k, v in s.__dict__.items() if k not in ('optimizer', 'after_scheduler')}
        if getattr(s, 'after_scheduler', None) is not None:
            d['__after'] = s.after_scheduler.state_dict()
        return d

    def _sch_load(s, d):
        d = dict(d)
        after = d.pop('__after', None)
        s.__dict__.update(d)
        if after is not None:
            s.after_scheduler.load_state_dict(after)

    import numpy as _np
    _rs_path = args.resume or './checkpoint/bench_resume.pth'
    if os.path.exists(_rs_path):
        _rs = torch.load(_rs_path, map_location='cpu', weights_only=False)
        (model.module if hasattr(model, 'module') else model).load_state_dict(_rs['model'])
        optimizer.load_state_dict(_rs['optimizer'])
        _sch_load(scheduler, _rs['scheduler'])
        if args.stage == 'train-gate':
            hyper_net.load_state_dict(_rs['hyper_net'])
            optimizer_hyper.load_state_dict(_rs['optimizer_hyper'])
            scheduler_hyper.load_state_dict(_rs['scheduler_hyper'])
            cur_maskVec = _rs['cur_maskVec']
        args.start_epoch, best_acc1, acc1 = _rs['epoch'], _rs['best_acc1'], _rs['acc1']
        torch.set_rng_state(_rs['rng_cpu'])
        torch.cuda.set_rng_state_all(_rs['rng_cuda'])
        _np.random.set_state(_rs['rng_np'])
        random.setstate(_rs['rng_py'])
        print('[bench patch] resumed from %s at epoch %d' % (_rs_path, args.start_epoch), flush=True)
    for epoch in range(args.start_epoch, args.epochs):'''

ATO_RESUME_SAVE = '''        else:
            acc1 = validate(val_loader, model, criterion, args)

        # [bench patch] save the full training state at the end of every epoch
        _rs = dict(model=(model.module if hasattr(model, 'module') else model).state_dict(),
                   optimizer=optimizer.state_dict(), scheduler=_sch_state(scheduler),
                   epoch=epoch + 1, best_acc1=best_acc1, acc1=acc1,
                   rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
                   rng_np=_np.random.get_state(), rng_py=random.getstate())
        if args.stage == 'train-gate':
            _rs.update(hyper_net=hyper_net.state_dict(), optimizer_hyper=optimizer_hyper.state_dict(),
                       scheduler_hyper=scheduler_hyper.state_dict(), cur_maskVec=cur_maskVec)
        os.makedirs(os.path.dirname(os.path.abspath(_rs_path)), exist_ok=True)
        torch.save(_rs, _rs_path + '.tmp')
        os.replace(_rs_path + '.tmp', _rs_path)

############################'''


def _new_file(root, rel, text):
    import subprocess
    with open(os.path.join(root, rel), 'w', encoding='utf-8') as f:
        f.write(text)
    subprocess.run(['git', 'add', '--intent-to-add', rel], cwd=root, check=True)   # so it shows in the diff


def ato(root):
    _new_file(root, os.path.join('imgnet_models', 'imgnet_utils.py'),
              '# [bench patch] missing from the official repository; torchvision\'s former utils.load_state_dict_from_url\n'
              'from torch.hub import load_state_dict_from_url  # noqa: F401\n')
    _new_file(root, os.path.join('imgnet_models', 'mobilentv2.py'),
              '# [bench patch] missing from the official repository (imported by imgnet_models/__init__.py);\n'
              '# only MobileNet experiments would need it -- not used for ResNet-50.\n')
    _new_file(root, os.path.join('imgnet_models', 'mobilenetv3.py'),
              '# [bench patch] missing from the official repository; utils.py only uses these classes in isinstance()\n'
              '# checks of the MobileNetV3 FLOPs counter -> placeholder classes (never instantiated for ResNet-50).\n'
              'import torch.nn as nn\n\n\nclass Hswish(nn.Module):\n    pass\n\n\nclass Hsigmoid(nn.Module):\n    pass\n')
    _new_file(root, os.path.join('imgnet_models', 'sampler.py'),
              '# [bench patch] missing from the official repository; train.py imports ImbalancedAccuracySampler but\n'
              '# never uses it -> placeholder that fails loudly if it were ever used.\n'
              'class ImbalancedAccuracySampler:\n'
              '    def __init__(self, *a, **k):\n'
              '        raise NotImplementedError("ImbalancedAccuracySampler is not part of the released ATO code")\n')
    _edit(os.path.join(root, 'main.py'), [
        ("\n    for epoch in range(args.start_epoch, args.epochs):", ATO_RESUME_LOAD),
        ("""        else:
            acc1 = validate(val_loader, model, criterion, args)

############################""", ATO_RESUME_SAVE),
    ], marker=TAG)


# ----------------------------------------------------------------------------- HALP
APEX_BLOCK = re.compile(r'try:\n    from apex\.parallel import DistributedDataParallel as DDP\n'
                        r'    from apex\.fp16_utils import \*\n    from apex import amp\nexcept ImportError:\n'
                        r'    raise ImportError\((?:.|\n)*?\)\n')
NATIVE = ('from torch.nn.parallel import DistributedDataParallel as DDP  '
          '# [bench patch] native DDP/AMP instead of NVIDIA APEX\n')

HALP_RESUME_LOAD = '''    total_iter = exp_cfg.epochs * len(train_loader.dataloader)
    # [bench patch] native AMP scaler (replaces apex amp) + per-epoch resume via $BENCH_RESUME
    scaler = torch.cuda.amp.GradScaler(enabled=bool(exp_cfg.amp))
    start_epoch = 0
    _rp = os.environ.get('BENCH_RESUME')
    if _rp and os.path.exists(_rp):
        _st = torch.load(_rp, map_location='cpu', weights_only=False)  # own file (numpy scalars inside)
        if pruner is not None and _st['global_iter'] < pruner._prune_end:
            logger.info('[bench patch] resume state lies inside the pruning phase -> starting from scratch')
        else:
            model.module.load_state_dict(_st['state_dict'])
            optimizer.load_state_dict(_st['optimizer'])
            scaler.load_state_dict(_st['scaler'])
            start_epoch, global_iter = _st['epoch'], _st['global_iter']
            best_prec1, best_prec5 = _st['best_prec1'], _st['best_prec5']
            if pruner is not None:
                import pickle as _pkl
                with open(os.path.join(os.environ['OUTPUT_PATH'], 'group_mask.pkl'), 'rb') as _f:
                    pruner._group_mask = {k: v.cuda() for k, v in _pkl.load(_f).items()}
            logger.info('[bench patch] resumed at epoch {} (global_iter {})'.format(start_epoch, global_iter))
    for epoch_id in range(start_epoch, exp_cfg.epochs):'''

HALP_RESUME_SAVE = '''            if is_best:
                save_path = os.path.join(os.environ["OUTPUT_PATH"], "best_net.pth")
                torch.save(model.state_dict(), save_path)
        _rp = os.environ.get('BENCH_RESUME')  # [bench patch] per-epoch full training state
        if _rp and is_main:
            torch.save({'state_dict': model.module.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scaler': scaler.state_dict(), 'epoch': epoch_id + 1, 'global_iter': global_iter,
                        'best_prec1': float(best_prec1), 'best_prec5': float(best_prec5)}, _rp + '.tmp')
            os.replace(_rp + '.tmp', _rp)
'''


def halp(root):
    p = lambda *a: os.path.join(root, *a)
    _edit(p('main.py'), [
        (APEX_BLOCK, NATIVE),
        ("model = DDP(model, delay_allreduce=True)",
         "model = DDP(model, device_ids=[torch.cuda.current_device()])  # [bench patch] torch DDP"),
        ("fp16=(exp_cfg.fp16 or exp_cfg.amp),", "fp16=exp_cfg.fp16,  # [bench patch] fp32 input, autocast inside"),
    ], marker=TAG)
    if os.path.exists(p('profile.py')):     # [bench patch] standalone script that shadows the stdlib `profile`
        import subprocess                    # imported by cProfile <- torch._dynamo (torch>=2): rename it
        if os.path.exists(p('halp_profile.py')):
            os.remove(p('halp_profile.py'))
        subprocess.run(['git', 'mv', 'profile.py', 'halp_profile.py'], cwd=root, check=True)
    _edit(p('train', 'optimizer.py'), [
        (APEX_BLOCK, NATIVE),
        ("""    if exp_cfg.amp:
        amp.register_float_function(torch, "batch_norm")
        model, optimizer = amp.initialize(
            model, optimizer,
            opt_level=exp_cfg.opt_level,
            loss_scale="dynamic" if exp_cfg.dynamic_loss_scale else exp_cfg.static_loss_scale
        )
""", """    # [bench patch] apex amp.initialize removed: torch.cuda.amp autocast + GradScaler in train/training.py
    # (autocast keeps batch_norm in fp32, as amp.register_float_function did; dynamic loss scaling as before)
"""),
    ], marker=TAG)
    _edit(p('train', 'training.py'), [
        (APEX_BLOCK, NATIVE),
        ("""    total_iter = exp_cfg.epochs * len(train_loader.dataloader)
    for epoch_id in range(exp_cfg.epochs):""", HALP_RESUME_LOAD),
        ("""            model, criterion, optimizer, exp_cfg.fp16, use_amp=exp_cfg.amp, pruner=pruner
        )""", """            model, criterion, optimizer, exp_cfg.fp16, use_amp=exp_cfg.amp, pruner=pruner, scaler=scaler
        )"""),
        ("""            if is_best:
                save_path = os.path.join(os.environ["OUTPUT_PATH"], "best_net.pth")
                torch.save(model.state_dict(), save_path)
""", HALP_RESUME_SAVE),
        ("def get_train_step(model, criterion, optimizer, fp16, use_amp, pruner=None):",
         "def get_train_step(model, criterion, optimizer, fp16, use_amp, pruner=None, scaler=None):"),
        ("""        output = model(input_var)
        loss = criterion(output, target_var)

        if torch.isnan(loss):""", """        with torch.cuda.amp.autocast(enabled=bool(use_amp)):  # [bench patch] native AMP (was apex O1)
            output = model(input_var)
            loss = criterion(output, target_var)

        if torch.isnan(loss):"""),
        ("""        elif use_amp:
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()""", """        elif use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # [bench patch] grads unscaled, as on exit of apex's scale_loss"""),
        ("""        if has_nan:
            logger.warning("NAN in grad, skipping the batch and update")""", """        if has_nan:
            if use_amp:
                scaler.update()  # [bench patch] lower the loss scale, as apex does on overflow
            logger.warning("NAN in grad, skipping the batch and update")"""),
        ("""        if optimizer_step:
            optimizer.step()
""", """        if optimizer_step:
            if use_amp:
                scaler.step(optimizer)  # [bench patch] skips the step on inf grads (apex behaviour)
            else:
                optimizer.step()
        if use_amp:
            scaler.update()
"""),
    ], marker=TAG)


PATCHES = {'Torch-Pruning': torch_pruning, 'ResRep': resrep, 'AutoTrainOnce': ato, 'HALP': halp}
