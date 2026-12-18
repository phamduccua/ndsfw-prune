# ND-SFW: Channel Pruning During Training with Nested-Domain Stochastic Frank-Wolfe

ND-SFW prunes convolutional channels **while training**. The Frank-Wolfe linear minimization oracle (LMO)
itself decides which channels survive under a **global FLOPs budget**. Pruned channels are removed
physically during training, so the network gets smaller and faster as training goes on.

- **Variables.** For each prunable channel *c*, the pair x_c = (γ_c, β_c) of its BatchNorm. All other weights
  are trained with SGD.
- **Domain.**

  C_t = { x : supp(x) ⊆ S_t, ‖x_c‖ ≤ τ, Σ_c w_c‖x_c‖ ≤ κ·W(S_t)·τ }

  Here w_c is the marginal FLOPs of channel c. The support S_t only ever shrinks (nested domains).
- **LMO.** A fractional knapsack over S_t, ordering channels by ‖d_c‖ / w_c, where d is the momentum-averaged
  gradient.
- **Support shrinking.** Channels with the lowest LMO-selection frequency are dropped, following a cubic
  budget schedule down to `keep`.
- **Drain guarantee.** γ is held at γ₀ until T_end + L, with L = ⌈ln(τ/ε)/γ₀⌉. This guarantees that every
  channel dropped from the support reaches ‖x_c‖ ≤ ε and is then cut. The final FLOPs therefore meet the
  budget exactly.
- **Physical surgery.** At the end of every epoch, dead channels are sliced out of the producer conv, the BN,
  the consumer conv/linear, the SGD momentum and the FW buffers. This is exact: the network function is
  unchanged (see `tests/`).

## Layout
```
ndsfw/
  models.py    ResNet-56 & VGG-19 (CIFAR, module-for-module identical to Torch-Pruning -> official DepGraph
               checkpoints load as is), torchvision ResNet-50 (ImageNet); prunable units
  surgery.py   FLOPs/params cost model (exact polynomial in unit widths), channel slicing, resize-for-resume
  pruner.py    ND-SFW: global/layer LMO, support shrinking, drain, compaction, state
  optim.py     SGD / AdamW with name-keyed state that survives surgery
  convert.py   load a baseline's own starting checkpoint (state_dict, ResRep hdf5)
  data.py      CIFAR on GPU (deterministic per-step augmentation), ImageNet ImageFolder + resumable sampler
  hub.py       Hugging Face Hub sync of a run directory (Colab auto-resume)
  train.py     entry point: YAML config + CLI overrides, DDP, bf16 autocast, checkpoint/resume
configs/       table1_scratch/, table2_pretrained/: one config per protocol-matched pair
bench/         FAIRNESS.md, baselines.yaml (official code + commands), reported.yaml, parsers, latency, collect.py
scripts/       run_queue.sh (ND-SFW queue), run_baselines.sh (baseline queue), train_ddp.sh, prepare_imagenet_hf.py
bench/runners/ official-code runners (depgraph, resrep, ato, halp) + compatibility patches + shims
notebooks/     01_ndsfw, 02_depgraph, 03_resrep, 04_ato_imagenet, 05_halp_imagenet, 10_tables (Colab + HF Hub)
tests/         surgery exactness, cost model vs Torch-Pruning counter, LMO budget, resize/reload
```

## Install
```bash
pip install -r requirements.txt
python -m pytest -q tests        # CPU, ~1 min
```

## Experiments: two tables, protocol-matched pairs
Read **`bench/FAIRNESS.md`** first. In short, every baseline runs with its **official code and its own
protocol**. ND-SFW is then run **under that baseline's protocol**: same starting weights, same data pipeline,
same epochs/batch/optimizer/lr schedule, and the same MACs that the baseline actually reached, counted with the
same tool. The tables report the final-epoch accuracy, mean ± std over ≥ 3 seeds.

| config | pair (baseline) | start | protocol |
|---|---|---|---|
| `table1_scratch/ato_in_r50.yaml` | ATO (CVPR'24), official code | random init | ImageNet, 245 ep, AdamW 1e-3, wd 5e-2, mixup 0.2, LS 0.1, bs 1024 |
| `table1_scratch/c10_r56_{55,65}pct.yaml` | ATO / RLAL / REPrune (reported only) | random init | CIFAR-10, 300 ep, SGD-N 0.1 cosine |
| `table1_scratch/c10_r56_dense.yaml` | dense reference | random init | same as above |
| `table2_pretrained/depgraph_c10_r56_{2.11x,2.55x}.yaml` | DepGraph (CVPR'23), official | DepGraph `cifar10_resnet56.pth` (93.53%) | 200 ep = 2×(lr 0.01, ×0.1 @60/80), bs 128 |
| `table2_pretrained/depgraph_c100_vgg19_8.84x.yaml` | DepGraph, official | DepGraph `cifar100_vgg19.pth` | same |
| `table2_pretrained/resrep_c10_r56_2.12x.yaml` | ResRep (ICCV'21), official | ResRep's own `finish.hdf5` (93.75%) | 480 ep, bs 64, cosine 0.01, wd 1e-4, Normalize(0.5) |
| `table2_pretrained/halp_in_r50_55.yaml` | HALP (NeurIPS'22), official | HALP's `resnet50_full.pth` | ImageNet, 90 ep, bs 1024, lr 1.024 warmup 8 + cosine, LS 0.1 |
| `table2_pretrained/flopp_c10_r56_5x.yaml` | Flopp (arXiv'26, reported only) | DepGraph `cifar10_resnet56.pth` | 200 ep (Flopp's schedule unavailable) |

### Running everything from scratch
| what | Colab (A100, auto-resume via HF Hub) | GPU server |
|---|---|---|
| ND-SFW, all configs | `notebooks/01_ndsfw.ipynb` | `scripts/run_queue.sh` / `scripts/train_ddp.sh` |
| DepGraph (official) | `notebooks/02_depgraph.ipynb` | `METHOD=depgraph scripts/run_baselines.sh` |
| ResRep (official) | `notebooks/03_resrep.ipynb` | `METHOD=resrep scripts/run_baselines.sh` |
| ATO (official, ImageNet) | `notebooks/04_ato_imagenet.ipynb` | `python -m bench.runners.ato ...` |
| HALP (official, ImageNet) | `notebooks/05_halp_imagenet.ipynb` | `python -m bench.runners.halp ...` |
| Tables | `notebooks/10_tables.ipynb` | `python bench/collect.py --runs runs` |

Each `bench/runners/<method>.py` does the following:
- clones the official repository at the pinned commit;
- applies only the documented compatibility patches (`bench/runners/patches.py`; the diff is saved to
  `work/third_party/<repo>.patches.diff`);
- runs the official command of the paper's protocol, resuming after interruptions;
- parses the result into `bench/results/`, measures latency on the same GPU, and mirrors everything to the HF
  repo (`--hub_repo`).

Order matters for one pair: ResRep seed *s* must finish its base model before the ND-SFW ResRep pair with
seed *s*, which starts from that model. The notebook downloads it automatically.
Regenerate the notebooks after editing them with `python notebooks/make_notebooks.py`.

## Outputs (`runs/<config>_s<seed>/`)
- `metrics.jsonl`: one line per epoch: train loss/acc, test acc, FLOPs/params fraction, budget, support
  cost, alive / draining channels, cuts.
- `final.json`
  - `test_acc_last` is the number to report. `test_acc_best` is selected on the test set (DepGraph-style),
    so it is optimistic.
  - FLOPs/params from the internal cost model and from Torch-Pruning's `count_ops_and_params`, which is the
    counter used by DepGraph.
  - Per-unit widths.
- `final_model.pt`: the pruned network, loaded with `ndsfw.train.load_pruned(path)`.
- `ckpt/latest.pt`: full training state, saved every `ckpt_every_min` minutes and at every epoch end.

## Reproducibility
- Resuming restores the model, the pruned widths, the momentum, the FW buffers/support/frequencies, the step
  counter and the RNG.
- On CIFAR, data order and augmentation are a function of (seed, epoch, step). With `--deterministic 1`, an
  interrupted-and-resumed run gives the **bit-identical** final model as an uninterrupted one. This was
  verified locally.
- Without `--deterministic`, cuDNN autotuning makes runs differ at the noise level.

## Hyper-parameter selection (validation split, blind to test)
`configs/tuning/` holds four configs: ρ schedule `const|coupled` × τ ∈ {5, 2}, all on the DepGraph 2.11× protocol.
- They use `val_size: 5000`, i.e. 45k images for training and 5k held out from the TRAIN set.
- They use `eval_test: 0`, so the test set is never evaluated.

Run them like any config, then read `python bench/tuning_summary.py --runs runs` (or `--hub_repo …`), which
reports validation accuracy only. Apply the selected setting to **all** Table 1/2 configs, then rerun those.

**FW momentum schedule.** `--fw_rho_schedule coupled` sets
$1-\rho_t=(1-\rho_0)(\gamma_t/\gamma_0)^{2/3}$, capped at `fw_rho_max`. It also enforces the slow-decay
condition required by the convergence theorem (`ndsfw-theory/Momentum.lean`). The default `const` keeps
ρ = `fw_rho`.

## Re-running after a method change
A run with an existing name is resumed only if its checkpoint was produced with **identical settings**
(bookkeeping options excepted). Otherwise training stops with an error. Pass `--on_mismatch overwrite` to delete
the old run (locally and in the HF repo) and start fresh. This is safe to keep on across Colab restarts, since
identical runs are still resumed. `--overwrite 1` always starts fresh.

## Known limitations / deviations (please read before comparing numbers)
- **Channel removal rule (`natural_death`).** Default `never`: a channel is removed only after the support
  schedule has dropped it and it has drained, so the nested budget schedule sets the pace and the final budget
  is met exactly.
  - `before_end` is the earlier behaviour, kept for the ablation. It also removed in-support channels whose BN
    norm fell below ε before T_end.
  - From a pretrained model this made pruning run ahead of the schedule, driven by κ rather than by the budget.
    The first Colab run showed this: at epoch 17 the FLOPs fraction was 0.49 vs a schedule of 0.56, with
    `cut_drained` = 0.
- **Prunable channels are the inner channels of residual blocks.** For ResNets, the conv1→conv2 channels in
  BasicBlocks, and conv1→conv2→conv3 in Bottlenecks. For VGG, every conv. Residual-stream widths are not
  pruned, whereas DepGraph also prunes coupled residual channels.
- **The budget is defined on conv+linear MACs** (internal cost model). `target_macs` (Torch-Pruning count)
  is converted conservatively, so the final Torch-Pruning MACs are ≤ the baseline's: in a smoke test,
  59.54 M vs the target 60.17 M (−1.0%).
- **Weight decay.** The BN parameters of prunable channels are updated by FW, so they never receive weight
  decay. All other parameters follow the paired baseline's recipe. Exception: DepGraph uses wd = 0 during
  sparse learning and 5e-4 during fine-tuning, while its pairs use 5e-4 throughout.
- **Seeds of baselines.** DepGraph's `main.py` has no seed flag, so its repeated runs differ through torch's
  default RNG.
- **Training uses bf16 autocast** (Ampere+; use `--amp none` on older GPUs). Evaluation is fp32.
- **FW hyper-parameters** (τ = 5, γ₀ = 3e-3, κ = 0.5, ρ = 0.9, ε = 0.02, prune window) were tuned only on a
  short from-scratch protocol. They are not yet tuned for the pretrained / ImageNet settings.
- **The ImageNet HF preparation script is untested.** It relies on the parquet layout of `ILSVRC/imagenet-1k`
  and needs about 150 GB of local disk.

## Citation
TBD.
