# Fair-comparison protocol

Two tables, two different questions:

| | Table 1: pruning *during training from scratch* | Table 2: pruning *from a pretrained model* |
|---|---|---|
| question | same total training budget, no dense pretraining: who is better? | same starting weights: is the FW/LMO selection better? |
| baselines | ATO (official code, ImageNet); reported: ATO-CIFAR, RLAL, REPrune, OTOv2 | DepGraph, ResRep, HALP (official code); reported: Flopp |
| configs | `configs/table1_scratch/` | `configs/table2_pretrained/` |

## Rule 1: protocol-matched pairs (baselines are never modified)
Every baseline is run with its **official code and its own published protocol** (`bench/baselines.yaml`).
Only environment patches that do not change the algorithm are allowed, and each one is logged.
ND-SFW is then run **under the baseline's protocol**, not the other way round. Concretely, for each pair:

1. **Same starting weights.** The baseline's own checkpoint is used: DepGraph's `cifar10_resnet56.pth`,
   ResRep's `finish.hdf5` (via `ndsfw/convert.py`, conversion verified to give the same 93.75%), and HALP's
   `resnet50_full.pth`. For Table 1 both runs start from random init.
2. **Same data pipeline.** Same augmentation, same normalisation (`data_norm`), same train/test split, and
   drop-last batches.
3. **Same training budget and recipe for the shared weights.** Same total epochs, global batch, optimizer,
   lr schedule, weight decay, label smoothing and mixup.
4. **Same target.** ND-SFW is given the MACs that the baseline actually reached (`target_macs`), counted with
   the same tool (Torch-Pruning `count_ops_and_params`, the counter used by DepGraph).
5. **Same metric.** `test_acc_last`, the accuracy of the final model. Never the best epoch selected on the test
   set. Best-epoch numbers are kept only as a secondary column, flagged.
6. **Seeds.** At least 3 seeds per row, reported as mean ± std. A baseline and its ND-SFW pair use the same
   seed list.
7. **Cost.** GPU-hours on the same GPU model, reported together with the GPU name. For pretrained rows, the
   dense pretraining cost is shown separately (it is not paid by Table 1 methods).
8. **Latency.** Batch-1 and batch-64 latency of every final model, measured on the same GPU with the same
   script (`bench/latency.py`).

## Rule 2: reported numbers
Methods without runnable code (Flopp, RLAL, REPrune, OTOv2), and ATO on CIFAR (no CIFAR code), enter the
tables **only as reported numbers**.
- They are marked `reported`, with the paper table they come from.
- Any known protocol mismatch is listed in `bench/reported.yaml` and printed as a footnote.
- `verified: false` until the number has been checked against the paper PDF by a human.

## Rule 3: what is NOT matched (and therefore disclosed)
- **Pruning scope.** ND-SFW prunes only the internal channels of residual blocks. DepGraph, HALP, ATO and Flopp
  can also prune coupled residual channels; ResRep has the same scope as ours. At equal MACs, our scope is a
  restriction, not an advantage.
- **Budget type.** HALP's budget is latency on a TitanV LUT. The pair matches MACs and reports measured latency.
- **Algorithm-internal hyper-parameters.** Each method keeps its own (FW τ, γ₀, κ, prune window for ours).
  They are tuned on a held-out split (`--val_size 5000`), never on the test set.

## Rule 4: findings about the official code that affect reproduction (must be reported)
- **ATO.** The public repository (commit f0ebc5b) does not run as released.
  - Four modules imported by the code are missing: `imgnet_models/imgnet_utils.py`, `mobilentv2.py`,
    `mobilenetv3.py` and `sampler.py`. For ResNet-50 they are either trivially re-created (torch.hub's
    `load_state_dict_from_url`) or never used (placeholders).
  - The code saves its state only at the end of training. We add a per-epoch save/restore.
  - There is no CIFAR code.
- **HALP.**
  - Requires NVIDIA APEX + torch 1.4, which cannot run on Ampere GPUs. We replace it with native AMP/DDP.
  - The official `step()` zeroes gradients at every micro-batch, so `optimizer_batch_size` larger than
    GPUs × batch silently drops gradients instead of accumulating them. We therefore always use a real global
    batch of 1024 (`batch_size = 1024 / n_gpus`).
- **DepGraph.** `reproduce/readme.md` omits `--finetune`, but the official logs fine-tune. `main.py` has no seed.
- **ResRep.** One torch-compatibility fix (`view` → `reshape`).
