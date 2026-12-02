"""
Train the equivariant cell-reconstruction model on the Xenium H5.
Pure-PyTorch; runs on CUDA / XPU / CPU, single-GPU or multi-GPU (DDP).

Single GPU:
    python train.py --n_cells 4000 --epochs 50 --batch_size 8

Multi-GPU (one node, 4 GPUs) on the cluster:
    torchrun --standalone --nproc_per_node=4 train.py \
        --n_cells 91921 --epochs 80 --batch_size 8

Multi-node:
    torchrun --nnodes=$N --node_rank=$R --master_addr=$A --master_port=29500 \
        --nproc_per_node=4 train.py ...

Intel XPU: add --device xpu (needs IPEX + oneCCL: `import intel_extension_for_pytorch`,
`oneccl_bindings_for_pytorch`); backend auto-selects to 'ccl'.
"""

import os, csv, time, math, random, argparse, functools
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

# Optional Intel XPU bindings (no-op if absent). Import SEPARATELY: a failure of one
# (e.g. IPEX absent in newer Aurora frameworks) must NOT skip oneCCL, which is what
# registers the 'ccl' distributed backend.
try:
    import intel_extension_for_pytorch  # noqa: F401
except Exception:
    pass
try:
    import oneccl_bindings_for_pytorch  # noqa: F401  (registers the 'ccl' backend)
except Exception:
    pass

from dataloader import XeniumH5Dataset, collate, pad_collate
from model import CellReconModel

DEFAULT_H5 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "HuBrain-sample3-dp1006-RC_VMSC21810_region_R1_dataset_fixedCrop_7_28_28_center.h5")


# ── distributed setup ─────────────────────────────────────────────────────────
def _xpu_backend():
    """Working XPU distributed backend: native 'xccl' (torch>=2.6) if available, else oneCCL 'ccl'."""
    for b in ("xccl", "ccl"):
        try:
            if dist.is_backend_available(b):
                return b
        except Exception:
            pass
    return "ccl"


def pick_device_backend(requested, local_rank, backend_override="auto"):
    """Return (device_str, dist_backend); honor --device / --backend or auto-detect."""
    if requested == "cpu":
        dev, bk = "cpu", "gloo"
    elif requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        dev, bk = f"cuda:{local_rank}", "nccl"
    elif requested == "xpu" or (requested == "auto" and hasattr(torch, "xpu") and torch.xpu.is_available()):
        dev, bk = f"xpu:{local_rank}", _xpu_backend()
    else:
        dev, bk = "cpu", "gloo"
    if backend_override and backend_override != "auto":
        bk = backend_override
    return dev, bk


def _n_nodes():
    """Number of distinct nodes in the PBS allocation (for deriving world size)."""
    nf = os.environ.get("PBS_NODEFILE")
    if nf and os.path.exists(nf):
        try:
            with open(nf) as f:
                return max(1, len({ln.strip() for ln in f if ln.strip()}))
        except Exception:
            pass
    return 1


def _launcher_env():
    """Detect (rank, world, local_rank) from the launcher: torchrun OR Aurora Cray-PALS /
    MPICH-PMI / Intel-MPI / OpenMPI. Returns None for a plain single-process run.
    NOTE: Aurora PALS exposes NO global world-size var, so we derive it as
    (ranks-per-node) x (n nodes)."""
    e = os.environ
    if "RANK" in e and "WORLD_SIZE" in e:                         # torchrun
        return int(e["RANK"]), int(e["WORLD_SIZE"]), int(e.get("LOCAL_RANK", 0))
    if not any(k in e for k in ("PALS_RANKID", "PMI_RANK", "PMIX_RANK", "OMPI_COMM_WORLD_RANK")):
        return None                                               # plain single process
    rank  = int(e.get("PALS_RANKID", e.get("PMI_RANK", e.get("PMIX_RANK", e.get("OMPI_COMM_WORLD_RANK", 0)))))
    local = int(e.get("PALS_LOCAL_RANKID", e.get("MPI_LOCALRANKID", e.get("OMPI_COMM_WORLD_LOCAL_RANK", 0))))
    if "PMI_SIZE" in e:                                           # MPICH gives global size directly
        world = int(e["PMI_SIZE"])
    elif "OMPI_COMM_WORLD_SIZE" in e:
        world = int(e["OMPI_COMM_WORLD_SIZE"])
    else:                                                         # Aurora PALS: derive it
        world = int(e.get("PALS_LOCAL_SIZE", 1)) * _n_nodes()
    return rank, world, local


def _master_addr():
    """Head node for the env:// rendezvous: $MASTER_ADDR, else first host in $PBS_NODEFILE, else localhost."""
    if os.environ.get("MASTER_ADDR"):
        return os.environ["MASTER_ADDR"]
    nf = os.environ.get("PBS_NODEFILE")
    if nf and os.path.exists(nf):
        try:
            with open(nf) as f:
                return f.readline().strip()
        except Exception:
            pass
    return "127.0.0.1"


def setup_distributed(requested_device, backend_override="auto"):
    """Init torch.distributed under torchrun OR Aurora mpiexec/PALS; else single-process.
    mpiexec doesn't set the torchrun env:// vars, so we derive them from PMI/PALS and set
    MASTER_ADDR/PORT ourselves before init_process_group."""
    info = _launcher_env()
    if info is None or info[1] <= 1:                              # not launched, or world==1
        device, _ = pick_device_backend(requested_device, 0, backend_override)
        return False, 0, 1, 0, device
    rank, world, local = info
    device, backend = pick_device_backend(requested_device, local, backend_override)
    # env:// rendezvous (torchrun already sets these; mpiexec/PALS doesn't -> fill in)
    os.environ.setdefault("MASTER_ADDR", _master_addr())
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ["RANK"] = str(rank); os.environ["WORLD_SIZE"] = str(world); os.environ["LOCAL_RANK"] = str(local)
    if device.startswith("cuda"):
        torch.cuda.set_device(local)
    elif device.startswith("xpu"):
        torch.xpu.set_device(local)
    if rank == 0:
        print(f"[dist] backend={backend} world={world} local_dev={device} "
              f"master={os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}", flush=True)
    # pass this rank's device so collectives (e.g. barrier) bind to it explicitly
    # instead of guessing from the current context — mutes the barrier() device warning.
    dev_id = torch.device(device) if device.startswith(("cuda", "xpu")) else None
    dist.init_process_group(backend=backend, rank=rank, world_size=world, device_id=dev_id)
    return True, rank, world, local, device


# ── metrics ───────────────────────────────────────────────────────────────────
@torch.no_grad()
def iou_acc_sums(logits, y, thr=0.5):
    """Per-cell IoU / acc summed over the batch (for distributed reduction)."""
    p = logits.sigmoid() > thr
    t = y > 0.5
    inter = (p & t).sum((-1, -2, -3)).float()
    union = (p | t).sum((-1, -2, -3)).float()
    iou = (inter / union.clamp(min=1)).sum().item()
    acc = (p == t).float().mean((-1, -2, -3)).sum().item()
    return iou, acc


def move(batch, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _gpu_mod(dev):
    """torch.xpu / torch.cuda module for `dev` (None on CPU), for empty_cache / memory_* calls."""
    s = str(dev)
    if s.startswith("xpu"):  return torch.xpu
    if s.startswith("cuda"): return torch.cuda
    return None


class BCEDiceLoss(nn.Module):
    """Pixel-wise BCE (stable per-voxel gradients) + soft-Dice (IoU-aligned, self-calibrating).

    Dice handles the class imbalance structurally (its ratio ignores the background
    count), so with this loss `pos_weight` can be small/1 — it's only the BCE term's
    knob now, not the main imbalance fix.
    """
    def __init__(self, pos_weight=None, bce_weight=1.0, dice_weight=1.0, smooth=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.bce_weight, self.dice_weight, self.smooth = bce_weight, dice_weight, smooth

    def forward(self, logits, y):
        bce = self.bce(logits, y)
        p = torch.sigmoid(logits)
        dims = tuple(range(1, p.dim()))                       # per-sample, over voxels
        inter = (p * y).sum(dims)
        denom = p.sum(dims) + y.sum(dims)
        dice = 1.0 - (2 * inter + self.smooth) / (denom + self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice.mean()


def run_epoch(model, loader, crit, dev, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    s_loss = s_iou = s_acc = n = 0.0
    for batch in loader:
        batch = move(batch, dev)
        with torch.set_grad_enabled(train):
            logits = model(batch)
            loss = crit(logits, batch["y"])
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()                # per-step LR (warmup then cosine)
        bi, ba = iou_acc_sums(logits, batch["y"])
        b = batch["n_cells"]
        s_loss += loss.item() * b; s_iou += bi; s_acc += ba; n += b
    # reduce sums across ranks so every rank sees the global average
    t = torch.tensor([s_loss, s_iou, s_acc, n], dtype=torch.float64,
                     device=dev if not str(dev).startswith("cpu") else "cpu")
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    s_loss, s_iou, s_acc, n = t.tolist()
    return s_loss / n, s_iou / n, s_acc / n


def run_debug_diagnostics(model, loader, dev, out_dir, history, max_cells=240):
    """--debug: write training curves + val threshold-sweep / per-cell IoU histogram /
    sample GT-vs-pred overlays + a summary.txt into <out>/debug/. Single-process on the
    given (already-unwrapped) model."""
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[debug] matplotlib unavailable ({e}); skipping plots"); return

    if history:                                   # 1) training curves
        ep = [h["ep"] for h in history]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(ep, [h["tri"] for h in history], label="train")
        ax[0].plot(ep, [h["vai"] for h in history], label="val")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("IoU"); ax[0].legend(); ax[0].set_title("IoU")
        ax[1].plot(ep, [h["trl"] for h in history], label="train")
        ax[1].plot(ep, [h["val"] for h in history], label="val")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("loss"); ax[1].legend(); ax[1].set_title("loss")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=110); plt.close(fig)

    model.eval(); probs, gts, seen = [], [], 0          # 2) val diagnostic pass (capped)
    with torch.no_grad():
        for b in loader:
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            probs.append(torch.sigmoid(model(b)).float().cpu()); gts.append(b["y"].float().cpu())
            seen += b["n_cells"]
            if seen >= max_cells: break
    if not probs: return
    prob = torch.cat(probs); gtb = torch.cat(gts) > 0.5

    def iou_at(t):
        p = prob > t
        inter = (p & gtb).sum((-1, -2, -3)).float(); union = (p | gtb).sum((-1, -2, -3)).float()
        return inter / union.clamp(min=1)

    thrs = np.linspace(0.05, 0.95, 19); ious = [iou_at(float(t)).mean().item() for t in thrs]
    bi = int(np.argmax(ious)); bt = float(thrs[bi]); percell = iou_at(bt).numpy()
    iou05 = iou_at(0.5).mean().item(); gt_frac = gtb.float().mean().item(); pf = (prob > 0.5).float().mean().item()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(thrs, ious, "-o"); ax[0].axvline(bt, color="r", ls="--"); ax[0].axvline(0.5, color="gray", ls=":")
    ax[0].set_xlabel("threshold"); ax[0].set_ylabel("mean IoU")
    ax[0].set_title(f"sweep: best {bt:.2f}={ious[bi]:.3f}, @0.5={iou05:.3f}")
    ax[1].hist(percell, bins=30, range=(0, 1)); ax[1].axvline(float(percell.mean()), color="r", ls="--")
    ax[1].set_xlabel(f"per-cell IoU @{bt:.2f}"); ax[1].set_ylabel("# cells")
    ax[1].set_title(f"per-cell IoU (median {np.median(percell):.3f})")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "val_diagnostics.png"), dpi=110); plt.close(fig)

    k = min(6, prob.shape[0]); order = np.argsort(percell)      # 3) GT-vs-pred (worst..best)
    pick = order[np.linspace(0, len(order) - 1, k).astype(int)]; pb = prob > bt
    fig, axes = plt.subplots(k, 3, figsize=(7.5, 2.3 * k))
    if k == 1: axes = axes[None, :]
    for r, ci in enumerate(pick):
        g = gtb[ci].numpy().max(0); p = pb[ci].numpy().max(0)
        axes[r, 0].imshow(g, cmap="Blues", vmin=0, vmax=1); axes[r, 0].set_ylabel(f"cell {ci}\nIoU {percell[ci]:.2f}")
        axes[r, 1].imshow(p, cmap="Reds", vmin=0, vmax=1)
        ov = np.zeros((*g.shape, 3)); ov[..., 2] = g; ov[..., 0] = p; axes[r, 2].imshow(ov)
        for c in range(3): axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        if r == 0:
            axes[0, 0].set_title("GT (z-max)"); axes[0, 1].set_title("pred"); axes[0, 2].set_title("overlay")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "val_samples.png"), dpi=110); plt.close(fig)

    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(f"iou@0.5 {iou05:.4f}  best_thr {bt:.2f} iou {ious[bi]:.4f}\n")
        fh.write(f"occ_frac GT {gt_frac:.4f}  pred@0.5 {pf:.4f}  (over-paint x{pf/max(gt_frac,1e-9):.2f})\n")
        fh.write(f"per-cell IoU median {np.median(percell):.3f}  p10 {np.percentile(percell,10):.3f}  "
                 f"p90 {np.percentile(percell,90):.3f}  frac<0.3 {(percell<0.3).mean():.3f}\n")
    print(f"[debug] diagnostics -> {out_dir} (iou@0.5 {iou05:.3f}, best_thr {bt:.2f})")


@torch.no_grad()
def dataset_report(ds, cfg, is_main=True, n=120):
    """Read-only scan of the training data, run once at startup.

    Checks two things:

      NOT CENTRED   the decoder's query grid is centred on the origin, so transcript coordinates
                    must be too. Hard error.
      SCALE         r_max sets the span of the radial basis; it is compared against the p99 edge
                    length. Warning only.

    Nothing is written; the h5 is opened read-only by the dataset itself.
    """
    D, H, W = cfg["voxel_shape"]
    half = torch.tensor([(D - 1) / 2.0, (H - 1) / 2.0, (W - 1) / 2.0])
    sel = np.random.RandomState(0).choice(len(ds), min(n, len(ds)), replace=False)
    cent, vol, ntx, knn, oob, seen = [], [], [], [], [], 0
    for i in sel:
        it = ds[int(i)]
        p, y = it["pos"], it["y"]
        if p.shape[0] < 8:
            continue
        seen += 1
        cent.append(p.mean(0)); ntx.append(p.shape[0])
        oob.append((p.abs() > half).any(1).float().mean())
        vol.append(int((y > 0.5).sum()))
        d = torch.cdist(p, p); d.fill_diagonal_(float("inf"))
        knn.append(d.topk(min(cfg["k_enc"], p.shape[0] - 1), dim=1, largest=False).values.flatten())
    if seen == 0:
        raise SystemExit("dataset scan: no usable cells (every sampled cell had <8 transcripts)")
    cent = torch.stack(cent).abs().mean(0)
    knn = torch.cat(knn)
    p99 = float(torch.quantile(knn, 0.99))
    off = float((cent / half.clamp(min=1e-6)).max())
    occ = float(np.mean(vol)) / (D * H * W)

    if is_main:
        print(f"[data] {len(ds)} cells | {np.mean(ntx):.0f} transcripts/cell | "
              f"occupancy {occ:.4f} ({np.mean(vol):.0f} of {D*H*W} voxels)")
        print(f"[data] transcript centroid |mean| per axis {cent.tolist()} "
              f"vs grid half-extent {half.tolist()}")
        print(f"[data] transcript-transcript kNN({cfg['k_enc']}) p99 = {p99:.2f} vox "
              f"(r_max_enc {cfg['r_max_enc']})")
    if off > 0.25:
        raise SystemExit(
            f"\ntranscript coordinates are not centred: centroids sit {off:.0%} of the way to the "
            f"grid edge.\nThe query grid spans [-(n-1)/2, (n-1)/2] on each axis and requires "
            f"centred coordinates.\nSubtract {[round(float(v), 2) for v in half]} from "
            f"transcript_pos when building the h5.")
    if is_main:
        if not (p99 / 2.5 <= cfg["r_max_enc"] <= p99 * 2.5):
            print(f"[warn] r_max_enc {cfg['r_max_enc']} is far from the p99 edge length {p99:.2f}; "
                  f"the radial basis will be poorly matched. Consider --r_max_enc {p99:.1f}")
        if float(np.mean(oob)) > 0.10:
            print(f"[warn] {np.mean(oob):.0%} of transcripts lie outside the voxel box; "
                  f"the crop may be too small for this data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=DEFAULT_H5,
                    help="h5 for the TRAINING replicate — ALL its cells are used for training")
    ap.add_argument("--test", default=None,
                    help="h5 for the held-out TEST replicate. A --val_frac sample of it is the validation "
                         "set during training; ALL its cells are the final test set. Omit -> --train is "
                         "split internally (legacy single-replicate behavior).")
    ap.add_argument("--test_only", action="store_true",
                    help="skip training: load --resume and evaluate on ALL cells of --test, then exit")
    ap.add_argument("--n_cells", type=int, default=0,
                    help="cap cells per replicate (0 = ALL cells, the default; set small for quick runs)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8, help="PER-GPU batch size")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--pos_weight", type=float, default=1.0,
                    help="BCE positive weight. With Dice present this can stay ~1 because Dice's ratio "
                         "ignores the background count; with --dice_weight 0 the imbalance is unhandled, "
                         "so a fair BCE-only comparison needs roughly (1-occupancy)/occupancy.")
    ap.add_argument("--bce_weight", type=float, default=1.0, help="weight on the BCE term")
    ap.add_argument("--dice_weight", type=float, default=1.0,
                    help="weight on the soft-Dice term; 0 gives plain BCE")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--max_transcripts", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    ap.add_argument("--backend", default="auto",
                    help="dist backend override: auto|nccl|ccl|xccl|gloo|mpi (auto picks per device)")
    ap.add_argument("--find_unused_params", type=int, default=0,
                    help="set 1 if DDP complains about unused parameters")
    ap.add_argument("--warmup_steps", type=int, default=500,
                    help="linearly ramp LR 0->peak over this many optimizer steps, then cosine. 0 disables.")
    ap.add_argument("--debug", action="store_true",
                    help="at end of training, write diagnostic plots to <out>/debug/")
    ap.add_argument("--model", default="hypergraph", choices=["hypergraph", "transformer"],
                    help="encoder flavor: hypergraph=kNN attention + gene hyperedges | "
                         "transformer=kNN attention only")
    ap.add_argument("--save_every", type=int, default=10,
                    help="also save epoch_<N>.ckpt every N epochs (0 disables intermediate ckpts)")
    ap.add_argument("--save_steps", type=int, default=0,
                    help="also save last.ckpt every N optimizer steps (sub-epoch resume for crash-prone XPU; 0=off)")
    ap.add_argument("--empty_cache_steps", type=int, default=0,
                    help="call torch.{xpu,cuda}.empty_cache() every N steps — frees fragmented GPU memory; try 25 if a crash recurs at a fixed step interval (0=off)")
    ap.add_argument("--mem_log_steps", type=int, default=0,
                    help="print GPU alloc/reserved memory every N steps to diagnose memory creep (0=off)")
    ap.add_argument("--grad_sync", action="store_true",
                    help="torch.{xpu,cuda}.synchronize() after backward each step — closes the DDP all-reduce "
                         "cross-stream race (likely cause of the intermittent XPU CCS fault); costs some comm/compute overlap")
    ap.add_argument("--no_jit_profile", action="store_true",
                    help="disable the torch JIT profiling executor — stops e3nn TPs from recompiling per batch shape "
                         "(MERFISH's variable transcript counts otherwise trigger constant recompiles -> XPU CCS fault)")
    ap.add_argument("--pad_transcripts", type=int, default=0,
                    help="pad/truncate every cell to exactly N transcripts so the batch shape is CONSTANT "
                         "(kills per-shape XPU kernel recompilation). 0=off (variable, ragged batches).")
    ap.add_argument("--decoder_chunk", type=int, default=0,
                    help="override decoder query-voxel chunk size (0=model default; raise on big GPUs, "
                         "e.g. 8192, to speed up xattn). Does not change results.")
    ap.add_argument("--resume", default=None,
                    help="path to a checkpoint to resume from (loads model+optimizer+scheduler+epoch)")
    ap.add_argument("--k_enc", type=int, default=8,
                    help="encoder kNN neighbors (each transcript aggregates its k_enc nearest transcripts). "
                         "FRESH runs only; --resume rebuilds the checkpoint's saved k_enc.")
    ap.add_argument("--k_dec", type=int, default=8,
                    help="decoder kNN neighbors (each query voxel aggregates its k_dec nearest transcript features)")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for torch/numpy/python RNGs (weight init, shuffling, transcript subsampling)")
    # ── geometry: r_max sets the span of the radial basis, so it MUST match the data's scale.
    # The defaults below are for the HuBrain (7,28,28) grid: transcript-transcript kNN edges have
    # median length 0.86 vox and query-transcript edges median 7.9 vox. The old 20/30 defaults were
    # for the (9,50,50) Xenium grid and put 99.5% of encoder edges in a single basis bin.
    ap.add_argument("--r_max_enc", type=float, default=2.5,
                    help="encoder radial-basis span in VOXELS; set ~3x the median transcript-transcript "
                         "kNN distance. Too large -> every edge lands in bin 0 and the radial net is a constant.")
    ap.add_argument("--r_max_dec", type=float, default=None,
                    help="decoder radial-basis span in VOXELS. Default None derives it from the grid as "
                         "0.85 x the half-diagonal (16.4 for 7x28x28, 29.7 for 9x50x50), which is where "
                         "the p99 query-transcript distance sits. This one is set by the CROP SIZE, not "
                         "by biology, so it must follow the grid.")
    ap.add_argument("--n_basis", type=int, default=8, help="number of radial basis functions")
    ap.add_argument("--n_layers", type=int, default=1,
                    help="encoder message-passing layers. 0 disables the encoder entirely: each "
                         "transcript carries only its gene embedding and all geometry comes from "
                         "the decoder's gather.")
    ap.add_argument("--lmax", type=int, default=2, choices=[1, 2, 3],
                    help="maximum spherical-harmonic degree in the node/key/hidden/sh irreps")
    ap.add_argument("--shuffle_genes", action="store_true",
                    help="ablation: permute gene ids within each cell, preserving the cell's gene "
                         "composition and transcript count but destroying which transcript is where")
    # ── decoder
    ap.add_argument("--decoder", default=None, choices=["implicit", "grid"],
                    help="implicit=kNN inverse-distance gather with a per-voxel readout (the original) | "
                         "grid=same gather with a coupled head. "
                         "Defaults to implicit.")
    ap.add_argument("--dec_width", type=int, default=64, help="grid decoder channel width")
    ap.add_argument("--cnn_blocks", type=int, default=3, help="grid decoder residual blocks")
    ap.add_argument("--sep_attn", action="store_true",
                    help="encoder attention uses a shared tensor product x per-edge radial gain instead of "
                         "per-edge TP weights. Same learned q.k attention, ~5x less memory/time in the "
                         "backward (which is otherwise ~80%% of a step). Changes the parameterisation, so "
                         "checkpoints trained with and without it are not interchangeable.")
    args = ap.parse_args()

    if not os.path.exists(args.train):
        raise SystemExit(f"dataset not found: {args.train}\n"
                         f"pass --train /path/to/data.h5 (the built-in default only exists on the "
                         f"machine this was developed on)")
    is_dist, rank, world, local, dev = setup_distributed(args.device, args.backend)
    is_main = (rank == 0)
    random.seed(args.seed + rank); np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank); torch.cuda.manual_seed_all(args.seed + rank)
    if args.no_jit_profile:                                  # MERFISH gives a new tensor shape per batch
        torch._C._jit_set_profiling_executor(False)          # (variable transcript count); the JIT profiling
        torch._C._jit_set_profiling_mode(False)              # executor re-specializes e3nn TPs per shape ->
        if is_main: print("[jit] profiling executor OFF (no per-shape recompile)", flush=True)
    # scale LR with world size (linear rule) since effective batch grows
    lr = args.lr * world
    if args.pad_transcripts > 0:                              # constant-shape mode: cap each cell at the pad
        args.max_transcripts = args.pad_transcripts           # target so the single dummy cell absorbs the slack

    def _ds(path):                                          # full dataset, capped to first --n_cells if set
        ds = XeniumH5Dataset(path, max_transcripts=args.max_transcripts,
                             shuffle_genes=args.shuffle_genes)
        if 0 < args.n_cells < len(ds):
            ds.subset = ds.subset[:args.n_cells]            # cap for quick runs (0 = all)
        return ds

    if args.test:                                           # cross-replicate: train on --train, test on --test
        tr = _ds(args.train)
        te = _ds(args.test)
        g = torch.Generator().manual_seed(1234)             # fixed seed -> identical val split every run
        n_val = max(1, int(len(te) * args.val_frac))
        val_pos = torch.randperm(len(te), generator=g)[:n_val].tolist()
        va = torch.utils.data.Subset(te, val_pos)           # validation = val_frac sample of the test replicate
    else:                                                   # legacy: internal split of --train
        full = _ds(args.train)
        n_val = int(len(full) * args.val_frac); n_tr = len(full) - n_val
        tr = XeniumH5Dataset(args.train, indices=range(0, n_tr), max_transcripts=args.max_transcripts,
                             shuffle_genes=args.shuffle_genes)
        va = XeniumH5Dataset(args.train, indices=range(n_tr, n_tr + n_val), max_transcripts=args.max_transcripts,
                             shuffle_genes=args.shuffle_genes)
        te = va                                             # no separate held-out test set in legacy mode
    if is_main:
        print(f"world={world} dev={dev} | enc={args.model} dec={args.decoder or 'default'} "
              f"sep_attn={args.sep_attn} seed={args.seed} | "
              f"train {len(tr)} / val {len(va)} / "
              f"test {len(te)} cells | genes={tr.num_genes} voxel={tr.voxel_shape} | "
              f"per-gpu bs={args.batch_size} lr={lr:.1e}")

    tr_sampler = DistributedSampler(tr, world, rank, shuffle=True) if is_dist else None
    va_sampler = DistributedSampler(va, world, rank, shuffle=False) if is_dist else None
    te_sampler = DistributedSampler(te, world, rank, shuffle=False) if is_dist else None
    tr_collate = collate
    if args.pad_transcripts > 0:                              # pad every batch to a CONSTANT node count
        total_nodes = args.batch_size * (args.pad_transcripts + 1)   # +1 cell of slack -> dummy >= batch_size nodes
        tr_collate = functools.partial(pad_collate, total_nodes=total_nodes)
        if is_main:
            print(f"[pad] constant-shape batches -> {total_nodes} nodes/batch (drop_last)", flush=True)
    dl_tr = DataLoader(tr, batch_size=args.batch_size, shuffle=(tr_sampler is None),
                       sampler=tr_sampler, collate_fn=tr_collate, num_workers=args.num_workers,
                       drop_last=True, pin_memory=str(dev).startswith("cuda"))
    dl_va = DataLoader(va, batch_size=args.batch_size, sampler=va_sampler, collate_fn=collate,
                       num_workers=args.num_workers)
    dl_te = DataLoader(te, batch_size=args.batch_size, sampler=te_sampler, collate_fn=collate,
                       num_workers=args.num_workers)

    if args.resume:                            # rebuild the EXACT saved architecture (robust to default changes)
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model = CellReconModel(**ck["config"]).to(dev)
    else:
        ck = None
        MUL = {"node": [96, 24, 12, 6], "key": [24, 12, 6, 3]}
        par = ["0e", "1o", "2e", "3o"]
        irr = lambda w: " + ".join(f"{MUL[w][l]}x{par[l]}" for l in range(args.lmax + 1))
        irreps_sh = " + ".join(f"1x{par[l]}" for l in range(args.lmax + 1))
        model = CellReconModel(num_genes=tr.num_genes, voxel_shape=tr.voxel_shape,
                               irreps_node=irr("node"), irreps_key=irr("key"),
                               irreps_hidden=irr("node"), irreps_sh=irreps_sh,
                               model_type=args.model, decoder_type=args.decoder,
                               k_enc=args.k_enc, k_dec=args.k_dec, n_basis=args.n_basis,
                               n_layers=args.n_layers,
                               r_max_enc=args.r_max_enc, r_max_dec=args.r_max_dec,
                               dec_width=args.dec_width,
                               cnn_blocks=args.cnn_blocks, separable_attn=args.sep_attn).to(dev)
    if args.decoder_chunk > 0:                 # override decoder query-chunk (speed/mem; not in cfg)
        model.decoder.chunk_size = args.decoder_chunk
        if is_main:
            print(f"decoder chunk_size set to {args.decoder_chunk}")
    if is_dist:
        dev_ids = [local] if str(dev).startswith(("cuda", "xpu")) else None
        model = DDP(model, device_ids=dev_ids,
                    find_unused_parameters=bool(args.find_unused_params))
    if is_main:
        nparam = sum(p.numel() for p in model.parameters()) / 1e6
        c = (model.module if is_dist else model).cfg
        print(f"params: {nparam:.2f}M | r_max enc {c['r_max_enc']} dec {c['r_max_dec']}"
              + ("  (dec derived from the grid: 0.85 x half-diagonal)" if args.r_max_dec is None else ""))

    dataset_report(tr.dataset if isinstance(tr, torch.utils.data.Subset) else tr,
                   (model.module if is_dist else model).cfg, is_main)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # per-step schedule: linear warmup (0 -> peak over warmup_steps) then cosine to 0.1*peak.
    steps_per_epoch = len(dl_tr)
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(args.warmup_steps, max(0, total_steps - 1))
    eta_min_ratio = 0.1

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return eta_min_ratio + (1 - eta_min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    if is_main:
        print(f"schedule: warmup {warmup_steps} steps -> cosine | {steps_per_epoch} steps/epoch, {total_steps} total")
    crit = BCEDiceLoss(pos_weight=torch.tensor(args.pos_weight, device=dev),
                       bce_weight=args.bce_weight, dice_weight=args.dice_weight)

    if args.test_only:                                      # evaluate a checkpoint on the full test set; no training
        assert args.resume, "--test_only requires --resume <ckpt>"
        (model.module if is_dist else model).load_state_dict(ck["model"])      # ck loaded above
        tel, tei, tea = run_epoch(model, dl_te, crit, dev)
        if is_main:
            print(f"TEST (all {len(te)} cells): iou {tei:.4f} loss {tel:.4f} acc {tea:.4f}", flush=True)
        if is_dist:
            dist.barrier(); dist.destroy_process_group()
        return

    if is_main:
        os.makedirs(args.out, exist_ok=True)
        log_path = os.path.join(args.out, "log.csv")
        if not (args.resume and os.path.exists(log_path)):        # keep the log on resume
            with open(log_path, "w", newline="") as fh:
                csv.writer(fh).writerow(["epoch", "split", "loss", "iou", "acc", "lr", "time_s"])

    def save_ckpt(path, ep, vai, gstep):
        core = model.module if is_dist else model
        torch.save({"model": core.state_dict(), "config": core.cfg,
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": ep, "global_step": gstep, "val_iou": vai, "args": vars(args)}, path)

    best = -1.0
    gstep = 0
    history = []
    if args.resume:                                               # restore model+opt+sched+step (ck loaded above)
        (model.module if is_dist else model).load_state_dict(ck["model"])
        if ck.get("optimizer"): opt.load_state_dict(ck["optimizer"])
        if ck.get("scheduler"): sched.load_state_dict(ck["scheduler"])
        gstep = int(ck.get("global_step", int(ck.get("epoch", 0)) * steps_per_epoch))   # step = source of truth
        best = float(ck.get("val_iou", -1.0))
        if is_main:
            print(f"[resume] {args.resume} -> step {gstep}/{total_steps} (ep {gstep // steps_per_epoch + 1}), "
                  f"best {best:.4f}", flush=True)

    # ── STEP-based loop: checkpoint last.ckpt every --save_steps steps so a mid-epoch crash
    # (the XPU CCS fault hits inside epoch 1 on MERFISH) resumes from the last step, not the last
    # epoch. gstep drives the LR schedule, so restarts don't drift the cosine. --save_steps 0 ->
    # per-epoch only (original behaviour). Resumes mid-epoch via the `data_iter is None` branch.
    model.train()
    gm = _gpu_mod(dev)
    data_iter = None
    s_loss = s_iou = s_acc = nseen = 0.0
    t0 = time.time()
    while gstep < total_steps:
        if data_iter is None or gstep % steps_per_epoch == 0:     # (re)start an epoch (or resume mid-epoch)
            ep = gstep // steps_per_epoch + 1
            if tr_sampler is not None: tr_sampler.set_epoch(ep)
            data_iter = iter(dl_tr)
            s_loss = s_iou = s_acc = nseen = 0.0; t0 = time.time()
        batch = next(data_iter, None)
        if batch is None:                                         # loader drained early -> reshuffle, keep going
            if tr_sampler is not None: tr_sampler.set_epoch(ep)
            data_iter = iter(dl_tr); batch = next(data_iter)
        batch = move(batch, dev)
        logits = model(batch)[:batch["y"].shape[0]]           # drop the dummy-cell grid (no-op unless --pad_transcripts)
        loss = crit(logits, batch["y"])
        opt.zero_grad(set_to_none=True); loss.backward()
        if gm is not None and args.grad_sync:                     # wait out the in-flight DDP all-reduce so
            gm.synchronize()                                      # opt.step / allocator can't race it (XPU CCS fault)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        gstep += 1
        bi, ba = iou_acc_sums(logits.detach(), batch["y"]); b = batch["y"].shape[0]
        s_loss += loss.item() * b; s_iou += bi; s_acc += ba; nseen += b

        if args.save_steps > 0 and gstep % args.save_steps == 0 and is_main:
            save_ckpt(os.path.join(args.out, "last.ckpt"), gstep // steps_per_epoch + 1, best, gstep)
        if gm is not None and args.empty_cache_steps > 0 and gstep % args.empty_cache_steps == 0:
            gm.empty_cache()
        if gm is not None and args.mem_log_steps > 0 and gstep % args.mem_log_steps == 0 and is_main:
            try:
                print(f"  [mem] step {gstep}: alloc {gm.memory_allocated()/1e9:.2f}GB "
                      f"reserved {gm.memory_reserved()/1e9:.2f}GB", flush=True)
            except Exception:
                pass

        if gstep % steps_per_epoch == 0:                          # epoch boundary -> reduce, val, log, save
            ep = gstep // steps_per_epoch
            tt = torch.tensor([s_loss, s_iou, s_acc, nseen], dtype=torch.float64,
                              device=dev if not str(dev).startswith("cpu") else "cpu")
            if dist.is_available() and dist.is_initialized(): dist.all_reduce(tt, op=dist.ReduceOp.SUM)
            sl, si, sa, sn = tt.tolist(); trl, tri, tra = sl / sn, si / sn, sa / sn
            val, vai, vaa = run_epoch(model, dl_va, crit, dev, None)
            model.train()
            dt = time.time() - t0
            if is_main:
                cur_lr = opt.param_groups[0]["lr"]
                print(f"ep{ep:03d} | train iou {tri:.4f} loss {trl:.4f} | "
                      f"val iou {vai:.4f} loss {val:.4f} | {dt:.1f}s", flush=True)
                history.append(dict(ep=ep, tri=tri, vai=vai, trl=trl, val=val))
                with open(os.path.join(args.out, "log.csv"), "a", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow([ep, "train", f"{trl:.4f}", f"{tri:.4f}", f"{tra:.4f}", f"{cur_lr:.2e}", f"{dt:.1f}"])
                    w.writerow([ep, "val",   f"{val:.4f}", f"{vai:.4f}", f"{vaa:.4f}", f"{cur_lr:.2e}", ""])
                if vai > best:
                    best = vai
                    save_ckpt(os.path.join(args.out, "best.ckpt"), ep, vai, gstep)
                if args.save_every > 0 and ep % args.save_every == 0:
                    save_ckpt(os.path.join(args.out, f"epoch_{ep}.ckpt"), ep, vai, gstep)

    # ── final test on ALL cells of the held-out --test replicate (best-val checkpoint = headline number)
    if args.test:
        if is_dist:
            dist.barrier()                                  # ensure rank0 finished writing best.ckpt
        best_path = os.path.join(args.out, "best.ckpt")
        if os.path.exists(best_path):
            (model.module if is_dist else model).load_state_dict(
                torch.load(best_path, map_location=dev, weights_only=False)["model"])
        tel, tei, tea = run_epoch(model, dl_te, crit, dev)
        if is_main:
            print(f"TEST (all {len(te)} cells of {os.path.basename(args.test)}): "
                  f"iou {tei:.4f} loss {tel:.4f} acc {tea:.4f}", flush=True)
            with open(os.path.join(args.out, "log.csv"), "a", newline="") as fh:
                csv.writer(fh).writerow(["final", "test", f"{tel:.4f}", f"{tei:.4f}", f"{tea:.4f}", "", ""])

    if is_main:
        print(f"done. best val IoU = {best:.4f}")
        if args.debug:
            run_debug_diagnostics(model.module if is_dist else model, dl_va, dev,
                                  os.path.join(args.out, "debug"), history)
    if is_dist:
        dist.barrier()              # non-main ranks wait while rank0 writes diagnostics
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
