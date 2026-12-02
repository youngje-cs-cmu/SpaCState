"""
Xenium H5 dataset + PyG-style collate with gene hyperedges
==========================================================
H5 schema (bcancer_rep1_dataset_fixedCrop_9_50_50_center.h5):
    indices            (n_cells, 2)        int64    [start, end) into the flat arrays
    transcript_pos     (T_total, 3)        float32  (z, y, x), voxel units, centered at 0
    transcript_vector  (T_total, n_genes)  float32  one-hot gene
    y_cell_map         (n_cells, Z, Y, X)  float32  binary occupancy GT

collate() concatenates all cells' transcripts (PyG style) with a `node_batch`
vector, and builds gene hyperedges per cell (he_index = [node_idx, he_idx]).
"""

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class XeniumH5Dataset(Dataset):
    def __init__(self, h5_path, indices=None, max_transcripts=None, shuffle_genes=False):
        self.h5_path = h5_path
        with h5py.File(h5_path, "r") as f:
            n_all = f["indices"].shape[0]
            self.num_genes   = int(f["transcript_vector"].shape[1])
            self.voxel_shape = tuple(int(s) for s in f["y_cell_map"].shape[1:])
        self.subset = list(range(n_all)) if indices is None else list(indices)
        self.max_transcripts = max_transcripts
        # ablation: randomly permute gene ids WITHIN each cell. The cell's gene composition and
        # transcript count are unchanged; only which transcript sits where is destroyed.
        self.shuffle_genes = shuffle_genes
        self._f = None                      # lazily opened per worker (h5 handles aren't picklable)

    def _file(self):
        if self._f is None:
            self._f = h5py.File(self.h5_path, "r")
        return self._f

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        idx = self.subset[i]
        f = self._file()
        s, e = f["indices"][idx]
        pos = torch.from_numpy(f["transcript_pos"][s:e].astype(np.float32))
        gene_ids = torch.from_numpy(f["transcript_vector"][s:e].argmax(1).astype(np.int64))
        y = torch.from_numpy(f["y_cell_map"][idx].astype(np.float32))
        if self.max_transcripts and pos.shape[0] > self.max_transcripts:
            sel = torch.randperm(pos.shape[0])[:self.max_transcripts]
            pos, gene_ids = pos[sel], gene_ids[sel]
        if self.shuffle_genes:
            gene_ids = gene_ids[torch.randperm(gene_ids.shape[0])]
        return {"pos": pos, "gene_ids": gene_ids, "y": y}


def collate(items):
    pos, gids, nbatch, ys = [], [], [], []
    he_node, he_id = [], []
    n_he, off = 0, 0
    for ci, it in enumerate(items):
        n = it["pos"].shape[0]
        pos.append(it["pos"]); gids.append(it["gene_ids"]); ys.append(it["y"])
        nbatch.append(torch.full((n,), ci, dtype=torch.long))
        # gene hyperedges within this cell: group transcripts sharing a gene id
        _, inv = torch.unique(it["gene_ids"], return_inverse=True)
        he_node.append(torch.arange(n) + off)
        he_id.append(inv + n_he)
        n_he += int(inv.max()) + 1 if n else 0
        off += n
    return {
        "pos":        torch.cat(pos),
        "gene_ids":   torch.cat(gids),
        "node_batch": torch.cat(nbatch),
        "he_index":   torch.stack([torch.cat(he_node), torch.cat(he_id)]),
        "n_he":       n_he,
        "n_cells":    len(items),
        "y":          torch.stack(ys),          # [B, Z, Y, X]
    }


def pad_collate(items, total_nodes):
    """collate(), then pad the batch to a CONSTANT `total_nodes` by appending one extra
    'dummy' cell that absorbs the slack — so every batch is the same tensor shape and the
    XPU stops recompiling kernels per shape (the MERFISH CCS-fault fix). The dummy cell's
    decoder grid is sliced off before the loss (train.py: logits[:y.shape[0]]); its nodes
    never touch real cells because the kNN is built per-cell. Transformer mode only
    (he_index is left as the real-node mapping, which that mode ignores)."""
    b = collate(items)
    n_real = b["pos"].shape[0]
    n_pad = total_nodes - n_real
    if n_pad < 1:                                   # batch fuller than target (won't happen when
        keep = total_nodes - 1                      # total_nodes > batch_size*max_transcripts): trim, keep 1 slot
        b["pos"], b["gene_ids"], b["node_batch"] = b["pos"][:keep], b["gene_ids"][:keep], b["node_batch"][:keep]
        n_pad = 1
    pad_pos = torch.zeros((n_pad, 3), dtype=b["pos"].dtype)
    pad_pos[:, 0] = torch.arange(n_pad, dtype=b["pos"].dtype)      # distinct positions -> no SH 0/0 in the dummy cell
    b["pos"]        = torch.cat([b["pos"], pad_pos])
    b["gene_ids"]   = torch.cat([b["gene_ids"], torch.zeros(n_pad, dtype=torch.long)])
    b["node_batch"] = torch.cat([b["node_batch"], torch.full((n_pad,), b["n_cells"], dtype=torch.long)])
    b["n_cells"]    = b["n_cells"] + 1              # the dummy cell; its decoder grid is discarded in the loss
    return b
