"""
CellReconModel — SELF-CONTAINED equivariant model (e3nn 0.6.0).
================================================================
Consolidated from ops + irreps_layers + encoder + decoder + model into ONE file, so
training / extraction needs only three files:  train.py + model.py + dataloader.py.

Sections below are the ORIGINAL modules' bodies verbatim (only their inter-module
imports were removed) -> class/attribute names are unchanged -> existing checkpoint
state_dict keys still match.  Portable ops use native torch (XPU/CPU/CUDA/MPS).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from e3nn import o3
from e3nn.nn import Gate, FullyConnectedNet
from e3nn.math import soft_one_hot_linspace



# ============================================================================
# ===== ops  (merged verbatim) =====
# ============================================================================

def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
    """Native scatter with reduce in {'sum','mean','max'}. `index` is along `dim`."""
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0
    shape = list(src.shape); shape[dim] = dim_size
    view = [1] * src.dim(); view[dim] = -1
    idx_exp = index.view(view).expand_as(src).contiguous()  # dense contiguous index (cheap; safe everywhere)

    if reduce in ("sum", "add", "mean"):
        out = src.new_zeros(shape)
        out.scatter_add_(dim, idx_exp, src)
        if reduce == "mean":
            cnt = index.new_zeros(dim_size, dtype=src.dtype)
            cnt.scatter_add_(0, index, torch.ones_like(index, dtype=src.dtype))
            cnt = cnt.clamp(min=1)
            cview = [1] * src.dim(); cview[dim] = dim_size
            out = out / cnt.view(cview)
        return out
    elif reduce in ("max", "amax"):
        out = src.new_full(shape, float("-inf"))
        out.scatter_reduce_(dim, idx_exp, src, reduce="amax", include_self=True)
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        return out
    raise ValueError(f"unsupported reduce={reduce}")


def scatter_softmax(src, index, dim=0, dim_size=None):
    """Softmax over groups defined by `index` (src is typically 1-D edge scores)."""
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0
    mx = scatter(src, index, dim=dim, dim_size=dim_size, reduce="max")
    src = src - mx.index_select(dim, index)
    ex = src.exp()
    sm = scatter(ex, index, dim=dim, dim_size=dim_size, reduce="sum")
    return ex / (sm.index_select(dim, index) + 1e-16)


def knn(x, y, k, batch_x=None, batch_y=None):
    """For each point in `y`, indices of its k nearest points in `x` (same batch)."""
    device = x.device

    def _one(xc, yc, x_glob, y_glob):
        kk = min(k, xc.shape[0])
        if kk == 0:
            z = torch.empty(0, dtype=torch.long, device=device)
            return z, z
        d = torch.cdist(yc, xc)                              # [Qy, Nx]
        nn_idx = d.topk(kk, dim=1, largest=False).indices    # [Qy, kk]
        yi = y_glob.view(-1, 1).expand(-1, kk).reshape(-1)
        xi = x_glob[nn_idx.reshape(-1)]
        return yi, xi

    if batch_x is None:
        yi, xi = _one(x, y, torch.arange(x.shape[0], device=device),
                      torch.arange(y.shape[0], device=device))
        return torch.stack([yi, xi])

    rows_y, rows_x = [], []
    for b in torch.unique(batch_y):
        xm = (batch_x == b).nonzero(as_tuple=True)[0]
        ym = (batch_y == b).nonzero(as_tuple=True)[0]
        if xm.numel() == 0 or ym.numel() == 0:
            continue
        yi, xi = _one(x[xm], y[ym], xm, ym)
        rows_y.append(yi); rows_x.append(xi)
    return torch.stack([torch.cat(rows_y), torch.cat(rows_x)])


def knn_graph(x, k, batch=None, loop=False):
    """k-NN graph; returns [src, dst] with messages flowing src -> dst (same batch)."""
    device = x.device

    def _one(xc, glob):
        n = xc.shape[0]
        kk = min(k, n if loop else n - 1)
        if kk <= 0:
            return torch.empty(2, 0, dtype=torch.long, device=device)
        d = torch.cdist(xc, xc)
        if not loop:
            d.fill_diagonal_(float("inf"))
        nn_idx = d.topk(kk, dim=1, largest=False).indices    # [n, kk]
        dst = glob.view(-1, 1).expand(-1, kk).reshape(-1)     # query node i
        src = glob[nn_idx.reshape(-1)]                        # neighbour j
        return torch.stack([src, dst])

    if batch is None:
        return _one(x, torch.arange(x.shape[0], device=device))
    edges = [_one(x[(batch == b).nonzero(as_tuple=True)[0]],
                  (batch == b).nonzero(as_tuple=True)[0]) for b in torch.unique(batch)]
    return torch.cat(edges, dim=1)


# ============================================================================
# ===== irreps_layers  (merged verbatim) =====
# ============================================================================

# ──────────────────────────────────────────────────────────────────────────────
# Gate nonlinearity helper
# ──────────────────────────────────────────────────────────────────────────────
def make_gate(irreps_out):
    """Build an e3nn Gate whose OUTPUT irreps equal `irreps_out`.

    Scalars (l=0) pass through an activation; every l>0 ("gated") channel is
    scaled by a sigmoid'd scalar ("gate"). Only invariant scalars go through the
    nonlinearity, so equivariance is preserved.

    Returns the Gate module. `gate.irreps_in` tells the preceding Linear/TP what
    to produce; `gate.irreps_out == irreps_out`.
    """
    irreps_out = o3.Irreps(irreps_out)
    irreps_scalars = o3.Irreps([(mul, ir) for mul, ir in irreps_out if ir.l == 0])
    irreps_gated   = o3.Irreps([(mul, ir) for mul, ir in irreps_out if ir.l > 0])
    irreps_gates   = o3.Irreps([(mul, "0e") for mul, _ in irreps_gated])

    gate = Gate(
        irreps_scalars, [F.silu] * len(irreps_scalars),     # activated scalars
        irreps_gates,   [torch.sigmoid] * len(irreps_gates),  # gates for l>0
        irreps_gated,                                          # l>0 channels
    )
    return gate


def _edge_geometry(pos, edge_index, irreps_sh, n_basis, r_max):
    """Shared per-edge geometry: relative vectors -> (spherical harmonics, radial basis)."""
    src, dst = edge_index
    rel = pos[dst] - pos[src]                      # equivariant; translation-invariant
    length = rel.norm(dim=1)
    sh = o3.spherical_harmonics(irreps_sh, rel, normalize=True, normalization="component")
    radial = soft_one_hot_linspace(
        length, 0.0, r_max, n_basis, basis="smooth_finite", cutoff=True
    )
    return sh, radial


# ──────────────────────────────────────────────────────────────────────────────
# Equivariant convolution  (GConvSE3 analogue)
# ──────────────────────────────────────────────────────────────────────────────
class EquivariantConv(nn.Module):
    """msg = TP(x_src, SH(rel)) with per-edge radial weights; mean-aggregate; gate.

    A learnable self-connection (o3.Linear on the receiver's own features) acts
    as the residual/skip so isolated nodes still update.
    """
    def __init__(self, irreps_in, irreps_out, irreps_sh="1x0e + 1x1o",
                 n_basis=8, radial_hidden=32, r_max=8.0):
        super().__init__()
        self.irreps_in  = o3.Irreps(irreps_in)
        self.irreps_sh  = o3.Irreps(irreps_sh)
        self.n_basis = n_basis
        self.r_max = r_max

        self.gate = make_gate(irreps_out)
        self.tp = o3.FullyConnectedTensorProduct(
            self.irreps_in, self.irreps_sh, self.gate.irreps_in, shared_weights=False)
        self.fc = FullyConnectedNet([n_basis, radial_hidden, self.tp.weight_numel], F.silu)
        self.sc = o3.Linear(self.irreps_in, self.gate.irreps_in)   # self-connection / skip
        self.irreps_out = self.gate.irreps_out

    def forward(self, x, pos, edge_index):
        src, dst = edge_index
        sh, radial = _edge_geometry(pos, edge_index, self.irreps_sh, self.n_basis, self.r_max)
        msg = self.tp(x[src], sh, self.fc(radial))             # [E, gate.irreps_in.dim]
        agg = scatter(msg, dst, dim=0, dim_size=x.shape[0], reduce="mean")
        return self.gate(agg + self.sc(x))


# ──────────────────────────────────────────────────────────────────────────────
# Equivariant attention  (GSE3Res analogue)
# ──────────────────────────────────────────────────────────────────────────────
class EquivariantAttention(nn.Module):
    """SE(3)-equivariant single-head attention.

        q_i   = Linear(x_i)                       (query, per node)
        k_ij  = TP(x_j, SH(rel_ij)) w_k           (key,   per edge)
        v_ij  = TP(x_j, SH(rel_ij)) w_v           (value, per edge)
        a_ij  = <q_i, k_ij>  via a learned bilinear -> 1x0e   (INVARIANT scalar)
        alpha = softmax_j(a_ij / sqrt(d))
        out_i = sum_j alpha_ij v_ij               (+ self-connection) -> gate

    The score is an `o3.FullyConnectedTensorProduct(key, key -> 1x0e)`: an output
    irrep of 0e is invariant by construction, so the attention weights are
    rotation-invariant and the aggregated value stays equivariant.

    `separable=True` swaps the per-edge tensor-product weights for a shared TP modulated by a
    per-edge, per-irrep radial gain (the form `EquivariantCrossAttention` already uses). The
    learned q.k attention — the interpretable part — is unchanged; what goes away is the
    `[E, weight_numel]` weight tensor, which at 8 neighbours over ~1.8k transcripts is 1.7 GB and
    made the encoder backward ~80% of a training step.
    """
    def __init__(self, irreps_in, irreps_out, irreps_key="16x0e + 8x1o",
                 irreps_sh="1x0e + 1x1o", n_basis=8, radial_hidden=32, r_max=8.0,
                 separable=False):
        super().__init__()
        self.irreps_in  = o3.Irreps(irreps_in)
        self.irreps_sh  = o3.Irreps(irreps_sh)
        self.irreps_key = o3.Irreps(irreps_key)
        self.n_basis = n_basis
        self.r_max = r_max
        self.separable = separable

        self.gate = make_gate(irreps_out)
        self.h_q  = o3.Linear(self.irreps_in, self.irreps_key)
        self.tp_k = o3.FullyConnectedTensorProduct(
            self.irreps_in, self.irreps_sh, self.irreps_key, shared_weights=separable)
        self.tp_v = o3.FullyConnectedTensorProduct(
            self.irreps_in, self.irreps_sh, self.gate.irreps_in, shared_weights=separable)
        n_k = sum(m for m, _ in self.irreps_key) if separable else self.tp_k.weight_numel
        n_v = sum(m for m, _ in self.gate.irreps_in) if separable else self.tp_v.weight_numel
        self.fc_k = FullyConnectedNet([n_basis, radial_hidden, n_k], F.silu)
        self.fc_v = FullyConnectedNet([n_basis, radial_hidden, n_v], F.silu)
        if separable:
            self.register_buffer("kdims", _irrep_copy_dims(self.irreps_key), persistent=False)
            self.register_buffer("vdims", _irrep_copy_dims(self.gate.irreps_in), persistent=False)
        # learned invariant bilinear score  <q, k> -> scalar
        self.dot  = o3.FullyConnectedTensorProduct(
            self.irreps_key, self.irreps_key, o3.Irreps("1x0e"), shared_weights=True)
        self.sc   = o3.Linear(self.irreps_in, self.gate.irreps_in)   # self-connection
        self.scale = self.irreps_key.dim ** 0.5
        self.irreps_out = self.gate.irreps_out

    def forward(self, x, pos, edge_index):
        src, dst = edge_index
        sh, radial = _edge_geometry(pos, edge_index, self.irreps_sh, self.n_basis, self.r_max)
        q = self.h_q(x)                                        # [N, key.dim]
        if self.separable:
            k = self.tp_k(x[src], sh) * torch.repeat_interleave(self.fc_k(radial), self.kdims, dim=1)
            v = self.tp_v(x[src], sh) * torch.repeat_interleave(self.fc_v(radial), self.vdims, dim=1)
        else:
            k = self.tp_k(x[src], sh, self.fc_k(radial))       # [E, key.dim]
            v = self.tp_v(x[src], sh, self.fc_v(radial))       # [E, gate.irreps_in.dim]

        score = self.dot(q[dst], k).squeeze(-1) / self.scale   # [E]  invariant
        alpha = scatter_softmax(score, dst, dim=0)             # softmax over incoming edges
        out = scatter(alpha.unsqueeze(-1) * v, dst, dim=0,
                      dim_size=x.shape[0], reduce="sum")
        return self.gate(out + self.sc(x))


def _irrep_copy_dims(irreps):
    """Per-irrep-copy dimension list (len = num_irreps): expands per-irrep radial gains
    to the full feature dim via repeat_interleave. Matches e3nn's mul-major layout."""
    return torch.tensor([ir.dim for mul, ir in o3.Irreps(irreps) for _ in range(mul)])


# ============================================================================
# ===== encoder  (merged verbatim) =====
# ============================================================================

class AllSetUpdate(nn.Module):
    """Equivariant gene-hyperedge mixing (node -> hyperedge -> node).

    Pure linear maps + mean pooling over the incidence structure, so it is
    equivariant without needing geometry. Gives every transcript its gene's
    pooled context. `he_index` is [2, P]: row0 = node id, row1 = hyperedge id.
    """
    def __init__(self, irreps):
        super().__init__()
        irreps = o3.Irreps(irreps)
        self.gate     = make_gate(irreps)
        self.lin_n2e  = o3.Linear(irreps, irreps)               # node -> hyperedge message
        self.lin_e2n  = o3.Linear(irreps, self.gate.irreps_in)  # hyperedge -> node message
        self.skip     = o3.Linear(irreps, self.gate.irreps_in)  # residual
        self.irreps_out = self.gate.irreps_out

    def forward(self, x, he_index, n_he):
        node_idx, he_idx = he_index
        he   = scatter(self.lin_n2e(x)[node_idx], he_idx, dim=0, dim_size=n_he, reduce="mean")
        back = self.lin_e2n(he)[he_idx]                                       # per incidence
        agg  = scatter(back, node_idx, dim=0, dim_size=x.shape[0], reduce="mean")
        return self.gate(agg + self.skip(x))


class EncoderLayer(nn.Module):
    """k-NN equivariant attention, optionally followed by a gene-hyperedge AllSet update.
    use_hyperedge=False -> a pure SE(3)-Transformer layer (attention only)."""
    def __init__(self, irreps, irreps_key, irreps_sh, n_basis, radial_hidden, r_max, use_hyperedge=True,
                 separable=False):
        super().__init__()
        self.geom   = EquivariantAttention(irreps, irreps, irreps_key, irreps_sh,
                                           n_basis, radial_hidden, r_max, separable=separable)
        self.allset = AllSetUpdate(irreps) if use_hyperedge else None

    def forward(self, x, pos, knn_edge, he_index, n_he):
        x = self.geom(x, pos, knn_edge)            # local geometry (k-NN equivariant attention)
        if self.allset is not None:
            x = self.allset(x, he_index, n_he)     # gene-level context (hyperedges)
        return x


class NodeInit(nn.Module):
    """Gene embedding -> node scalars; one EquivariantConv seeds l>0 features from geometry.

    `geom=False` drops that convolution, so the encoder passes no messages at all and each
    transcript carries only its own gene embedding (l>0 channels stay exactly zero). All geometry
    then enters through the decoder's gather. This is the encoder ablation."""
    def __init__(self, num_genes, d_gene, irreps_node, irreps_sh, n_basis, radial_hidden, r_max,
                 geom=True):
        super().__init__()
        self.gene_emb = nn.Embedding(num_genes, d_gene)
        self.lin_in   = o3.Linear(o3.Irreps(f"{d_gene}x0e"), o3.Irreps(irreps_node))
        self.init_conv = (EquivariantConv(irreps_node, irreps_node, irreps_sh,
                                          n_basis, radial_hidden, r_max) if geom else None)

    def forward(self, gene_ids, pos, knn_edge):
        x = self.lin_in(self.gene_emb(gene_ids))   # l>0 channels start at zero
        return x if self.init_conv is None else self.init_conv(x, pos, knn_edge)


class TranscriptEncoder(nn.Module):
    """SE(3)-equivariant transcript encoder, two flavors:
      model_type='hypergraph' : k-NN equivariant attention + gene-hyperedge AllSet per layer (default).
      model_type='transformer': pure k-NN equivariant attention, NO hyperedges — the e3nn port of
                                the SE(3)-Transformer (Previous_Codes/ours_se3_model.py).
    Both share NodeInit and (downstream) the implicit decoder, so it's a clean ablation."""
    def __init__(self, num_genes=500, d_gene=64,
                 irreps_node="64x0e + 16x1o", irreps_key="16x0e + 8x1o",
                 irreps_sh="1x0e + 1x1o", n_layers=3, k=8,
                 n_basis=8, radial_hidden=32, r_max=8.0, model_type="hypergraph", separable=False):
        super().__init__()
        assert model_type in ("hypergraph", "transformer"), model_type
        self.k = k
        self.model_type = model_type
        use_he = (model_type == "hypergraph")   # 'transformer' -> pure attention encoder
        self.irreps_node = o3.Irreps(irreps_node)
        self.node_init = NodeInit(num_genes, d_gene, irreps_node, irreps_sh,
                                  n_basis, radial_hidden, r_max, geom=(n_layers > 0))
        self.layers = nn.ModuleList([
            EncoderLayer(irreps_node, irreps_key, irreps_sh, n_basis, radial_hidden, r_max,
                         use_hyperedge=use_he, separable=separable)
            for _ in range(n_layers)
        ])

    def forward(self, gene_ids, pos, batch, he_index, n_he):
        knn_edge = knn_graph(pos, k=self.k, batch=batch, loop=False)
        x = self.node_init(gene_ids, pos, knn_edge)
        for layer in self.layers:
            x = layer(x, pos, knn_edge, he_index, n_he)
        return x


HypergraphEncoder = TranscriptEncoder   # backward-compat alias


# ============================================================================
# ===== decoder  (merged verbatim) =====
# ============================================================================

class ImplicitDecoder(nn.Module):
    def __init__(self, irreps_node="64x0e + 16x1o", irreps_hidden="64x0e + 16x1o",
                 irreps_sh="1x0e + 1x1o", k=8, n_basis=8, radial_hidden=32, r_max=16.0,
                 chunk_size=8192):
        super().__init__()
        self.irreps_node = o3.Irreps(irreps_node)
        self.irreps_sh   = o3.Irreps(irreps_sh)
        self.k = k
        self.n_basis = n_basis
        self.r_max = r_max
        self.chunk_size = chunk_size

        self.gate = make_gate(irreps_hidden)
        # SHARED-weight TP (no per-edge weight tensor)
        self.tp = o3.FullyConnectedTensorProduct(
            self.irreps_node, self.irreps_sh, self.gate.irreps_in, shared_weights=True)
        # per-edge, per-irrep radial gain: one invariant scalar per irrep copy
        irreps_out = self.gate.irreps_in
        self.num_irreps = sum(mul for mul, _ in irreps_out)
        self.fc = FullyConnectedNet([n_basis, radial_hidden, self.num_irreps], F.silu)
        # how many feature components each per-irrep gain must expand over
        irrep_dims = []
        for mul, ir in irreps_out:
            irrep_dims += [ir.dim] * mul
        self.register_buffer("irrep_dims", torch.tensor(irrep_dims), persistent=False)
        self.readout = o3.Linear(self.gate.irreps_out, o3.Irreps("1x0e"))

    def _decode_chunk(self, node_feat, node_pos, node_batch, query_pos, query_batch):
        Q = query_pos.shape[0]
        assign = knn(node_pos, query_pos, self.k, batch_x=node_batch, batch_y=query_batch)
        qi, sj = assign[0], assign[1]
        rel = query_pos[qi] - node_pos[sj]                  # relative -> equivariant
        length = rel.norm(dim=1)

        sh = o3.spherical_harmonics(self.irreps_sh, rel, normalize=True, normalization="component")
        msg = self.tp(node_feat[sj], sh)                    # [E, hidden]  shared weights
        # per-edge, per-irrep radial gain (invariant scalars), expanded to feature dim
        gains = self.fc(soft_one_hot_linspace(length, 0.0, self.r_max, self.n_basis,
                                              basis="smooth_finite", cutoff=True))  # [E, num_irreps]
        msg = msg * torch.repeat_interleave(gains, self.irrep_dims, dim=1)

        # inverse-distance weights, normalised per query
        w = 1.0 / (length + 1e-4)
        w = w / (scatter(w, qi, dim=0, dim_size=Q, reduce="sum")[qi] + 1e-9)
        agg = scatter(w.unsqueeze(-1) * msg, qi, dim=0, dim_size=Q, reduce="sum")
        return self.readout(self.gate(agg)).squeeze(-1)     # [Q] occupancy logit

    def forward(self, node_feat, node_pos, node_batch, query_pos, query_batch):
        Q = query_pos.shape[0]
        if Q <= self.chunk_size:
            return self._decode_chunk(node_feat, node_pos, node_batch, query_pos, query_batch)
        out = [self._decode_chunk(node_feat, node_pos, node_batch,
                                  query_pos[s:s + self.chunk_size],
                                  query_batch[s:s + self.chunk_size])
               for s in range(0, Q, self.chunk_size)]
        return torch.cat(out, dim=0)


# ============================================================================
# ===== grid decoder  (2026-08) =====
# ============================================================================

class SteerableConv3d(nn.Module):
    """3x3x3 grid convolution whose kernel is CONSTRAINED to the SE(3)-steerable basis.

    A plain `nn.Conv3d` learns 27 free matrices, one per voxel offset, so rotating the feature
    field does not rotate the response — that is exactly what costs equivariance. Here the tap for
    offset d is generated as `TP(., Y(-d_hat))` with weights shared across every offset of the same
    length, i.e. the kernel is a sum of spherical harmonics with a per-shell radial weight. It
    therefore rotates with the field by construction.

    Equivariance is EXACT under the 24 rotations that map a cubic lattice onto itself (the
    octahedral group), and steerable-by-construction for general SO(3) up to the lattice sampling
    — the same discretisation limit the voxel target itself already imposes.

    The kernel is assembled once per forward into a dense [C_out, C_in, 3, 3, 3] tensor and applied
    with `F.conv3d`, so at run time it costs what a plain Conv3d costs. Building it is 26 x C_in
    tensor-product evaluations, which is negligible.
    """
    def __init__(self, irreps_in, irreps_out, irreps_sh="1x0e + 1x1o + 1x2e"):
        super().__init__()
        self.irreps_in, self.irreps_out = o3.Irreps(irreps_in), o3.Irreps(irreps_out)
        self.irreps_sh = o3.Irreps(irreps_sh)
        off = torch.tensor([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1)
                            for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)], dtype=torch.float32)
        # the tap at offset d reads the source voxel i+d, so the edge vector is (target - source) = -d
        self.register_buffer("sh_off", o3.spherical_harmonics(
            self.irreps_sh, -off, normalize=True, normalization="component"), persistent=False)
        shells, inv = torch.unique(off.norm(dim=1).round(decimals=4), return_inverse=True)
        self.register_buffer("shell_idx", inv, persistent=False)
        self.register_buffer("slot", (off.long() + 1), persistent=False)      # kernel index of each tap
        self.tp = o3.FullyConnectedTensorProduct(self.irreps_in, self.irreps_sh, self.irreps_out,
                                                 shared_weights=False)
        self.weight = nn.Parameter(torch.randn(len(shells), self.tp.weight_numel) / len(off) ** 0.5)
        self.sc = o3.Linear(self.irreps_in, self.irreps_out)                  # the d = 0 tap

    def _kernel(self, device, dtype):
        ci, co = self.irreps_in.dim, self.irreps_out.dim
        eye = torch.eye(ci, device=device, dtype=dtype)
        n = self.sh_off.shape[0]
        # pushing the identity through the TP yields each tap's dense [C_in, C_out] matrix
        m = self.tp(eye.unsqueeze(0).expand(n, ci, ci).reshape(n * ci, ci),
                    self.sh_off.to(dtype).repeat_interleave(ci, dim=0),
                    self.weight[self.shell_idx].to(dtype).repeat_interleave(ci, dim=0)).view(n, ci, co)
        k = torch.zeros(co, ci, 3, 3, 3, device=device, dtype=dtype)
        k[:, :, self.slot[:, 0], self.slot[:, 1], self.slot[:, 2]] = m.permute(2, 1, 0)
        k[:, :, 1, 1, 1] = self.sc(eye).T
        return k

    def forward(self, x):                                    # [B, C_in, D, H, W]
        return F.conv3d(x, self._kernel(x.device, x.dtype), padding=1)


class _SteerableBlock(nn.Module):
    """Residual steerable conv + gate. No GroupNorm — normalising per channel would mix irrep
    components and break equivariance."""
    def __init__(self, irreps, irreps_sh):
        super().__init__()
        self.gate = make_gate(irreps)
        self.conv = SteerableConv3d(irreps, self.gate.irreps_in, irreps_sh)

    def forward(self, x):
        h = self.conv(x)
        b, c, d, hh, w = h.shape
        h = self.gate(h.permute(0, 2, 3, 4, 1).reshape(-1, c))
        return x + h.view(b, d, hh, w, -1).permute(0, 4, 1, 2, 3)


class GridDecoder(nn.Module):
    """Equivariant gather onto the voxel grid, then a coupled head.

    One change over `ImplicitDecoder`: the queries lie on a regular grid, so the head convolves
    over it and each voxel sees its neighbours, instead of every voxel logit being predicted
    independently.

    The gather aggregates BOTH per-query-normalised inverse-distance AND plain sum; the latter
    keeps the radial gains un-normalised so it decays with neighbour distance.

    Fully 3D and dataset-agnostic: no assumption about the z axis, so the same pipeline runs
    unchanged on Xenium and on MERFISH.

    EQUIVARIANCE. Every stage is equivariant, with no opt-out. Encoder and gather act on relative
    vectors only; the head generates its 3x3x3 kernel from `TP(., Y(-d))`
    with weights shared across offsets of equal length, so the kernel rotates with the field
    instead of being learned per offset. `check_equivariance.py` verifies the group membership.

    Note the coupled head is no longer an implicit decoder: a voxel's value depends on its
    neighbours, so it cannot be queried at arbitrary points or resolutions, only on the grid.
    """
    def __init__(self, irreps_node="96x0e + 24x1o + 12x2e", irreps_hidden="96x0e + 24x1o + 12x2e",
                 irreps_sh="1x0e + 1x1o + 1x2e", voxel_shape=(7, 28, 28),
                 k=8, n_basis=8, radial_hidden=32, r_max=14.0, width=64, cnn_blocks=3,
                 chunk_size=8192):
        super().__init__()
        self.irreps_node = o3.Irreps(irreps_node)
        self.irreps_sh = o3.Irreps(irreps_sh)
        self.voxel_shape = tuple(voxel_shape)
        self.k, self.n_basis, self.r_max, self.chunk_size = k, n_basis, r_max, chunk_size

        # ── (1) equivariant gather: shared TP modulated by a per-edge, per-irrep radial gain
        self.gate = make_gate(irreps_hidden)                     # parameter-free -> reused twice
        self.tp = o3.FullyConnectedTensorProduct(
            self.irreps_node, self.irreps_sh, self.gate.irreps_in, shared_weights=True)
        self.fc = FullyConnectedNet(
            [n_basis, radial_hidden, sum(m for m, _ in self.gate.irreps_in)], F.silu)
        self.register_buffer("gdims", _irrep_copy_dims(self.gate.irreps_in), persistent=False)

        # ── (2) head: the grid field stays as IRREPS and is refined by steerable convolutions,
        # so the spatial coupling costs no equivariance.
        self.irreps_grid = o3.Irreps(f"{width}x0e + {max(width//4,1)}x1o + {max(width//8,1)}x2e")
        irreps_cat = self.gate.irreps_out + self.gate.irreps_out
        self.pre_gate = make_gate(self.irreps_grid)
        self.pre = o3.Linear(irreps_cat, self.pre_gate.irreps_in)
        self.blocks = nn.ModuleList([_SteerableBlock(self.irreps_grid, self.irreps_sh)
                                     for _ in range(cnn_blocks)])
        self.out_lin = o3.Linear(self.irreps_grid, o3.Irreps("1x0e"))

    # ------------------------------------------------------------------ pieces
    def _gather(self, node_feat, node_pos, node_batch, query_pos, query_batch):
        """[Q, 2 x irreps_hidden] equivariant descriptor of each query's transcript neighbourhood."""
        Q = query_pos.shape[0]
        qi, sj = knn(node_pos, query_pos, self.k, batch_x=node_batch, batch_y=query_batch)
        rel = query_pos[qi] - node_pos[sj]
        length = rel.norm(dim=1)
        sh = o3.spherical_harmonics(self.irreps_sh, rel, normalize=True, normalization="component")
        radial = soft_one_hot_linspace(length, 0.0, self.r_max, self.n_basis,
                                       basis="smooth_finite", cutoff=True)
        msg = self.tp(node_feat[sj], sh) * torch.repeat_interleave(self.fc(radial), self.gdims, dim=1)
        w = 1.0 / (length + 1e-4)
        w = w / (scatter(w, qi, dim=0, dim_size=Q, reduce="sum")[qi] + 1e-9)
        idw = self.gate(scatter(w.unsqueeze(-1) * msg, qi, dim=0, dim_size=Q, reduce="sum"))
        # plain sum keeps the radial gains un-normalised, so it decays with neighbour distance
        tot = self.gate(scatter(msg, qi, dim=0, dim_size=Q, reduce="sum"))
        return torch.cat([idw, tot], dim=-1)

    # ------------------------------------------------------------------ forward
    def field(self, node_feat, node_pos, node_batch, query_pos, query_batch):
        """[B, C, D, H, W] steerable-head irreps field (self.irreps_grid), BEFORE the occupancy read-out.
        This is the coupled equivariant grid representation; `forward` is just `out_lin` applied to it.
        Reduce it per voxel to invariants (scalars + per-channel norms) for a spatially-resolved,
        orientation-independent descriptor the point/transcript embedding cannot give."""
        D, H, W = self.voxel_shape
        V = D * H * W
        B = query_pos.shape[0] // V

        gathered = torch.cat([
            self._gather(node_feat, node_pos, node_batch,
                         query_pos[s:s + self.chunk_size], query_batch[s:s + self.chunk_size])
            for s in range(0, query_pos.shape[0], self.chunk_size)], dim=0).view(B, V, -1)

        h = self.pre_gate(self.pre(gathered)).view(B, D, H, W, -1).permute(0, 4, 1, 2, 3)
        for blk in self.blocks:
            h = blk(h)
        return h                                            # [B, C, D, H, W]

    def forward(self, node_feat, node_pos, node_batch, query_pos, query_batch):
        h = self.field(node_feat, node_pos, node_batch, query_pos, query_batch)
        B = h.shape[0]
        h = h.permute(0, 2, 3, 4, 1).reshape(-1, h.shape[1])
        return self.out_lin(h).view(B, *self.voxel_shape)


# ============================================================================
# ===== model  (merged verbatim) =====
# ============================================================================

class CellReconModel(nn.Module):
    def __init__(self, num_genes=313, voxel_shape=(9, 50, 50), coord_scale=1.0,
                 d_gene=64, irreps_node="96x0e + 24x1o + 12x2e", irreps_key="24x0e + 12x1o + 6x2e",
                 irreps_hidden="96x0e + 24x1o + 12x2e", irreps_sh="1x0e + 1x1o + 1x2e",
                 n_layers=1, k_enc=8, k_dec=8, n_basis=8, radial_hidden=32,
                 r_max_enc=2.5, r_max_dec=None, model_type="hypergraph",
                 decoder_type=None, dec_width=64, cnn_blocks=3,
                 separable_attn=False, **legacy):
        super().__init__()
        # Options that were ablated and removed (coord_mode, use_ctx/ctx_stats, use_norm,
        # use_cnn, steerable, z_mode). Checkpoints
        # the removal record them, and their weights do not match this architecture — rebuild
        # those from ablation_snapshot/ instead of silently loading a different model.
        if legacy:
            raise TypeError(
                f"checkpoint uses removed options {sorted(legacy)}; it was trained with the code "
                f"in ablation_snapshot/ and cannot be rebuilt here. Evaluate it with "
                f"`cd ablation_snapshot && python eval.py <ckpt> ...`")
        # Architecture (2026-06): SHALLOW + NARROW; KEEP the per-edge attention — its LEARNED weights are
        # the interpretability we want (separable/convolution would trade that away). n_layers=1 keeps
        # each transcript's feature close to its own identity. k_enc=8 (kNN, NOT FC): per-edge FC weights
        # [E, weight_numel] don't scale to MERFISH (FC edges ~ N^2); kNN is linear (N*k). Narrow 96x0e:
        # the embedding is INPUT-limited (~57 transcripts) so width barely helps. A cleaner equivariant
        # block (e.g. unify on the decoder's separable conv) is DEFERRED. k_dec=8 kNN decoder.
        # full constructor config -> saved into checkpoints so eval/loading rebuilds
        # the EXACT architecture even if these defaults later change.
        # Radial cutoffs. r_max sets the span of the radial basis, i.e. the largest distance the
        # model can resolve; past it `soft_one_hot_linspace(cutoff=True)` is exactly zero and the
        # message vanishes. The right value is the ~99th percentile of the relevant edge-length
        # distribution, so at most 1% of edges are truncated.
        #
        #   ENCODER  transcript->transcript kNN edges. Scales as rho^(-1/3) with rho = transcripts
        #            per unit cell volume, so a constant 2.5 covers the datasets used here.
        #   DECODER  grid-query->transcript edges. Set by the crop size, so it is derived from
        #            voxel_shape as 0.85 x the grid half-diagonal rather than hardcoded.
        if r_max_dec is None:
            _d, _h, _w = voxel_shape
            r_max_dec = round(0.85 * 0.5 * math.sqrt(max(_d - 1, 0) ** 2 + max(_h - 1, 0) ** 2
                                                     + max(_w - 1, 0) ** 2), 1)

        # `model_type` selects the ENCODER flavor; `decoder_type` selects the decoder.
        if decoder_type is None:
            decoder_type = "implicit"
        self.cfg = dict(num_genes=num_genes, voxel_shape=tuple(voxel_shape), coord_scale=coord_scale,
                        d_gene=d_gene, irreps_node=irreps_node, irreps_key=irreps_key,
                        irreps_hidden=irreps_hidden, irreps_sh=irreps_sh, n_layers=n_layers,
                        k_enc=k_enc, k_dec=k_dec, n_basis=n_basis, radial_hidden=radial_hidden,
                        r_max_enc=r_max_enc, r_max_dec=r_max_dec, model_type=model_type,
                        decoder_type=decoder_type, dec_width=dec_width,
                        cnn_blocks=cnn_blocks, separable_attn=separable_attn)
        self.voxel_shape = tuple(voxel_shape)
        self.model_type = model_type
        self.decoder_type = decoder_type
        self.encoder = TranscriptEncoder(
            num_genes=num_genes, d_gene=d_gene, irreps_node=irreps_node,
            irreps_key=irreps_key, irreps_sh=irreps_sh, n_layers=n_layers,
            k=k_enc, n_basis=n_basis, radial_hidden=radial_hidden, r_max=r_max_enc,
            model_type=model_type, separable=separable_attn)
        if decoder_type == "grid":
            self.decoder = GridDecoder(
                irreps_node=irreps_node, irreps_hidden=irreps_hidden, irreps_sh=irreps_sh,
                voxel_shape=voxel_shape, k=k_dec, n_basis=n_basis, radial_hidden=radial_hidden,
                r_max=r_max_dec, width=dec_width, cnn_blocks=cnn_blocks)
        else:
            self.decoder = ImplicitDecoder(
                irreps_node=irreps_node, irreps_hidden=irreps_hidden, irreps_sh=irreps_sh,
                k=k_dec, n_basis=n_basis, radial_hidden=radial_hidden, r_max=r_max_dec)

        # Query grid = GT voxel centres in the (z,y,x) voxel-unit frame the data
        # is stored in: axis n -> linspace(-(n-1)/2, (n-1)/2, n). `coord_scale`
        # matches any extra normalisation applied to transcript positions.
        D, H, W = voxel_shape
        def axis(n):
            return torch.linspace(-(n - 1) / 2.0, (n - 1) / 2.0, n) / coord_scale
        grid = torch.stack(torch.meshgrid(axis(D), axis(H), axis(W), indexing="ij"),
                           dim=-1).reshape(-1, 3)
        self.register_buffer("query_grid", grid)            # [V, 3], V = D*H*W, (z,y,x)

    def encode(self, batch):
        """Run only the encoder. Returns:
            scal_tx : [N_transcripts, n_scalars]  invariant (type-0) per-transcript embedding
            cell    : [n_cells, n_scalars]        mean-pooled invariant cell embedding
        These are SE(3)-invariant, so they're orientation-independent cell-state descriptors.
        """
        node_feat = self.encoder(batch["gene_ids"], batch["pos"], batch["node_batch"],
                                 batch["he_index"], batch["n_he"])
        n_scalars = o3.Irreps(self.cfg["irreps_node"])[0].mul   # 0e block is first in the irreps
        scal_tx = node_feat[:, :n_scalars]
        cell = scatter(scal_tx, batch["node_batch"], dim=0,
                       dim_size=batch["n_cells"], reduce="mean")
        return scal_tx, cell

    def forward(self, batch):
        """batch dict: gene_ids[N], pos[N,3], node_batch[N], he_index[2,P], n_he, n_cells."""
        gene_ids   = batch["gene_ids"]
        pos        = batch["pos"]
        node_batch = batch["node_batch"]
        n_cells    = batch["n_cells"]

        node_feat = self.encoder(gene_ids, pos, node_batch, batch["he_index"], batch["n_he"])

        V = self.query_grid.shape[0]
        query_pos   = self.query_grid.repeat(n_cells, 1)                    # [n_cells*V, 3]
        query_batch = torch.arange(n_cells, device=pos.device).repeat_interleave(V)

        logits = self.decoder(node_feat, pos, node_batch, query_pos, query_batch)
        return logits.reshape(n_cells, *self.voxel_shape)
