"""ABAFormer (revision): stream-specific encoding -> bottleneck cross-stream fusion -> gated modality pooling.

Input is the identical 36-channel window every other model receives (z-scored eye | head | skeleton, NaN -> 0)
plus the per-frame stream-validity mask (B, T, 3) = [eye, head, skel]. Everything stream-specific is derived
inside the model, so input data, windows and normalisation are shared with v1 and all baselines:

  streams     eye (3) | head (3) | skel (10 joints x [xyz + velocity]) | gaze-head coupling (7, optional)
  coupling    computed from the *un-normalised* unit gaze vectors (the train z-score stats are loaded as buffers):
              e - h (3), e x h (3), angle(e, h) (1). Valid iff eye and head are valid. DREAM states all features
              share one Cartesian frame; checked empirically (|e|=|h|=1, median eye-in-head angle 20.7 deg).
  tokenizer   eye/head/coupling: Linear -> + depthwise Conv1d(k=5) ; skel: 2-layer GCN over the Kinect
              upper-body graph per frame, mean over joints -> Linear.  + sinusoidal PE + modality embedding.
              Frames where a stream is unobserved get that stream's learned [MISSING] token and are key-padded.
  intra       n_intra Transformer layers per stream (own weights, key_padding_mask from the stream mask).
  fusion      'bottleneck' (Nagrani et al. 2021): B shared fusion tokens; per layer every stream self-attends over
              [own tokens ; bottleneck], bottleneck <- mean over streams of their bottleneck outputs.
              'mult' (Tsai et al. 2019): pairwise directional cross-attention target <- each source.
              'none': no cross-stream interaction (late fusion).
  pooling     attention pooling over time per stream -> s_m ; 'gated': softmax gate over present streams
              (alpha saved for interpretation) ; 'mean': uniform average over present streams.
              h = sum_m alpha_m s_m  (+ concat mean(bottleneck) when fusion='bottleneck') -> MLP -> 3 logits.
  modality dropout (training only): each of eye/head/skel dropped with p, eye+head jointly with p_joint (one
              tracker), never all; a dropped stream's tokens are all [MISSING] and it gets no gate weight.
              coupling is dropped whenever eye or head is. `active_streams` (fixed subset, for the per-subset
              retraining of E3-i) and `eval_streams` (test-time removal, E3-ii) use the same mechanism, so every
              subset is evaluated at identical capacity and input dimensionality.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import JOINTS
from .v1 import SinusoidalPE

BASE_STREAMS = ["eye", "head", "skel"]
# Kinect upper-body graph over JOINTS order
_EDGES = [("head", "sholder_center"), ("sholder_center", "sholder_left"), ("sholder_center", "sholder_right"),
          ("sholder_left", "elbow_left"), ("sholder_right", "elbow_right"), ("elbow_left", "wrist_left"),
          ("elbow_right", "wrist_right"), ("wrist_left", "hand_left"), ("wrist_right", "hand_right")]


def _norm_adj() -> torch.Tensor:
    n = len(JOINTS)
    A = torch.eye(n)
    for a, b in _EDGES:
        i, j = JOINTS.index(a), JOINTS.index(b)
        A[i, j] = A[j, i] = 1.0
    d = A.sum(1).rsqrt()
    return d[:, None] * A * d[None, :]


class SeqTokenizer(nn.Module):
    """Linear -> + depthwise temporal Conv1d (k=5)."""

    def __init__(self, c_in, d, k=5):
        super().__init__()
        self.lin = nn.Linear(c_in, d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):  # (B,T,c)
        h = self.lin(x)
        h = h + F.gelu(self.dw(h.transpose(1, 2)).transpose(1, 2))
        return self.norm(h)


class SkeletonGCN(nn.Module):
    """Per-frame spatial graph encoder: joint embedding + 2 GCN layers over the normalised Kinect adjacency,
    mean over joints -> d. 'linear' variant (ablation g): Linear on the flattened joints."""

    def __init__(self, c_joint, d, hidden=64, kind="gcn", k=5):
        super().__init__()
        self.kind = kind
        n = len(JOINTS)
        if kind == "gcn":
            self.register_buffer("A", _norm_adj())
            self.joint_emb = nn.Parameter(torch.zeros(n, hidden))
            self.inp = nn.Linear(c_joint, hidden)
            self.g1, self.g2 = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
            self.n1, self.n2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
            self.out = nn.Linear(hidden, d)
        else:
            self.out = nn.Linear(n * c_joint, d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):  # (B,T,J,c)
        if self.kind == "gcn":
            h = self.inp(x) + self.joint_emb
            h = self.n1(h + F.gelu(self.g1(torch.einsum("ij,btjc->btic", self.A, h))))
            h = self.n2(h + F.gelu(self.g2(torch.einsum("ij,btjc->btic", self.A, h))))
            h = self.out(h.mean(2))
        else:
            h = self.out(x.flatten(2))
        h = h + F.gelu(self.dw(h.transpose(1, 2)).transpose(1, 2))
        return self.norm(h)


def _layer(d, nhead, ffn, dropout):
    return nn.TransformerEncoderLayer(d, nhead, ffn, dropout, batch_first=True, norm_first=True, activation="gelu")


class GroupedEncoderLayer(nn.Module):
    """M pre-norm Transformer encoder layers with *separate weights per stream*, executed as one batched op.
    Mathematically identical to M independent nn.TransformerEncoderLayer(norm_first=True, gelu); the streams
    are folded into the batch for attention and the per-stream projections are batched einsums."""

    def __init__(self, M, d, nhead, ffn, dropout):
        super().__init__()
        self.M, self.d, self.h = M, d, nhead
        init = lambda *shape: nn.Parameter(torch.empty(*shape))
        self.w_qkv, self.b_qkv = init(M, d, 3 * d), nn.Parameter(torch.zeros(M, 3 * d))
        self.w_o, self.b_o = init(M, d, d), nn.Parameter(torch.zeros(M, d))
        self.w_1, self.b_1 = init(M, d, ffn), nn.Parameter(torch.zeros(M, ffn))
        self.w_2, self.b_2 = init(M, ffn, d), nn.Parameter(torch.zeros(M, d))
        self.ln1_w, self.ln1_b = nn.Parameter(torch.ones(M, d)), nn.Parameter(torch.zeros(M, d))
        self.ln2_w, self.ln2_b = nn.Parameter(torch.ones(M, d)), nn.Parameter(torch.zeros(M, d))
        for w in (self.w_qkv, self.w_o, self.w_1, self.w_2):
            for m in range(M):
                nn.init.xavier_uniform_(w.data[m].T)
        self.p = dropout
        self.drop = nn.Dropout(dropout)

    def _ln(self, x, w, b):  # x (B,M,L,d)
        return F.layer_norm(x, (self.d,)) * w[None, :, None] + b[None, :, None]

    def forward(self, x, kpm):  # x (B,M,L,d), kpm (B,M,L) True = ignore
        B, M, L, d = x.shape
        h = self._ln(x, self.ln1_w, self.ln1_b)
        qkv = torch.einsum("bmld,mde->bmle", h, self.w_qkv) + self.b_qkv[None, :, None]
        qkv = qkv.reshape(B * M, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)  # 3,(BM),H,L,dh
        attn_mask = (~kpm).reshape(B * M, 1, 1, L)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask,
                                           dropout_p=self.p if self.training else 0.0)
        a = a.transpose(1, 2).reshape(B, M, L, d)
        a = torch.einsum("bmld,mde->bmle", a, self.w_o) + self.b_o[None, :, None]
        x = x + self.drop(a)
        h = self._ln(x, self.ln2_w, self.ln2_b)
        h = F.gelu(torch.einsum("bmld,mdf->bmlf", h, self.w_1) + self.b_1[None, :, None])
        h = torch.einsum("bmlf,mfd->bmld", self.drop(h), self.w_2) + self.b_2[None, :, None]
        return x + self.drop(h)


class CrossAttnBlock(nn.Module):
    """MulT-style: target stream attends to each other stream (directional), summed, then FFN."""

    def __init__(self, d, nhead, ffn, dropout, n_streams):
        super().__init__()
        self.att = nn.ModuleList([nn.ModuleList([nn.MultiheadAttention(d, nhead, dropout, batch_first=True)
                                                 if j != i else nn.Identity() for j in range(n_streams)])
                                  for i in range(n_streams)])
        self.nq = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_streams)])
        self.nk = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_streams)])
        self.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout),
                                               nn.Linear(ffn, d), nn.Dropout(dropout)) for _ in range(n_streams)])
        self.drop = nn.Dropout(dropout)

    def forward(self, hs, kpms, present):  # lists of (B,T,d), (B,T) bool pad, (B,M) bool
        out = []
        kv = [self.nk[j](hs[j]) for j in range(len(hs))]
        for i, h in enumerate(hs):
            q, acc, cnt = self.nq[i](h), 0, 0
            for j in range(len(hs)):
                if j == i:
                    continue
                a, _ = self.att[i][j](q, kv[j], kv[j], key_padding_mask=kpms[j], need_weights=False)
                w = present[:, j].float()[:, None, None]  # an absent source contributes nothing
                acc, cnt = acc + a * w, cnt + w
            h = h + self.drop(acc / cnt.clamp(min=1.0))
            out.append(h + self.ff[i](h))
        return out


class ABAFormer(nn.Module):
    uses_mask = True

    def __init__(self, input_dim=36, d_model=64, nhead=4, dim_feedforward=128, dropout=0.1, num_classes=3,
                 n_intra=2, n_fusion=2, n_bottleneck=4, fusion="bottleneck", pooling="gated", coupling=True,
                 skel_encoder="gcn", skel_velocity=True, gcn_hidden=64, modality_dropout=0.15,
                 joint_eyehead_dropout=0.05, active_streams=None, eval_streams=None, head_hidden=64):
        super().__init__()
        assert input_dim == 36, "ABAFormer expects the full 36-channel window (absent streams are masked)"
        self.streams = BASE_STREAMS + (["coupling"] if coupling else [])
        M, d = len(self.streams), d_model
        self.d, self.M, self.fusion, self.pooling = d, M, fusion, pooling
        self.p_drop, self.p_joint = modality_dropout, joint_eyehead_dropout
        self.skel_velocity = skel_velocity
        self.active_streams = list(active_streams) if active_streams else None
        self.eval_streams = list(eval_streams) if eval_streams else None
        # train-set z-score stats of the 6 gaze channels (set by set_norm_stats) to recover unit vectors
        self.register_buffer("gaze_mean", torch.zeros(6))
        self.register_buffer("gaze_std", torch.ones(6))

        tok = {"eye": SeqTokenizer(3, d), "head": SeqTokenizer(3, d),
               "skel": SkeletonGCN(6 if skel_velocity else 3, d, gcn_hidden, skel_encoder)}
        if coupling:
            tok["coupling"] = SeqTokenizer(7, d)
        self.tok = nn.ModuleDict(tok)
        self.pe = SinusoidalPE(d)
        self.mod_emb = nn.Parameter(torch.zeros(M, d))
        self.missing = nn.Parameter(torch.zeros(M, d))
        nn.init.normal_(self.mod_emb, std=0.02)
        nn.init.normal_(self.missing, std=0.02)
        self.intra = nn.ModuleList([GroupedEncoderLayer(M, d, nhead, dim_feedforward, dropout) for _ in range(n_intra)])
        if fusion == "bottleneck":
            self.bn = nn.Parameter(torch.randn(n_bottleneck, d) * 0.02)
            self.fuse = nn.ModuleList([GroupedEncoderLayer(M, d, nhead, dim_feedforward, dropout)
                                       for _ in range(n_fusion)])
        elif fusion == "mult":
            self.fuse = nn.ModuleList([CrossAttnBlock(d, nhead, dim_feedforward, dropout, M) for _ in range(n_fusion)])
        elif fusion != "none":
            raise ValueError(fusion)
        self.final_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(M)])
        self.att_pool = nn.ModuleList([nn.Linear(d, 1) for _ in range(M)])
        if pooling == "gated":
            self.gate = nn.Sequential(nn.Linear(M * d, d), nn.GELU(), nn.Linear(d, M))
        h_in = 2 * d if fusion == "bottleneck" else d
        self.head = nn.Sequential(nn.Linear(h_in, head_hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, num_classes))

    # ------------------------------------------------------------------ #
    def set_norm_stats(self, mean, std):
        """Called by the experiment runner with the train-only z-score stats of the 36 channels."""
        self.gaze_mean.copy_(torch.as_tensor(mean[:6], dtype=torch.float32))
        self.gaze_std.copy_(torch.as_tensor(std[:6], dtype=torch.float32))

    def _stream_inputs(self, x, mask):
        B, T, _ = x.shape
        eye, head, skel = x[..., 0:3], x[..., 3:6], x[..., 6:36].reshape(B, T, len(JOINTS), 3)
        valid = {"eye": mask[..., 0], "head": mask[..., 1], "skel": mask[..., 2]}
        if self.skel_velocity:
            v = torch.zeros_like(skel)
            v[:, 1:] = skel[:, 1:] - skel[:, :-1]
            ok = (valid["skel"][:, 1:] & valid["skel"][:, :-1]).float()[..., None, None]
            v[:, 1:] = v[:, 1:] * ok
            skel = torch.cat([skel, v], -1)
        inp = {"eye": eye, "head": head, "skel": skel}
        if "coupling" in self.streams:
            raw = x[..., 0:6] * self.gaze_std + self.gaze_mean
            e = F.normalize(raw[..., 0:3], dim=-1)
            h = F.normalize(raw[..., 3:6], dim=-1)
            cosang = (e * h).sum(-1, keepdim=True).clamp(-1 + 1e-6, 1 - 1e-6)
            c = torch.cat([e - h, torch.cross(e, h, dim=-1), torch.acos(cosang)], -1)
            cv = valid["eye"] & valid["head"]
            inp["coupling"] = c * cv[..., None].float()
            valid["coupling"] = cv
        return inp, valid

    def _present(self, B, device):
        """(B, M) bool: which streams are available to each sample (subset config + modality dropout)."""
        keep = torch.ones(B, self.M, dtype=torch.bool, device=device)
        fixed = self.active_streams
        if not self.training and self.eval_streams is not None:
            fixed = self.eval_streams
        if fixed is not None:
            for i, s in enumerate(BASE_STREAMS):
                if s not in fixed:
                    keep[:, i] = False
        if self.training and self.p_drop > 0:
            drop = torch.rand(B, 3, device=device) < self.p_drop
            if self.p_joint > 0:
                je = torch.rand(B, device=device) < self.p_joint
                drop[:, 0] |= je
                drop[:, 1] |= je
            cand = keep[:, :3] & ~drop
            none_left = ~cand.any(1) & keep[:, :3].any(1)
            if none_left.any():  # never drop every stream: restore one available stream at random
                r = torch.rand(int(none_left.sum()), 3, device=device).masked_fill(~keep[none_left, :3], -1)
                cand[none_left] = F.one_hot(r.argmax(1), 3).bool()
            keep[:, :3] = cand
        if "coupling" in self.streams:
            keep[:, 3] = keep[:, 0] & keep[:, 1]
        return keep

    def forward(self, x, mask):
        B, T, _ = x.shape
        inp, valid = self._stream_inputs(x, mask)
        present = self._present(B, x.device)
        hs, kpms = [], []
        for i, s in enumerate(self.streams):
            v = valid[s] & present[:, i:i + 1]                                   # (B,T) usable frames
            h = self.tok[s](inp[s])
            h = torch.where(v[..., None], h, self.missing[i].expand_as(h))
            hs.append(self.pe(h) + self.mod_emb[i])
            kpms.append(~v & v.any(1, keepdim=True))  # a stream with no usable frame attends over its [MISSING] tokens
        H, K = torch.stack(hs, 1), torch.stack(kpms, 1)                          # (B,M,T,d), (B,M,T)
        for layer in self.intra:
            H = layer(H, K)

        bn = None
        if self.fusion == "bottleneck":
            nb = self.bn.shape[0]
            bn = self.bn.expand(B, -1, -1)
            Kb = torch.cat([K, torch.zeros(B, self.M, nb, dtype=torch.bool, device=x.device)], 2)
            pf = present.float()
            for layer in self.fuse:
                Z = layer(torch.cat([H, bn[:, None].expand(-1, self.M, -1, -1)], 2), Kb)
                H, st = Z[:, :, :T], Z[:, :, T:]                                 # st (B,M,nb,d)
                # bottleneck update: mean over the streams present for this sample (absent streams carry only
                # [MISSING] tokens and are excluded, so they cannot inject information)
                bn = (st * pf[:, :, None, None]).sum(1) / pf.sum(1).clamp(min=1)[:, None, None]
            hs = list(H.unbind(1))
        elif self.fusion == "mult":
            hs = list(H.unbind(1))
            for blk in self.fuse:
                hs = blk(hs, kpms, present)
        else:
            hs = list(H.unbind(1))

        pooled = []
        for i in range(self.M):
            h = self.final_norm[i](hs[i])
            sc = self.att_pool[i](h).squeeze(-1).masked_fill(kpms[i], float("-inf"))
            pooled.append((torch.softmax(sc, 1)[..., None] * h).sum(1))
        S = torch.stack(pooled, 1)                                               # (B,M,d)
        if self.pooling == "gated":
            g = self.gate(S.flatten(1))
        else:
            g = torch.zeros(B, self.M, device=x.device)
        alpha = torch.softmax(g.masked_fill(~present, float("-inf")), 1)
        z = (alpha[..., None] * S).sum(1)
        if bn is not None:
            z = torch.cat([z, bn.mean(1)], -1)
        logits = self.head(z)
        return logits, {"alpha": alpha, "present": present}


def build(mcfg: dict, input_dim: int) -> nn.Module:
    kw = {k: v for k, v in mcfg.items() if k != "name"}
    return ABAFormer(input_dim=input_dim, **kw)
