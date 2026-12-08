from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import torch
from torch import nn

MODALITIES = ("v", "t", "a")


@dataclass
class ModelConfig:
    hidden: int = 192
    bottleneck: int = 64
    relation_dim: int = 64
    relation_hidden: int = 128
    fusion_hidden: int = 256
    gate_floor: float = 0.1
    purification: bool = True
    relation_conditioning: bool = True
    fusion: str = "relation"
    use_audio: bool = True
    purifier_gate: bool = True
    relation_prior: bool = False
    relation_residual_bound: float = 1.0


def mlp(din, hidden, dout):
    return nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, dout))


def factorized_relation_prior(pv, pt):
    """Aggregate the nine V/T valence combinations into four relations."""
    same = (pv * pt).sum(-1)
    neutral = pv[:, 1] * (pt[:, 0] + pt[:, 2]) + pt[:, 1] * (pv[:, 0] + pv[:, 2])
    return torch.stack([same, neutral, pv[:, 0] * pt[:, 2], pv[:, 2] * pt[:, 0]], -1)


class Purifier(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.residual = nn.Linear(bottleneck, dim, bias=False)
        self.gate = nn.Linear(bottleneck, dim)
        nn.init.normal_(self.residual.weight, std=0.001)
        nn.init.constant_(self.gate.bias, -2)

    def forward(self, x, use_gate=True):
        h = torch.nn.functional.gelu(self.down(x))
        gate = self.gate(h).sigmoid() if use_gate else torch.ones_like(x)
        return x - gate * self.residual(h), gate


class RPDR(nn.Module):
    """AVT affect recognition with a visual-textual relation head.

    Deterministic layers support paired response comparisons.
    """

    def __init__(self, dims, config=None):
        super().__init__()
        self.config = (
            config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        )
        c = self.config
        if set(dims) != set(MODALITIES) or min(dims.values()) < 1:
            raise ValueError("dims must contain positive v/t/a dimensions")
        if not 0 <= c.gate_floor < 1:
            raise ValueError("gate_floor must be in [0,1)")
        if c.fusion not in ("relation", "early"):
            raise ValueError("fusion must be relation or early")
        if c.relation_residual_bound < 0:
            raise ValueError("relation_residual_bound must be nonnegative")
        self.dims = dict(dims)
        self.purifiers = nn.ModuleDict(
            {m: Purifier(dims[m], c.bottleneck) for m in MODALITIES}
        )
        self.projectors = nn.ModuleDict(
            {
                m: nn.Sequential(nn.Linear(dims[m], c.hidden), nn.LayerNorm(c.hidden))
                for m in MODALITIES
            }
        )
        self.unimodal = nn.ModuleDict({m: nn.Linear(c.hidden, 3) for m in ("v", "t")})
        self.relation_encoder = mlp(4 * c.hidden + 9, c.relation_hidden, c.relation_dim)
        self.relation_head = nn.Linear(c.relation_dim, 4)
        cond_dim = c.relation_dim + 4 + 2
        self.fusion_gates = nn.ModuleDict(
            {m: mlp(c.hidden + cond_dim, 64, c.hidden) for m in MODALITIES}
        )
        self.audio_relation = nn.Linear(c.relation_dim, c.hidden)
        self.affect_head = mlp(4 * c.hidden + c.relation_dim + 6, c.fusion_hidden, 3)
        self.early_head = (
            mlp(3 * c.hidden, c.fusion_hidden, 3) if c.fusion == "early" else None
        )

    @property
    def active_modalities(self):
        return MODALITIES if self.config.use_audio else ("v", "t")

    def encode_modality(self, m, x):
        if x.ndim != 2 or x.shape[1] != self.dims[m]:
            raise ValueError(f"{m}: expected [B,{self.dims[m]}], got {tuple(x.shape)}")
        if m not in self.active_modalities:
            return (
                torch.zeros_like(x),
                x.new_zeros((len(x), self.config.hidden)),
                torch.zeros_like(x),
            )
        z, gate = (
            self.purifiers[m](x, self.config.purifier_gate)
            if self.config.purification
            else (x, torch.zeros_like(x))
        )
        return z, self.projectors[m](z), gate

    def encode(self, x):
        z, e, gates = {}, {}, {}
        for m in MODALITIES:
            z[m], e[m], gates[m] = self.encode_modality(m, x[m])
        return z, e, gates

    def relate(self, e_v, e_t):
        logits_v, logits_t = self.unimodal["v"](e_v), self.unimodal["t"](e_t)
        pv, pt = logits_v.softmax(-1), logits_t.softmax(-1)
        outer = (pv.unsqueeze(2) * pt.unsqueeze(1)).flatten(1)
        r = self.relation_encoder(
            torch.cat([e_v, e_t, e_v - e_t, e_v * e_t, outer], -1)
        )
        logits = self.relation_head(r)
        if self.config.relation_prior:
            prior = factorized_relation_prior(pv, pt)

            logits = (
                prior.clamp_min(1e-6).log()
                + self.config.relation_residual_bound * logits.tanh()
            )
        pi = logits.softmax(-1)
        entropy = torch.stack(
            [-(p * p.clamp_min(1e-8).log()).sum(-1) / math.log(3) for p in (pv, pt)], -1
        )
        return {
            "r": r,
            "relation_logits": logits,
            "relation_prob": pi,
            "conflict_prob": pi[:, 2:].sum(-1),
            "v_logits": logits_v,
            "t_logits": logits_t,
            "v_prob": pv,
            "t_prob": pt,
            "entropy": entropy,
        }

    def forward(self, v, t, a):
        z, e, purge_gates = self.encode({"v": v, "t": t, "a": a})
        out = self.relate(e["v"], e["t"])
        r = out["r"]
        cond = torch.cat([r, out["relation_prob"], out["entropy"]], -1)
        if not self.config.relation_conditioning:
            r, cond = torch.zeros_like(r), torch.zeros_like(cond)
        gates = {
            m: self.config.gate_floor
            + (1 - self.config.gate_floor)
            * self.fusion_gates[m](torch.cat([e[m], cond], -1)).sigmoid()
            for m in MODALITIES
        }
        ar = e["a"] * self.audio_relation(r).tanh()
        if not self.config.relation_conditioning:
            ar = torch.zeros_like(ar)
        fused = torch.cat(
            [
                *(gates[m] * e[m] for m in MODALITIES),
                r,
                out["v_prob"],
                out["t_prob"],
                ar,
            ],
            -1,
        )
        logits = (
            self.early_head(torch.cat([e[m] for m in MODALITIES], -1))
            if self.early_head is not None
            else self.affect_head(fused)
        )
        out.update(
            affect_logits=logits,
            purified=z,
            projected=e,
            purification_gates=purge_gates,
            fusion_gates=gates,
        )
        out["affect_prob"] = out["affect_logits"].softmax(-1)
        return out

    def specification(self):
        return {"dims": self.dims, "config": asdict(self.config)}
