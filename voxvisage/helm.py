"""The HELM head: an aligner per modality and a gated associator of three scorers.

Each modality has an aligner that turns its experts' features into 128-d tokens and then into a 64-d attribute part on
the unit sphere and a 192-d identity part (Euclidean, or on a Lorentz hyperboloid with learned curvature).

Stage 1 trains the aligners with a supervised contrastive loss on the identity distance, shared identity prototypes
with an additive margin, attribute alignment with a gender term, a bridge from the voice's attributes to the face
biometrics and, in the hyperbolic variant, gender entailment cones.

Stage 2 trains the associator: three scorers (geometric, probabilistic, relational co-attention) combined with learned
constant weights, under a balanced pair loss over the batch's face x voice pairs.

The parameter names and the order in which the parameters are created are part of the saved models' format and of
their reproducible initialisation; do not reorder them.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

TOKEN, HIDDEN, ATTR, IDENT = 128, 512, 64, 192
TAU0, ATTR_TAU, HAM_S, HAM_M = 0.1, 0.1, 30.0, 0.2
CONE_K, CONE_ETA = 0.1, 0.7
W_CONE, W_ATTR, W_BRIDGE = 0.1, 0.3, 0.1
W_EXPERTS, W_STAGE1 = 0.3, 0.5
NEG_PER_FACE = 8  # negatives a face for the pairs the relational scorer sees in training
TANGENT_CLIP = 6.0
RELATIONAL_CHUNK = 1024  # rows scored at once by the relational scorer


# ---------------------------------------------------------------------------------------------------------- geometry
def expmap0(u: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """The Lorentz exponential map at the origin of tangent vectors ``u``, curvature ``kappa``, with
    sqrt(kappa) |u| clipped to TANGENT_CLIP. Returns (..., 1 + dim)."""
    sk = kappa.sqrt()
    norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    theta = (sk * norm).clamp_max(TANGENT_CLIP)
    direction = u / norm
    return torch.cat([torch.cosh(theta) / sk, torch.sinh(theta) / sk * direction], dim=-1)


def lorentz_inner(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """<z, w>_L = -z0 w0 + z~ . w~ for rows paired elementwise."""
    return (z * w).sum(-1) - 2.0 * z[..., 0] * w[..., 0]


def lorentz_inner_pairs(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """<z_i, w_j>_L for every pair: (n, m)."""
    return z @ w.t() - 2.0 * z[:, :1] @ w[:, :1].t()


def hyperbolic_distance(inner: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """arcosh(-kappa <z, z'>_L) / sqrt(kappa), the arcosh argument clamped to >= 1 + 1e-6."""
    return torch.acosh((-kappa * inner).clamp_min(1.0 + 1e-6)) / kappa.sqrt()


def euclidean_clip(u: torch.Tensor) -> torch.Tensor:
    """The Euclidean variant keeps the identity vector in the ball of radius TANGENT_CLIP."""
    norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    return u * (norm.clamp_max(TANGENT_CLIP) / norm)


def euclidean_pairs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """|a_i - b_j| for every pair, safe at zero distance."""
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.t()
    return sq.clamp_min(1e-12).sqrt()


# ------------------------------------------------------------------------------------------------------------ losses
def supervised_nce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """-mean_i log( sum_{j: y_j = y_i} e^{logits_ij} / sum_j e^{logits_ij} )."""
    pos = y[:, None] == y[None, :]
    log_pos = torch.logsumexp(logits.masked_fill(~pos, float("-inf")), dim=1)
    return (torch.logsumexp(logits, dim=1) - log_pos).mean()


def ham_loss(dist: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Additive-margin softmax over the prototype distances ``dist`` (B, C)."""
    margin = torch.zeros_like(dist).scatter_(1, y[:, None], HAM_M)
    return F.cross_entropy(-HAM_S * (dist + margin), y)


def pair_loss(x: torch.Tensor, pos: torch.Tensor, same_gender: torch.Tensor, sg_share: float = 0.5) -> torch.Tensor:
    """The balanced pair loss: half the positives' mean BCE, half the impostors', where a mixed batch splits the
    impostor half between same-gender and cross-gender pairs, ``sg_share`` to the same-gender ones."""
    loss = F.binary_cross_entropy_with_logits(x, pos.to(x.dtype), reduction="none")
    neg = ~pos
    n_sg, n_xg = neg & same_gender, neg & ~same_gender
    if bool(n_xg.any()) and bool(n_sg.any()):
        impostors = sg_share * loss[n_sg].mean() + (1.0 - sg_share) * loss[n_xg].mean()
    else:
        impostors = loss[neg].mean()
    return 0.5 * loss[pos].mean() + 0.5 * impostors


def expert_mask(n: int, n_experts: int, p: float, device: torch.device) -> torch.Tensor:
    """Each row keeps each expert with probability 1 - p; a row keeping none is redrawn. (n, n_experts)."""
    keep = torch.rand(n, n_experts, device=device) >= p
    none = ~keep.any(dim=1)
    while bool(none.any()):
        keep[none] = torch.rand(int(none.sum()), n_experts, device=device) >= p
        none = ~keep.any(dim=1)
    return keep


# ------------------------------------------------------------------------------------------------------------- model
class Aligner(nn.Module):
    """One modality's aligner: layer-normalised expert features to 128-d tokens, then
    W2 Dropout(ReLU(BN(W1 [tokens]))) split into a 64-d attribute part (unit sphere) and a 192-d identity part
    (a tangent vector; the model maps it to the hyperboloid or clips it)."""

    def __init__(self, blocks: list[int]):
        super().__init__()
        self.blocks = list(blocks)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in blocks])
        self.projs = nn.ModuleList([nn.Linear(d, TOKEN) for d in blocks])
        self.net = nn.Sequential(
            nn.Linear(TOKEN * len(blocks), HIDDEN),
            nn.BatchNorm1d(HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(HIDDEN, ATTR + IDENT),
        )

    def forward(self, x: torch.Tensor, xdrop: float = 0.0):
        parts = torch.split(x, self.blocks, dim=1)
        tokens = torch.stack([proj(norm(part)) for norm, proj, part in zip(self.norms, self.projs, parts)], dim=1)
        if xdrop > 0.0 and self.training:
            keep = expert_mask(tokens.shape[0], tokens.shape[1], xdrop, tokens.device)
            tokens = tokens * keep.to(tokens.dtype)[:, :, None] / (1.0 - xdrop)
        h = self.net(tokens.flatten(1))
        return tokens, F.normalize(h[:, :ATTR], dim=1), h[:, ATTR:]


class CoAttention(nn.Module):
    """One co-attention layer: each side attends to the other with the same weights, then a residual feed-forward
    block; both sides are updated from the layer's inputs."""

    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(TOKEN, 4, batch_first=True)
        self.ln1 = nn.LayerNorm(TOKEN)
        self.ffn = nn.Sequential(nn.Linear(TOKEN, 4 * TOKEN), nn.ReLU(inplace=True), nn.Linear(4 * TOKEN, TOKEN))
        self.ln2 = nn.LayerNorm(TOKEN)

    def one_side(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        h = self.ln1(q + self.attn(q, kv, kv, need_weights=False)[0])
        return self.ln2(h + self.ffn(h))

    def forward(self, t_face: torch.Tensor, t_voice: torch.Tensor):
        return self.one_side(t_face, t_voice), self.one_side(t_voice, t_face)


class HelmModel(nn.Module):
    """The HELM head.

    Args:
        blocks_f, blocks_v: the width of each face and each voice expert, in the order they are concatenated.
        n_classes: the number of training speakers (one identity prototype each).
        bio_index: the position of the face-biometrics expert among the faces (the bridge's target).
        hyperbolic: the identity space is a Lorentz hyperboloid (else Euclidean).
        experts: 1 (the geometric scorer) or 3 (geometric, probabilistic, relational).
        sub_centers: prototypes per speaker.
        sg_share: the same-gender impostors' share of the pair loss's impostor half.
    """

    STAGE1_NAMES = ("face", "voice", "log_kappa", "log_tau", "prototypes", "anchors", "gender_head", "bridge")

    def __init__(
        self,
        blocks_f: list[int],
        blocks_v: list[int],
        n_classes: int,
        bio_index: int,
        hyperbolic: bool = False,
        experts: int = 3,
        sub_centers: int = 1,
        sg_share: float = 0.5,
    ):
        super().__init__()
        if experts not in (1, 3):
            raise ValueError("experts must be 1 (geometric) or 3 (geometric, probabilistic, relational)")
        self.hyperbolic, self.experts = bool(hyperbolic), int(experts)
        self.sub_centers = max(1, int(sub_centers))
        self.sg_share = float(sg_share)
        self.bio = slice(sum(blocks_f[:bio_index]), sum(blocks_f[: bio_index + 1]))
        # Stage 1 (the aligners and their losses)
        self.face, self.voice = Aligner(blocks_f), Aligner(blocks_v)
        self.log_kappa = nn.Parameter(torch.zeros(()))  # kappa = clamp(e^t, 0.1, 10)
        self.log_tau = nn.Parameter(torch.full((), math.log(TAU0)))
        if self.sub_centers > 1:
            self.prototypes = nn.Parameter(0.1 * torch.randn(n_classes, self.sub_centers, IDENT))
        else:
            self.prototypes = nn.Parameter(0.1 * torch.randn(n_classes, IDENT))  # tangent vectors
        self.anchors = nn.Parameter(0.5 * F.normalize(torch.randn(2, IDENT), dim=1))  # female, male (tangent)
        self.gender_head = nn.Linear(ATTR, 2)
        self.bridge = nn.Sequential(nn.Linear(ATTR, 64), nn.ReLU(inplace=True), nn.Linear(64, blocks_f[bio_index]))
        # Stage 2 (the associator)
        self.lambda_raw = nn.Parameter(torch.zeros(()))  # lambda = softplus
        self.alpha_raw = nn.Parameter(torch.full((experts,), math.log(math.e - 1.0)))  # softplus -> 1
        self.beta = nn.Parameter(torch.zeros(experts))
        self.gate_logits = nn.Parameter(torch.tensor([math.log(8.0), 0.0, 0.0][:experts]))
        if experts == 3:
            self.mu_f, self.logvar_f = nn.Linear(IDENT, IDENT), nn.Linear(IDENT, IDENT)
            self.mu_v, self.logvar_v = nn.Linear(IDENT, IDENT), nn.Linear(IDENT, IDENT)
            self.attr_token, self.ident_token = nn.Linear(ATTR, TOKEN), nn.Linear(IDENT, TOKEN)
            self.coattn = nn.ModuleList([CoAttention(), CoAttention()])
            self.rel_mlp = nn.Sequential(nn.Linear(2 * TOKEN, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))

    # --- parameters by stage
    def aligner_parameters(self):
        return [p for n, p in self.named_parameters() if n.split(".")[0] in self.STAGE1_NAMES]

    def associator_parameters(self):
        return [p for n, p in self.named_parameters() if n.split(".")[0] not in self.STAGE1_NAMES]

    # --- geometry
    @property
    def kappa(self) -> torch.Tensor:
        return torch.exp(self.log_kappa).clamp(0.1, 10.0)

    @property
    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau).clamp(0.01, 1.0)

    def embed(self, u: torch.Tensor) -> torch.Tensor:
        return expmap0(u, self.kappa) if self.hyperbolic else euclidean_clip(u)

    def dist_matrix(self, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.hyperbolic:
            return hyperbolic_distance(lorentz_inner_pairs(z, w), self.kappa)
        return euclidean_pairs(z, w)

    def dist_pairs(self, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.hyperbolic:
            return hyperbolic_distance(lorentz_inner(z, w), self.kappa)
        return ((z - w) ** 2).sum(-1).clamp_min(1e-12).sqrt()

    def cone_loss(self, z: torch.Tensor, gender: torch.Tensor) -> torch.Tensor:
        """Gender entailment cones: every point must lie within CONE_ETA times the half-aperture of its gender
        anchor's cone."""
        kappa = self.kappa
        anchors = expmap0(self.anchors, kappa)[gender]  # (N, 1 + IDENT)
        x = kappa * lorentz_inner(anchors, z)  # <= -1
        g_sp = anchors[:, 1:].norm(dim=1).clamp_min(1e-6)
        cos_phi = (z[:, 0] + anchors[:, 0] * x) / (g_sp * (x * x - 1.0).clamp_min(1e-6).sqrt())
        phi = torch.acos(cos_phi.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        omega = torch.asin((2.0 * CONE_K / (kappa.sqrt() * g_sp)).clamp_max(1.0))
        return F.relu(phi - CONE_ETA * omega).mean()

    # --- stage 1
    def align(self, bf, bv, xdrop: float = 0.0):
        tf, af, uf = self.face(bf, xdrop)
        tv, av, uv = self.voice(bv, xdrop)
        return tf, af, uf, self.embed(uf), tv, av, uv, self.embed(uv)

    def stage1_loss(self, bf, bv, y, gender, class_gender, xdrop: float = 0.0):
        tf, af, uf, zf, tv, av, uv, zv = parts = self.align(bf, bv, xdrop)
        d_fv = self.dist_matrix(zf, zv)
        l_nce = 0.5 * (supervised_nce(-d_fv / self.tau, y) + supervised_nce(-d_fv.t() / self.tau, y))
        if self.sub_centers > 1:
            protos = self.embed(self.prototypes.view(-1, IDENT))
            dist_f = self.dist_matrix(zf, protos).view(zf.shape[0], -1, self.sub_centers).min(dim=2).values
            dist_v = self.dist_matrix(zv, protos).view(zv.shape[0], -1, self.sub_centers).min(dim=2).values
            l_ham = 0.5 * (ham_loss(dist_f, y) + ham_loss(dist_v, y))
        else:
            protos = self.embed(self.prototypes)
            l_ham = 0.5 * (ham_loss(self.dist_matrix(zf, protos), y) + ham_loss(self.dist_matrix(zv, protos), y))
        cos = af @ av.t() / ATTR_TAU
        l_attr = (
            0.5 * (supervised_nce(cos, y) + supervised_nce(cos.t(), y))
            + F.cross_entropy(self.gender_head(af), gender)
            + F.cross_entropy(self.gender_head(av), gender)
        )
        l_bridge = ((self.bridge(av) - bf[:, self.bio]) ** 2).sum(1).mean()
        loss = l_nce + l_ham + W_ATTR * l_attr + W_BRIDGE * l_bridge
        if self.hyperbolic:
            points = torch.cat([zf, zv, protos])
            proto_gender = class_gender.repeat_interleave(self.sub_centers) if self.sub_centers > 1 else class_gender
            loss = loss + W_CONE * self.cone_loss(points, torch.cat([gender, gender, proto_gender]))
        return loss, parts

    # --- stage 2
    @property
    def lam(self) -> torch.Tensor:
        return F.softplus(self.lambda_raw)

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.alpha_raw)

    @property
    def gate(self) -> torch.Tensor:
        return torch.softmax(self.gate_logits, dim=0)

    def mls_matrix(self, uf, uv) -> torch.Tensor:
        """The mutual-likelihood score of every pair."""
        mu_f, var_f = self.mu_f(uf), F.softplus(self.logvar_f(uf)) + 1e-3
        mu_v, var_v = self.mu_v(uv), F.softplus(self.logvar_v(uv)) + 1e-3
        var = var_f[:, None, :] + var_v[None, :, :]
        diff2 = (mu_f[:, None, :] - mu_v[None, :, :]) ** 2
        return -0.5 * (diff2 / var + var.log()).sum(-1)

    def mls_pairs(self, uf, uv) -> torch.Tensor:
        mu_f, var_f = self.mu_f(uf), F.softplus(self.logvar_f(uf)) + 1e-3
        mu_v, var_v = self.mu_v(uv), F.softplus(self.logvar_v(uv)) + 1e-3
        var = var_f + var_v
        return -0.5 * ((mu_f - mu_v) ** 2 / var + var.log()).sum(-1)

    def relational(self, tf, af, uf, tv, av, uv) -> torch.Tensor:
        """The relational scorer on rows paired elementwise."""
        t_face = torch.cat([tf, self.attr_token(af)[:, None], self.ident_token(uf)[:, None]], dim=1)
        t_voice = torch.cat([tv, self.attr_token(av)[:, None], self.ident_token(uv)[:, None]], dim=1)
        for layer in self.coattn:
            t_face, t_voice = layer(t_face, t_voice)
        f_bar, v_bar = t_face.mean(1), t_voice.mean(1)
        return self.rel_mlp(torch.cat([(f_bar - v_bar).abs(), f_bar * v_bar], dim=1)).squeeze(1)

    def sample_pairs(self, pos: torch.Tensor):
        """Every positive pair and NEG_PER_FACE random negatives a face (row indices i, j)."""
        n = pos.shape[0]
        ii, jj = pos.nonzero(as_tuple=True)
        k = min(NEG_PER_FACE, n - 1)
        order = torch.rand(n, n, device=pos.device).masked_fill(pos, -1.0)
        nj = order.topk(k, dim=1).indices
        ni = torch.arange(n, device=pos.device).repeat_interleave(k)
        return torch.cat([ii, ni]), torch.cat([jj, nj.flatten()])

    def combine(self, scores: list) -> torch.Tensor:
        """s = sum_k w_k (alpha_k s_k + beta_k), with constant gate weights."""
        alpha, beta, w = self.alpha, self.beta, self.gate
        return sum(w[k] * (alpha[k] * scores[k] + beta[k]) for k in range(self.experts))

    def stage2_loss(self, bf, bv, y, gender, class_gender, xdrop: float = 0.0):
        l1, (tf, af, uf, zf, tv, av, uv, zv) = self.stage1_loss(bf, bv, y, gender, class_gender, xdrop)
        pos = y[:, None] == y[None, :]
        same_gender = gender[:, None] == gender[None, :]
        s1 = -self.dist_matrix(zf, zv) - self.lam * euclidean_pairs(af, av) ** 2
        if self.experts == 3:
            s2 = self.mls_matrix(uf, uv)
            i, j = self.sample_pairs(pos)
            s3 = self.relational(tf[i], af[i], uf[i], tv[j], av[j], uv[j])
            scores, pos, same_gender = [s1[i, j], s2[i, j], s3], pos[i, j], same_gender[i, j]
        else:
            scores, pos, same_gender = [s1.flatten()], pos.flatten(), same_gender.flatten()
        alpha, beta = self.alpha, self.beta
        loss = pair_loss(self.combine(scores), pos, same_gender, self.sg_share)
        loss = loss + W_EXPERTS * sum(
            pair_loss(alpha[k] * scores[k] + beta[k], pos, same_gender, self.sg_share) for k in range(self.experts)
        )
        return loss + W_STAGE1 * l1

    @torch.no_grad()
    def score_pairs(self, faces, voices, stage: int = 2) -> torch.Tensor:
        """Same-identity scores of rows paired elementwise: the identity distance alone in stage 1, the gated
        associator in stage 2 (larger: more likely the same person)."""
        tf, af, uf, zf, tv, av, uv, zv = self.align(faces, voices)
        d = self.dist_pairs(zf, zv)
        if stage == 1:
            return -d
        scores = [-d - self.lam * ((af - av) ** 2).sum(1)]
        if self.experts == 3:
            scores.append(self.mls_pairs(uf, uv))
            chunks = (slice(a, a + RELATIONAL_CHUNK) for a in range(0, faces.shape[0], RELATIONAL_CHUNK))
            scores.append(torch.cat([self.relational(tf[s], af[s], uf[s], tv[s], av[s], uv[s]) for s in chunks]))
        return self.combine(scores)
