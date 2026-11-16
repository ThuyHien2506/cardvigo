"""Training objectives.

M0:  L = WBCE
M1:  L = WBCE + lam * CE(Q, c)                                  (mu = 0)
M2:  L = WBCE + lam * CE(Q, c) + mu * (sum_j P_j - E_Q[k])^2    (proposed)

c = number of gold labels of the sample (clamped to 1..K; every ViGoEmotions sample has 1..5),
Q = softmax(count_logits) over k = 1..K,  P_j = sigmoid(z_j).
"""
import torch
import torch.nn.functional as F


def cardinality_targets(y, k_max):
    """Gold cardinality as class index 0..k_max-1 (class i <-> k = i + 1)."""
    return (y.sum(1).clamp(1, k_max) - 1).long()


def expected_k(q):
    k = torch.arange(1, q.size(-1) + 1, device=q.device, dtype=q.dtype)
    return (q * k).sum(-1)


def asymmetric_loss(z, y, gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-8):
    """Asymmetric Loss (Ridnik et al., ICCV 2021): focusing + probability shifting of negatives.
    Summed over classes, averaged over the batch (as in the official implementation)."""
    p = torch.sigmoid(z)
    p_m = (p - clip).clamp(min=0)
    pos = y * (1 - p) ** gamma_pos * torch.log(p.clamp(min=eps))
    neg = (1 - y) * p_m ** gamma_neg * torch.log((1 - p_m).clamp(min=eps))
    return -(pos + neg).sum(1).mean()


def compute_loss(z, q_logits, y, pos_weight, lam=0.0, mu=0.0, loss_type="wbce", asl=None):
    """Return (total_loss, parts). `parts` holds detached scalars for logging.

    z: (B, 28) logits; q_logits: (B, K) or None (M0); y: (B, 28) multi-hot float.
    The consistency term is always computed when a count head exists (M1 logs it
    with weight 0, which shows how far the two expectations drift apart).
    """
    if loss_type == "asl":
        l_wbce = asymmetric_loss(z, y, **(asl or {}))  # emotion-branch loss (name kept for logging)
    else:
        l_wbce = F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight)
    parts = {"wbce": l_wbce.detach()}
    if q_logits is None:
        return l_wbce, parts
    q = q_logits.softmax(-1)
    l_cnt = F.cross_entropy(q_logits, cardinality_targets(y, q_logits.size(-1)))
    l_cons = ((torch.sigmoid(z).sum(1) - expected_k(q)) ** 2).mean()
    parts.update({"count_ce": l_cnt.detach(), "cons": l_cons.detach()})
    return l_wbce + lam * l_cnt + mu * l_cons, parts
