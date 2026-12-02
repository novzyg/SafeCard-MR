import numpy as np
import torch
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix


def guide(p, w, mask, eta=1.0, backtracks=12):
    g = p @ w
    n = mask.sum(-1, keepdim=True)
    d = -(g - (g * mask).sum(-1, keepdim=True) / n.clamp_min(1)) * mask
    bound = torch.where(
        d > 0,
        (1 - p) / d.clamp_min(1e-30),
        torch.where(d < 0, p / (-d).clamp_min(1e-30), torch.inf),
    )
    step = bound.min(-1).values.clamp(max=eta) * 0.999
    old = 0.5 * (p * (p @ w)).sum(-1)
    accepted = torch.zeros(len(p), dtype=torch.bool, device=p.device)
    out = p.clone()
    for _ in range(backtracks):
        q = p + step[:, None] * d
        risk = 0.5 * (q * (q @ w)).sum(-1)
        ok = (risk < old - 1e-8) & ~accepted
        out = torch.where(ok[:, None], q, out)
        accepted |= ok
        step = step * 0.5
    return out


@torch.no_grad()
def sample(
    model,
    batch,
    w,
    eta=0.5,
    remask=True,
    remask_mode='conflict',
    count_bias=0.0,
    use_amp=False,
    unmask_mode='random',
    blend=0.7,
):
    device_type = 'cuda' if w.is_cuda else 'cpu'
    amp_ctx = torch.amp.autocast(device_type, dtype=torch.bfloat16, enabled=(use_amp and w.is_cuda))
    with amp_ctx:
        if hasattr(model, 'encode_patient'):
            drug = model.drug_repr()
            try:
                enc = model.encode_patient(batch, drug=drug)
            except TypeError:
                enc = model.encode_patient(batch)
            if len(enc) == 5:
                h, h_count, code_mem, code_pad_mask, hist_feats = enc
            else:
                h, code_mem, code_pad_mask = enc
                h_count, hist_feats = h, None
            drug_ctx = model.compute_drug_context(drug, code_mem, code_pad_mask)
        else:
            h = model.context(batch)
            h_count = h
            drug = model.drug_repr() if hasattr(model, 'drug_repr') else None
            drug_ctx, hist_feats = None, None
        counts = model.predict_count(h_count, bias=count_bias) if hasattr(model, 'predict_count') else model.count(h_count).argmax(-1)
    h = h.float()
    if drug is not None:
        drug = drug.float()
    if drug_ctx is not None:
        drug_ctx = drug_ctx.float()
    if hist_feats is not None:
        hist_feats = hist_feats.float()

    bsz, m = len(h), w.shape[0]
    x = torch.full((bsz, m), 2, dtype=torch.long, device=h.device)
    last = torch.zeros((bsz, m), dtype=torch.float32, device=h.device)
    p_init = None
    for t in range(model.steps, 0, -1):
        if remask and t > 1:
            selected = x.eq(1).float()
            if remask_mode == 'all':
                conflict = (selected * (selected @ w)).sum(-1) > 0
                x = torch.where(conflict[:, None], 2, x)
            else:
                drug_conflict = (selected @ w) * selected > 0
                x = torch.where(drug_conflict, 2, x)
        mask = x.eq(2)
        t_vec = torch.full((bsz,), t, device=h.device, dtype=torch.long)
        with amp_ctx:
            if drug_ctx is not None and hist_feats is not None:
                logits = model.denoise(x, t_vec, h, drug=drug, drug_ctx=drug_ctx, hist_feats=hist_feats)
            elif drug_ctx is not None:
                logits = model.denoise(x, t_vec, h, drug=drug, drug_ctx=drug_ctx)
            elif drug is not None:
                logits = model.denoise(x, t_vec, h, drug=drug)
            else:
                logits = model.denoise(x, t_vec, h)
        p = logits.float().sigmoid()
        p = torch.where(mask, p, x.float())
        if eta > 0:
            p = guide(p, w, mask, eta)
        if p_init is None:
            p_init = p.clone()
        rho = np.sin(np.pi * t / (2 * model.steps)) ** 2
        prev = np.sin(np.pi * (t - 1) / (2 * model.steps)) ** 2
        omega = (rho - prev) / rho

        if unmask_mode == 'confidence':
            if t == 1:
                fill = mask
            else:
                conf = torch.maximum(p, 1.0 - p).masked_fill(~mask, -1.0)
                n_masked = mask.sum(-1)
                n_unmask = torch.ceil(n_masked.float() * omega).long().clamp(min=0)
                ranks = conf.argsort(dim=-1, descending=True).argsort(dim=-1)
                fill = mask & (ranks < n_unmask[:, None])
            x = torch.where(fill, (p >= 0.5).long(), x)
        else:
            fill = mask & (torch.rand_like(p) < omega)
            x = torch.where(fill, torch.bernoulli(p).long(), x)
        last = torch.where(fill, p, last)

    if blend > 0 and p_init is not None:
        out_p = blend * p_init + (1.0 - blend) * last
    else:
        out_p = last
    return out_p, counts


def decode_fast(probability, k, w, gamma=0.1):
    """Fast greedy + 1-swap local search for max s^T y - gamma * 0.5 * y^T W y s.t. sum(y)=k."""
    m = len(probability)
    k = int(k)
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    score = np.log(p / (1 - p))
    if k == 0:
        return np.zeros(m), 'optimal'
    if k >= m or gamma == 0:
        y = np.zeros(m)
        y[np.argsort(-score, kind='stable')[:k]] = 1
        return y, 'optimal'
    y = np.zeros(m, dtype=np.float64)
    pen = np.zeros(m, dtype=np.float64)
    chosen = np.zeros(m, dtype=bool)
    for _ in range(k):
        gains = score - gamma * pen
        gains[chosen] = -1e18
        best_i = int(np.argmax(gains))
        chosen[best_i] = True
        y[best_i] = 1.0
        pen += w[best_i]
    for _ in range(15):
        contrib = score - gamma * pen
        in_idx = np.where(chosen)[0]
        out_idx = np.where(~chosen)[0]
        worst_i = in_idx[int(np.argmin(contrib[in_idx]))]
        new_pen = pen[out_idx] - w[worst_i, out_idx]
        deltas = (score[out_idx] - gamma * new_pen) - (score[worst_i] - gamma * pen[worst_i])
        best_pos = int(np.argmax(deltas))
        if deltas[best_pos] > 1e-7:
            best_j = out_idx[best_pos]
            chosen[worst_i] = False
            chosen[best_j] = True
            y[worst_i] = 0.0
            y[best_j] = 1.0
            pen = pen - w[worst_i] + w[best_j]
        else:
            break
    return y, 'fast_local'


def decode(probability, k, w, gamma=0.1, time_limit=2.0, top_m=72):
    m = len(probability)
    k = int(k)
    if not 0 <= k <= m:
        raise ValueError('Invalid count')
    if not np.isfinite(probability).all():
        raise FloatingPointError('Nonfinite decoding scores')
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    score = np.log(p / (1 - p))
    order = np.argsort(-score, kind='stable')
    fallback = np.zeros(m)
    fallback[order[:k]] = 1
    if k == 0 or k == m or gamma == 0:
        return fallback, 'optimal'

    if top_m is not None and m > top_m:
        cand_n = min(m, max(int(top_m), 2 * k + 24))
        idx = order[:cand_n]
    else:
        idx = np.arange(m)
    cm = len(idx)
    sub_score = score[idx]
    sub_w = w[np.ix_(idx, idx)]
    edges = np.argwhere(np.triu(sub_w, 1) > 0)
    ne = len(edges)
    if ne == 0:
        return fallback, 'optimal'

    e_idx = np.arange(ne)
    i_idx = edges[:, 0]
    j_idx = edges[:, 1]
    z_idx = cm + e_idx

    rows = np.concatenate([
        np.zeros(cm, dtype=np.int32),
        1 + 3 * e_idx, 1 + 3 * e_idx,
        2 + 3 * e_idx, 2 + 3 * e_idx,
        3 + 3 * e_idx, 3 + 3 * e_idx, 3 + 3 * e_idx,
    ])
    cols = np.concatenate([
        np.arange(cm, dtype=np.int32),
        z_idx, i_idx,
        z_idx, j_idx,
        i_idx, j_idx, z_idx,
    ])
    vals = np.concatenate([
        np.ones(cm, dtype=np.float64),
        np.ones(ne), -np.ones(ne),
        np.ones(ne), -np.ones(ne),
        np.ones(ne), np.ones(ne), -np.ones(ne),
    ])
    a = coo_matrix((vals, (rows, cols)), shape=(1 + 3 * ne, cm + ne)).tocsc()
    lower = np.full(1 + 3 * ne, -np.inf)
    upper = np.zeros(1 + 3 * ne)
    lower[0] = upper[0] = k
    upper[3 + 3 * e_idx] = 1.0

    c = np.r_[-sub_score, np.full(ne, gamma)]
    integrality = np.r_[np.ones(cm), np.zeros(ne)]
    result = milp(
        c,
        integrality=integrality,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(a, lower, upper),
        options={'time_limit': time_limit},
    )
    if result.x is not None:
        sub_y = np.rint(result.x[:cm])
        if np.isin(sub_y, [0, 1]).all() and int(sub_y.sum()) == k:
            y = np.zeros(m)
            y[idx] = sub_y
            return y, 'optimal' if result.status == 0 else 'feasible_unproven'
    return fallback, 'topk_fallback'
