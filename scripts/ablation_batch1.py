import os
"""Batch 1 Ablation Study: MoE Routing, Decoding (CC-SSD vs alternatives), Remasking, and Orthogonal Guidance."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_data, make_split, Visits, collate, training_cooccurrence
from src.inference import guide
from src.metrics import metrics, ranking_metrics
from run import load_hierarchies, decode_all
from moe_router import discover_experts, load_expert_model, extract_patient_features, train_router_fold


def guide_non_ortho(p, w, mask, eta=0.2, backtracks=12):
    """Non-orthogonal raw gradient descent on R(p) = 0.5 p^T W p (does NOT preserve sum(p))."""
    g = p @ w
    d = -g * mask
    bound = torch.where(
        d > 0, (1 - p) / d.clamp_min(1e-30),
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
def sample_custom(model, dl, w_np, device, eta=0.2, remask=True, remask_mode='conflict', ortho=True):
    w = torch.tensor(w_np, dtype=torch.float32, device=device)
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=('cuda' in str(device)))
    p_inits, p_lasts, ys, pats = [], [], [], []
    sum_before, sum_after = [], []
    for batch in dl:
        for k in list(batch.keys()):
            if torch.is_tensor(batch[k]):
                batch[k] = batch[k].to(device, non_blocking=True)
        with amp_ctx:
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
        h, drug, drug_ctx = h.float(), drug.float(), drug_ctx.float()
        if hist_feats is not None:
            hist_feats = hist_feats.float()

        bsz, m = len(h), w.shape[0]
        x = torch.full((bsz, m), 2, dtype=torch.long, device=device)
        last = torch.zeros((bsz, m), dtype=torch.float32, device=device)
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
            t_vec = torch.full((bsz,), t, device=device, dtype=torch.long)
            with amp_ctx:
                if hist_feats is not None:
                    logits = model.denoise(x, t_vec, h, drug=drug, drug_ctx=drug_ctx, hist_feats=hist_feats)
                else:
                    logits = model.denoise(x, t_vec, h, drug=drug, drug_ctx=drug_ctx)
            p = logits.float().sigmoid()
            p = torch.where(mask, p, x.float())
            if eta > 0:
                if t == model.steps:
                    sum_before.append(p.sum(-1).cpu().numpy())
                p = guide(p, w, mask, eta) if ortho else guide_non_ortho(p, w, mask, eta)
                if t == model.steps:
                    sum_after.append(p.sum(-1).cpu().numpy())
            if p_init is None:
                p_init = p.clone()
            rho = np.sin(np.pi * t / (2 * model.steps)) ** 2
            prev = np.sin(np.pi * (t - 1) / (2 * model.steps)) ** 2
            omega = (rho - prev) / rho
            fill = mask & (torch.rand_like(p) < omega)
            x = torch.where(fill, torch.bernoulli(p).long(), x)
            last = torch.where(fill, p, last)
        p_inits.append(p_init.cpu().numpy())
        p_lasts.append(last.cpu().numpy())
        ys.append(batch['y'].cpu().numpy())
        pats.append(batch['patient'].cpu().numpy())
    delta_cnt = float(np.mean(np.concatenate(sum_after) - np.concatenate(sum_before))) if sum_before else 0.0
    return np.concatenate(p_inits), np.concatenate(p_lasts), np.concatenate(ys), np.concatenate(pats), delta_cnt


def gather_all(models, dl, w, device, **kw):
    inits, lasts, deltas = [], [], []
    y_ref = pat_ref = None
    for i, m in enumerate(models):
        torch.manual_seed(2026 + i)
        torch.cuda.manual_seed_all(2026 + i)
        pi, pl, y, pat, dc = sample_custom(m, dl, w, device, **kw)
        inits.append(pi)
        lasts.append(pl)
        deltas.append(dc)
        y_ref, pat_ref = y, pat
    return np.stack(inits, axis=1), np.stack(lasts, axis=1), y_ref, pat_ref, float(np.mean(deltas))


def fit_moe(records, split, P_val, y_val, pat_val, P_test, use_uncert=True):
    X_val, _ = extract_patient_features(records, split['val'], [P_val[:, e, :] for e in range(P_val.shape[1])])
    X_test, meta_test = extract_patient_features(records, split['test'], [P_test[:, e, :] for e in range(P_test.shape[1])])
    if not use_uncert:
        X_val = X_val[:, :7]
        X_test = X_test[:, :7]
    uniq_pats = np.unique(pat_val)
    perm_pats = np.random.default_rng(2026).permutation(uniq_pats)
    fold_bins = np.array_split(perm_pats, 5)
    tp_list = []
    for f, ev_pats in enumerate(fold_bins):
        ev_mask = np.isin(pat_val, ev_pats)
        tr_mask = ~ev_mask
        _, _, router, (mu, sd) = train_router_fold(
            X_val[tr_mask], P_val[tr_mask], y_val[tr_mask],
            X_val[ev_mask], P_val[ev_mask], top_k=None, seed=42 + f,
        )
        with torch.no_grad():
            xt = torch.tensor((X_test - mu) / sd, dtype=torch.float32)
            pt = torch.tensor(P_test, dtype=torch.float32)
            p_t, _ = router(xt, pt)
            tp_list.append(p_t.numpy())
    return np.mean(tp_list, axis=0), meta_test


def eval_preds(probs, preds, y, pat, w, meta_test):
    rank = ranking_metrics(y, probs, pat)
    res = metrics(y, preds, pat, w, ranking=rank)
    res.pop('threshold', None)
    # First-visit vs follow-up visit-level Jaccard
    is_fu = meta_test['is_followup'] == 1
    inter = (preds * y).sum(1)
    union = np.maximum(1.0, preds.sum(1) + y.sum(1) - inter)
    vjac = inter / union
    res['first_visit_jac'] = round(float(vjac[~is_fu].mean()), 4)
    res['followup_jac'] = round(float(vjac[is_fu].mean()), 4)
    res['count_mae'] = float(np.abs(preds.sum(1) - y.sum(1)).mean())
    return res


def eval_ccssd(probs, y, pat, w, kmax, meta_test, gamma=0.40, bias=-0.5, fast=False):
    ks = np.clip(np.round(probs.sum(1) + bias), 1, kmax).astype(int)
    t0 = time.perf_counter()
    preds, _ = decode_all(probs, ks, w, gamma, 1.0, top_m=72, workers=8, fast=fast)
    dt = time.perf_counter() - t0
    r = eval_preds(probs, preds, y, pat, w, meta_test)
    r['decode_time_sec'] = round(dt, 2)
    return r


def main():
    device = 'cuda:0'
    data_dir = os.environ.get('DATA_DIR', 'data/mimic-iii_atc4_all')
    ckpt_dir = ROOT / 'checkpoints' / 'mimic-iii_atc4_all'
    out_dir = ROOT / 'results' / 'mimic-iii_atc4_all' / 'ablation'
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = discover_experts(ckpt_dir)
    names = [s[0] for s in specs]
    records, sizes, w, info = load_data(data_dir)
    split = make_split(records, info, out_dir / 'split.json', seed=2026, mode='ordered')
    atc, d_hier, p_hier = load_hierarchies(data_dir, sizes)
    co_adj = training_cooccurrence(records, split['train'], sizes[2])

    val_dl = DataLoader(Visits(records, split['val'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)
    test_dl = DataLoader(Visits(records, split['test'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)

    models, kmax = [], None
    for _, arch, ckpt in specs:
        m, st = load_expert_model(arch, ckpt, sizes, atc, d_hier, p_hier, co_adj, w, device)
        kmax = st['kmax']
        models.append(m)

    out = {'dataset': 'mimic-iii_atc4_all', 'moe_routing': [], 'decoding': [], 'inference_safety': []}

    # Default expert outputs (conflict remask, ortho eta=0.2)
    Vi, Vl, y_val, pat_val, _ = gather_all(models, val_dl, w, device, eta=0.2, remask=True, remask_mode='conflict', ortho=True)
    Ti, Tl, y_test, pat_test, dc_ortho = gather_all(models, test_dl, w, device, eta=0.2, remask=True, remask_mode='conflict', ortho=True)
    Pv = 0.9 * Vi + 0.1 * Vl
    Pt = 0.9 * Ti + 0.1 * Tl
    p_full, meta_test = fit_moe(records, split, Pv, y_val, pat_val, Pt, use_uncert=True)

    # === 1. MoE Routing Ablations ===
    print('=== [Batch 1A] MoE Routing Ablations ===', flush=True)
    moe_cases = [
        ('Full Model (Soft-MoE + CC-SSD)', p_full),
        ('w/o MoE Router (Uniform Avg, 8 experts)', Pt.mean(axis=1)),
        ('w/o Diagnosis-Only Expert (7 longit. experts)', fit_moe(records, split, Pv[:, 1:, :], y_val, pat_val, Pt[:, 1:, :], use_uncert=True)[0]),
        ('w/o Uncertainty Features (7-dim clinical only)', fit_moe(records, split, Pv, y_val, pat_val, Pt, use_uncert=False)[0]),
        ('Single Best Expert (v6_nbr1)', Pt[:, names.index('v6_nbr1'), :]),
        ('w/o Prior-Visit History (v3_diag only)', Pt[:, names.index('v3_diag'), :]),
    ]
    for label, pm in moe_cases:
        r = eval_ccssd(pm, y_test, pat_test, w, kmax, meta_test, gamma=0.40, bias=-0.5, fast=False)
        r['variant'] = label
        out['moe_routing'].append(r)
        print(f"  {label:46s} | jac={r['jaccard']:.4f} (1st={r['first_visit_jac']:.4f}, fu={r['followup_jac']:.4f}) f1={r['f1']:.4f} prauc={r['prauc']:.4f} ddi={r['ddi']:.4f}", flush=True)

    # === 2. Decoding Ablations ===
    print('\n=== [Batch 1B] Decoding Ablations ===', flush=True)
    r_ccssd = out['moe_routing'][0]
    r_thresh = eval_preds(p_full, (p_full >= 0.5).astype(np.float64), y_test, pat_test, w, meta_test)
    r_thresh['variant'] = 'w/o CC-SSD (Threshold p >= 0.5)'
    r_topk = eval_ccssd(p_full, y_test, pat_test, w, kmax, meta_test, gamma=0.0, bias=-0.5, fast=False)
    r_topk['variant'] = 'w/o CC-SSD Safety Term (Top-k, gamma=0)'
    r_fast = eval_ccssd(p_full, y_test, pat_test, w, kmax, meta_test, gamma=0.40, bias=-0.5, fast=True)
    r_fast['variant'] = 'w/o Exact Subgraph Opt (Fast 1-swap Greedy)'
    for r in [r_ccssd, r_thresh, r_topk, r_fast]:
        out['decoding'].append(r)
        print(f"  {r['variant']:46s} | jac={r['jaccard']:.4f} f1={r['f1']:.4f} ddi={r['ddi']:.4f} med={r['avg_med']:.2f} mae={r['count_mae']:.2f}", flush=True)

    # === 3. Inference Remasking & Orthogonal Guidance Ablations ===
    print('\n=== [Batch 1C] Remasking & Orthogonal Guidance Ablations ===', flush=True)
    # Test on both blend=0.9 (full) and blend=0.0 (pure trajectory p_last) so trajectory effects are clearly visible!
    configs = [
        ('Conflict-Only Remask + Ortho (Default, eta=0.2)', dict(eta=0.2, remask=True, remask_mode='conflict', ortho=True), (Vi, Vl, Ti, Tl, dc_ortho)),
        ('w/o Remasking (remask=False)', dict(eta=0.2, remask=False, remask_mode='conflict', ortho=True), None),
        ('Full-Vector Remasking (remask_mode=all, v0)', dict(eta=0.2, remask=True, remask_mode='all', ortho=True), None),
        ('Non-Orthogonal Guidance (raw grad, eta=0.2)', dict(eta=0.2, remask=True, remask_mode='conflict', ortho=False), None),
        ('Non-Orthogonal Guidance (raw grad, eta=1.0)', dict(eta=1.0, remask=True, remask_mode='conflict', ortho=False), None),
        ('Orthogonal Guidance (ortho proj, eta=1.0)', dict(eta=1.0, remask=True, remask_mode='conflict', ortho=True), None),
    ]
    for label, kw, cached in configs:
        if cached is not None:
            vi, vl, ti, tl, dc = cached
        else:
            vi, vl, _, _, _ = gather_all(models, val_dl, w, device, **kw)
            ti, tl, _, _, dc = gather_all(models, test_dl, w, device, **kw)
        pm_09, _ = fit_moe(records, split, 0.9 * vi + 0.1 * vl, y_val, pat_val, 0.9 * ti + 0.1 * tl, use_uncert=True)
        pm_00, _ = fit_moe(records, split, vl, y_val, pat_val, tl, use_uncert=True)
        r09 = eval_ccssd(pm_09, y_test, pat_test, w, kmax, meta_test, gamma=0.40, bias=-0.5, fast=False)
        r00 = eval_ccssd(pm_00, y_test, pat_test, w, kmax, meta_test, gamma=0.40, bias=-0.5, fast=False)
        row = {
            'variant': label,
            'soft_count_delta_step1': round(dc, 4),
            'blend_0.9': {'jaccard': r09['jaccard'], 'f1': r09['f1'], 'prauc': r09['prauc'], 'ddi': r09['ddi'], 'avg_med': r09['avg_med'], 'count_mae': r09['count_mae']},
            'blend_0.0_traj_only': {'jaccard': r00['jaccard'], 'f1': r00['f1'], 'prauc': r00['prauc'], 'ddi': r00['ddi'], 'avg_med': r00['avg_med'], 'count_mae': r00['count_mae']},
        }
        out['inference_safety'].append(row)
        print(f"  {label:46s} | dCnt={dc:+.3f} | b=0.9: jac={r09['jaccard']:.4f} ddi={r09['ddi']:.4f} med={r09['avg_med']:.2f} | b=0.0: jac={r00['jaccard']:.4f} prauc={r00['prauc']:.4f} ddi={r00['ddi']:.4f}", flush=True)

    (out_dir / 'ablation_batch1.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'\nSaved Batch 1 ablations to {out_dir / "ablation_batch1.json"}', flush=True)


if __name__ == '__main__':
    main()
