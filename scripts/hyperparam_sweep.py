import os
"""Hyperparameter Sensitivity Analysis on mimic-iii_atc4_all (Held-Out Test).

Sweeps 6 core hyperparameter groups (one-at-a-time around the default operating point)
using the exact 5-fold patient-level OOF MoE router (trained strictly on Val, zero test
leakage) and exact CC-SSD decoding:
  1. Reverse diffusion steps S in {1, 2, 4, 8, 16, 32}
  2. Orthogonal DDI guidance step size eta in {0.0, 0.1, 0.2, 0.5, 1.0} (at gamma=0.0 and 0.40)
  3. Trajectory blend factor alpha_blend in {0.0, 0.3, 0.5, 0.7, 0.9, 1.0}
  4. MoE sparse routing Top-K in {1, 2, 3, 4, 6, 8(Soft)}
  5. Expert pool size E in {1, 2, 4, 6, 8}
  6. CC-SSD candidate subgraph size M in {32, 48, 72, 100, 150, 317} & cardinality bias b_k
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_data, make_split, Visits, collate, training_cooccurrence
from src.inference import guide
from src.metrics import metrics, ranking_metrics
from run import load_hierarchies, decode_all
from moe_router import discover_experts, load_expert_model, extract_patient_features, train_router_fold


@torch.no_grad()
def sample_init_and_last(model, dl, w_np, device, eta=0.2, eval_steps=16):
    """Run reverse masked diffusion with arbitrary eval_steps, returning both p_init and p_last."""
    w = torch.tensor(w_np, dtype=torch.float32, device=device)
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=('cuda' in str(device)))
    p_inits, p_lasts, ys, pats = [], [], [], []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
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
        h = h.float()
        drug = drug.float()
        drug_ctx = drug_ctx.float()
        if hist_feats is not None:
            hist_feats = hist_feats.float()

        bsz, m = len(h), w.shape[0]
        x = torch.full((bsz, m), 2, dtype=torch.long, device=device)
        last = torch.zeros((bsz, m), dtype=torch.float32, device=device)
        p_init = None
        for s in range(eval_steps, 0, -1):
            if s > 1:
                selected = x.eq(1).float()
                drug_conflict = (selected @ w) * selected > 0
                x = torch.where(drug_conflict, 2, x)
            mask = x.eq(2)
            t_idx = max(1, min(model.steps, int(round(s * model.steps / eval_steps))))
            t_vec = torch.full((bsz,), t_idx, device=device, dtype=torch.long)
            with amp_ctx:
                if hist_feats is not None:
                    logits = model.denoise(x, t_vec, h, drug=drug, drug_ctx=drug_ctx, hist_feats=hist_feats)
                else:
                    logits = model.denoise(x, t_vec, h, drug=drug, drug_ctx=drug_ctx)
            p = logits.float().sigmoid()
            p = torch.where(mask, p, x.float())
            if eta > 0:
                p = guide(p, w, mask, eta)
            if p_init is None:
                p_init = p.clone()
            rho = np.sin(np.pi * s / (2 * eval_steps)) ** 2
            prev = np.sin(np.pi * (s - 1) / (2 * eval_steps)) ** 2
            omega = (rho - prev) / rho
            fill = mask & (torch.rand_like(p) < omega)
            x = torch.where(fill, torch.bernoulli(p).long(), x)
            last = torch.where(fill, p, last)

        p_inits.append(p_init.cpu().numpy())
        p_lasts.append(last.cpu().numpy())
        ys.append(batch['y'].cpu().numpy())
        pats.append(batch['patient'].cpu().numpy())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return (
        np.concatenate(p_inits, axis=0),
        np.concatenate(p_lasts, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(pats, axis=0),
        elapsed,
    )


def gather_experts_init_last(models, dl, w, device, eta=0.2, eval_steps=16, seed=2026):
    inits, lasts = [], []
    y_ref = pat_ref = None
    total_time = 0.0
    for i, model in enumerate(models):
        torch.manual_seed(seed + i)
        torch.cuda.manual_seed_all(seed + i)
        pi, pl, y, pat, dt = sample_init_and_last(model, dl, w, device, eta=eta, eval_steps=eval_steps)
        inits.append(pi)
        lasts.append(pl)
        y_ref, pat_ref = y, pat
        total_time += dt
    return np.stack(inits, axis=1), np.stack(lasts, axis=1), y_ref, pat_ref, total_time


def fit_and_predict_moe(records, split, P_val, y_val, pat_val, P_test, top_k=None, folds=5):
    X_val, _ = extract_patient_features(records, split['val'], [P_val[:, e, :] for e in range(P_val.shape[1])])
    X_test, meta_test = extract_patient_features(records, split['test'], [P_test[:, e, :] for e in range(P_test.shape[1])])

    uniq_pats = np.unique(pat_val)
    perm_pats = np.random.default_rng(2026).permutation(uniq_pats)
    fold_bins = np.array_split(perm_pats, folds)

    test_p_folds, test_w_folds = [], []
    for f, ev_pats in enumerate(fold_bins):
        ev_mask = np.isin(pat_val, ev_pats)
        tr_mask = ~ev_mask
        _, _, router, (mu, sd) = train_router_fold(
            X_val[tr_mask], P_val[tr_mask], y_val[tr_mask],
            X_val[ev_mask], P_val[ev_mask],
            top_k=top_k, seed=42 + f,
        )
        with torch.no_grad():
            xt = torch.tensor((X_test - mu) / sd, dtype=torch.float32)
            pt = torch.tensor(P_test, dtype=torch.float32)
            p_t, w_t = router(xt, pt)
            test_p_folds.append(p_t.numpy())
            test_w_folds.append(w_t.numpy())
    return np.mean(test_p_folds, axis=0), np.mean(test_w_folds, axis=0), meta_test


def decode_exact_cap(probability, k, w, gamma=0.40, time_limit=1.0, exact_m=72):
    """CC-SSD decoding with strict candidate subgraph size M = min(m, max(exact_m, k))."""
    m = len(probability)
    k = int(k)
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    score = np.log(p / (1 - p))
    order = np.argsort(-score, kind='stable')
    fallback = np.zeros(m)
    fallback[order[:k]] = 1
    if k == 0 or k == m or gamma == 0:
        return fallback, 'optimal'

    if exact_m is not None and m > exact_m:
        cand_n = min(m, max(int(exact_m), k))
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
        z_idx, i_idx, j_idx,
    ])
    vals = np.concatenate([
        np.ones(cm, dtype=np.float64),
        np.ones(ne), -np.ones(ne),
        np.ones(ne), -np.ones(ne),
        np.ones(ne), -np.ones(ne), -np.ones(ne),
    ])
    n_rows = 1 + 3 * ne
    A = coo_matrix((vals, (rows, cols)), shape=(n_rows, cm + ne)).tocsc()
    lb = np.full(n_rows, -np.inf, dtype=np.float64)
    ub = np.full(n_rows, np.inf, dtype=np.float64)
    lb[0] = ub[0] = float(k)
    ub[1::3] = 0.0
    ub[2::3] = 0.0
    lb[3::3] = -1.0
    c = np.concatenate([-sub_score, np.full(ne, float(gamma), dtype=np.float64)])
    integrality = np.concatenate([np.ones(cm, dtype=np.int8), np.zeros(ne, dtype=np.int8)])
    res = milp(c=c, integrality=integrality, bounds=Bounds(0.0, 1.0),
               constraints=LinearConstraint(A, lb, ub), options={'time_limit': time_limit})
    if res.x is not None and np.isfinite(res.x[:cm]).all():
        sub_y = np.round(res.x[:cm]).astype(np.float64)
        if int(sub_y.sum()) == k:
            y = np.zeros(m)
            y[idx] = sub_y
            return y, ('optimal' if res.status == 0 else 'feasible_unproven')
    return fallback, 'fallback'


def eval_test_probs(probs, y_test, pat_test, w, kmax, gamma=0.40, bias=-0.5, top_m=72, workers=8, strict_m=False):
    rank = ranking_metrics(y_test, probs, pat_test)
    ks = np.clip(np.round(probs.sum(1) + bias), 1, kmax).astype(int)
    t0 = time.perf_counter()
    if strict_m:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(lambda args: decode_exact_cap(*args), [(probs[i], ks[i], w, gamma, 1.0, top_m) for i in range(len(probs))]))
        preds = np.stack([o[0] for o in outs], axis=0)
        states = [o[1] for o in outs]
    else:
        preds, states = decode_all(probs, ks, w, gamma, 1.0, top_m=top_m, workers=workers, fast=False)
    dec_time = time.perf_counter() - t0
    res = metrics(y_test, preds, pat_test, w, ranking=rank)
    res.pop('threshold', None)
    res['count_mae'] = float(np.abs(ks - y_test.sum(1)).mean())
    res['decode_time_sec'] = round(dec_time, 2)
    status_counts = {k: states.count(k) for k in sorted(set(states))}
    res['decode_status'] = status_counts
    res['optimal_pct'] = round(100.0 * status_counts.get('optimal', 0) / len(states), 2)
    res['fallback_cnt'] = int(status_counts.get('fallback', 0))
    return res


def main():
    device = 'cuda:0'
    data_dir = os.environ.get('DATA_DIR', 'data/mimic-iii_atc4_all')
    ckpt_dir = ROOT / 'checkpoints' / 'mimic-iii_atc4_all'
    out_dir = ROOT / 'results' / 'mimic-iii_atc4_all' / 'hyperparam_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = discover_experts(ckpt_dir)
    names = [s[0] for s in specs]
    print(f'[Init] Loaded {len(specs)} experts: {names}', flush=True)

    records, sizes, w, info = load_data(data_dir)
    split = make_split(records, info, out_dir / 'split.json', seed=2026, mode='ordered')
    atc, d_hier, p_hier = load_hierarchies(data_dir, sizes)
    co_adj = training_cooccurrence(records, split['train'], sizes[2])

    val_dl = DataLoader(Visits(records, split['val'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=True)
    test_dl = DataLoader(Visits(records, split['test'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=True)

    models = []
    kmax = None
    for _, arch, ckpt in specs:
        m, st = load_expert_model(arch, ckpt, sizes, atc, d_hier, p_hier, co_adj, w, device)
        kmax = st['kmax']
        models.append(m)

    results = {'dataset': 'mimic-iii_atc4_all', 'experts': names, 'default': {
        'steps': 16, 'eta': 0.2, 'blend': 0.9, 'top_k': None, 'E': 8, 'top_m': 72, 'bias': -0.5, 'gamma': 0.40
    }}

    # Cache default (S=16, eta=0.2) init & last once
    print('\n=== Caching default (S=16, eta=0.2) expert outputs ===', flush=True)
    V_init, V_last, y_val, pat_val, _ = gather_experts_init_last(models, val_dl, w, device, eta=0.2, eval_steps=16)
    T_init, T_last, y_test, pat_test, t_def = gather_experts_init_last(models, test_dl, w, device, eta=0.2, eval_steps=16)
    P_val_def = 0.9 * V_init + 0.1 * V_last
    P_test_def = 0.9 * T_init + 0.1 * T_last
    p_moe_def, w_moe_def, meta_test_def = fit_and_predict_moe(records, split, P_val_def, y_val, pat_val, P_test_def, top_k=None)

    # 1. Trajectory blend factor alpha_blend
    print('\n=== [1/6] Trajectory Blend alpha_blend ===', flush=True)
    blend_rows = []
    for a in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
        pv = a * V_init + (1.0 - a) * V_last
        pt = a * T_init + (1.0 - a) * T_last
        pm, _, _ = fit_and_predict_moe(records, split, pv, y_val, pat_val, pt, top_k=None)
        r = eval_test_probs(pm, y_test, pat_test, w, kmax, gamma=0.40, bias=-0.5, top_m=72)
        r['blend'] = a
        blend_rows.append(r)
        print(f"  blend={a:.1f} -> jac={r['jaccard']:.4f} f1={r['f1']:.4f} prauc={r['prauc']:.4f} ddi={r['ddi']:.4f}", flush=True)
    results['blend'] = blend_rows

    # 2. MoE Sparse Top-K
    print('\n=== [2/6] MoE Sparse Routing Top-K ===', flush=True)
    topk_rows = []
    for tk in [1, 2, 3, 4, 6, None]:
        pm, wm, meta = fit_and_predict_moe(records, split, P_val_def, y_val, pat_val, P_test_def, top_k=tk)
        r = eval_test_probs(pm, y_test, pat_test, w, kmax, gamma=0.40, bias=-0.5, top_m=72)
        is_fu = meta['is_followup'] == 1
        r['top_k'] = 'Soft (8)' if tk is None else tk
        r['v3_first_visit_pct'] = round(100.0 * float(wm[~is_fu, 0].mean()), 2)
        r['v3_followup_pct'] = round(100.0 * float(wm[is_fu, 0].mean()), 2)
        topk_rows.append(r)
        print(f"  top_k={r['top_k']} -> jac={r['jaccard']:.4f} f1={r['f1']:.4f} prauc={r['prauc']:.4f} ddi={r['ddi']:.4f} v3_wt={r['v3_first_visit_pct']}%->{r['v3_followup_pct']}%", flush=True)
    results['top_k'] = topk_rows

    # 3. Expert Pool Size E
    print('\n=== [3/6] Expert Pool Size E ===', flush=True)
    name_to_idx = {n: i for i, n in enumerate(names)}
    subsets = [
        (1, ['v6_nbr1']),
        (2, ['v3_diag', 'v6_nbr1']),
        (4, ['v3_diag', 'v4_hist1', 'v5_rank1', 'v6_nbr1']),
        (6, ['v3_diag', 'v4_hist1', 'v4_hist2', 'v5_rank1', 'v6_nbr1', 'v6_nbr2']),
        (8, names),
    ]
    pool_rows = []
    for E, sub_names in subsets:
        idxs = [name_to_idx[n] for n in sub_names]
        if E == 1:
            pm = P_test_def[:, idxs[0], :]
        else:
            pm, _, _ = fit_and_predict_moe(records, split, P_val_def[:, idxs, :], y_val, pat_val, P_test_def[:, idxs, :], top_k=None)
        r = eval_test_probs(pm, y_test, pat_test, w, kmax, gamma=0.40, bias=-0.5, top_m=72)
        r['num_experts'] = E
        r['subset'] = sub_names
        pool_rows.append(r)
        print(f"  E={E} ({','.join(sub_names)}) -> jac={r['jaccard']:.4f} f1={r['f1']:.4f} prauc={r['prauc']:.4f} ddi={r['ddi']:.4f}", flush=True)
    results['num_experts'] = pool_rows

    # 4. CC-SSD Candidate Subgraph Size M & Cardinality Bias b_k
    print('\n=== [4/6] CC-SSD Candidate Subgraph Size M ===', flush=True)
    m_rows = []
    for M in [32, 48, 72, 100, 150, 317]:
        r = eval_test_probs(p_moe_def, y_test, pat_test, w, kmax, gamma=0.40, bias=-0.5, top_m=M, strict_m=True)
        r['top_m'] = M
        m_rows.append(r)
        print(f"  M={M:3d} -> jac={r['jaccard']:.4f} ddi={r['ddi']:.4f} opt={r['optimal_pct']}% fb={r['fallback_cnt']} time={r['decode_time_sec']}s", flush=True)
    results['top_m'] = m_rows

    print('\n=== [4b/6] Cardinality Calibration Bias b_k ===', flush=True)
    bias_rows = []
    for bk in [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0]:
        r = eval_test_probs(p_moe_def, y_test, pat_test, w, kmax, gamma=0.40, bias=bk, top_m=72)
        r['bias'] = bk
        bias_rows.append(r)
        print(f"  bias={bk:+.1f} -> jac={r['jaccard']:.4f} f1={r['f1']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} ddi={r['ddi']:.4f} med={r['avg_med']:.2f} mae={r['count_mae']:.2f}", flush=True)
    results['bias'] = bias_rows

    # 5. Orthogonal DDI Guidance Step Size eta
    print('\n=== [5/6] Orthogonal DDI Guidance Step Size eta ===', flush=True)
    eta_rows = []
    for eta in [0.0, 0.1, 0.2, 0.5, 1.0]:
        if eta == 0.2:
            pm = p_moe_def
        else:
            vi, vl, _, _, _ = gather_experts_init_last(models, val_dl, w, device, eta=eta, eval_steps=16)
            ti, tl, _, _, _ = gather_experts_init_last(models, test_dl, w, device, eta=eta, eval_steps=16)
            pm, _, _ = fit_and_predict_moe(records, split, 0.9 * vi + 0.1 * vl, y_val, pat_val, 0.9 * ti + 0.1 * tl, top_k=None)
        r0 = eval_test_probs(pm, y_test, pat_test, w, kmax, gamma=0.0, bias=-0.5, top_m=72)
        r4 = eval_test_probs(pm, y_test, pat_test, w, kmax, gamma=0.40, bias=-0.5, top_m=72)
        row = {
            'eta': eta,
            'prauc': r4['prauc'],
            'gamma_0': {'jaccard': r0['jaccard'], 'f1': r0['f1'], 'ddi': r0['ddi'], 'avg_med': r0['avg_med']},
            'gamma_0.40': {'jaccard': r4['jaccard'], 'f1': r4['f1'], 'ddi': r4['ddi'], 'avg_med': r4['avg_med']},
        }
        eta_rows.append(row)
        print(f"  eta={eta:.1f} -> prauc={r4['prauc']:.4f} | g=0: jac={r0['jaccard']:.4f} ddi={r0['ddi']:.4f} | g=0.40: jac={r4['jaccard']:.4f} ddi={r4['ddi']:.4f}", flush=True)
    results['eta'] = eta_rows

    # 6. Reverse Diffusion Steps S
    print('\n=== [6/6] Reverse Diffusion Steps S ===', flush=True)
    step_rows = []
    for S in [1, 2, 4, 8, 16, 32]:
        if S == 16:
            pm, stime = p_moe_def, t_def
        else:
            vi, vl, _, _, _ = gather_experts_init_last(models, val_dl, w, device, eta=0.2, eval_steps=S)
            ti, tl, _, _, stime = gather_experts_init_last(models, test_dl, w, device, eta=0.2, eval_steps=S)
            pm, _, _ = fit_and_predict_moe(records, split, 0.9 * vi + 0.1 * vl, y_val, pat_val, 0.9 * ti + 0.1 * tl, top_k=None)
        r = eval_test_probs(pm, y_test, pat_test, w, kmax, gamma=0.40, bias=-0.5, top_m=72)
        r['steps'] = S
        r['sample_time_sec'] = round(stime, 2)
        r['ms_per_visit'] = round(1000.0 * stime / len(y_test), 2)
        step_rows.append(r)
        print(f"  S={S:2d} -> jac={r['jaccard']:.4f} f1={r['f1']:.4f} prauc={r['prauc']:.4f} ddi={r['ddi']:.4f} sample_time={r['sample_time_sec']}s ({r['ms_per_visit']} ms/visit)", flush=True)
    results['steps'] = step_rows

    out_path = out_dir / 'sweep_results.json'
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f'\nSaved full hyperparameter sweep to {out_path}', flush=True)


if __name__ == '__main__':
    main()
