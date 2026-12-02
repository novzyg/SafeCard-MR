"""Standalone Patient-Conditioned Mixture-of-Experts (MoE) Router (method_v8_moe).

Supports all 4 MIMIC-III / MIMIC-IV ATC-3 / ATC-4 datasets, automatic expert discovery
from --ckpt-dir, 5-fold patient-level OOF router training, exact MILP decoding, and
multi-level DDI Pareto curve generation.
"""
import argparse
import importlib
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import load_data, make_split, Visits, collate, training_cooccurrence
from src.metrics import metrics, ranking_metrics
from run import load_hierarchies, sample_all, decode_all, save

EXPERT_MODULES = {
    'v3': 'src.experts.v3_diag',
    'v4': 'src.experts.v4_hist',
    'v5': 'src.experts.v5_rank',
    'v6': 'src.experts.v6_nbr',
}


def discover_experts(ckpt_dir):
    root = Path(ckpt_dir)
    specs = []
    for p in sorted(root.glob('*.pt')):
        stem = p.stem
        arch = stem.split('_')[0]
        if arch in EXPERT_MODULES:
            specs.append((stem, arch, str(p)))
    if not specs:
        raise FileNotFoundError(f'No expert checkpoints (v3_*/v4_*/v5_*/v6_*.pt) found in {ckpt_dir}')
    return specs


def load_expert_model(arch_key, ckpt_path, sizes, atc, d_hier, p_hier, co_adj, w, device):
    mod = importlib.import_module(EXPERT_MODULES[arch_key])
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = state['config']
    kw = dict(
        diag_hier=d_hier,
        proc_hier=p_hier,
        co_adj=co_adj,
        ddi_adj=w,
        code_dim=cfg.get('code_dim', 128),
        cross_layers=cfg.get('cross_layers', 2),
        hist_drop=cfg.get('hist_drop', 0.15),
    )
    sig = inspect.signature(mod.Model.__init__).parameters
    kw = {k: v for k, v in kw.items() if k in sig}
    model = mod.Model(
        sizes, atc, state['kmax'], cfg['dim'], cfg['heads'], cfg['layers'], cfg['dropout'], cfg['steps'], **kw
    ).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    return model, state


def extract_patient_features(records, patient_ids, expert_probs):
    feats = []
    meta = {'is_followup': [], 'num_diag': [], 'num_proc': []}
    idx = 0
    for pid in patient_ids:
        hist_d = set()
        for t, visit in enumerate(records[pid]):
            cur_d = set(visit[0])
            cur_p = set(visit[1])
            has_hist = 1.0 if t > 0 else 0.0
            if t > 0:
                prev_d = set(records[pid][t - 1][0])
                diag_sim = len(cur_d & prev_d) / max(1, len(cur_d | prev_d))
                prev_med_cnt = float(len(records[pid][t - 1][2]))
            else:
                diag_sim = 0.0
                prev_med_cnt = 0.0

            row = [
                has_hist,
                np.log1p(t),
                np.log1p(len(cur_d)),
                np.log1p(len(cur_p)),
                np.log1p(len(hist_d)),
                diag_sim,
                np.log1p(prev_med_cnt),
            ]
            for ep in expert_probs:
                p = np.clip(ep[idx], 1e-6, 1.0 - 1e-6)
                ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)).mean()
                row.append(float(ent))
                row.append(float(np.log1p(p.sum())))
            feats.append(row)
            meta['is_followup'].append(int(t > 0))
            meta['num_diag'].append(len(cur_d))
            meta['num_proc'].append(len(cur_p))
            hist_d.update(cur_d)
            idx += 1
    return np.asarray(feats, dtype=np.float32), {k: np.asarray(v) for k, v in meta.items()}


class PatientMoERouter(nn.Module):
    def __init__(self, in_dim, num_experts, hidden=16, dropout=0.3, top_k=None):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.linear = nn.Linear(in_dim, num_experts)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_experts),
        )
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.temp = nn.Parameter(torch.tensor(1.0))

    def weights(self, x):
        logits = (self.linear(x) + 0.5 * self.mlp(x)) / self.temp.clamp(0.3, 3.0)
        if self.top_k is not None and self.top_k < self.num_experts:
            vals, idx = torch.topk(logits, self.top_k, dim=-1)
            masked = torch.full_like(logits, -1e9)
            masked.scatter_(-1, idx, vals)
            return F.softmax(masked, dim=-1)
        return F.softmax(logits, dim=-1)

    def forward(self, x, expert_probs):
        w = self.weights(x)
        p = (w[:, :, None] * expert_probs).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
        return p, w


def train_router_fold(X_tr, P_tr, Y_tr, X_ev, P_ev, top_k=None, epochs=120, lr=8e-3, wd=1e-1, ent_reg=0.015, seed=42):
    torch.manual_seed(seed)
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-6
    xtr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    xev = torch.tensor((X_ev - mu) / sd, dtype=torch.float32)
    ptr = torch.tensor(P_tr, dtype=torch.float32)
    pev = torch.tensor(P_ev, dtype=torch.float32)
    ytr = torch.tensor(Y_tr, dtype=torch.float32)

    router = PatientMoERouter(X_tr.shape[1], P_tr.shape[1], hidden=16, dropout=0.3, top_k=top_k)
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        router.train()
        opt.zero_grad()
        p, w = router(xtr, ptr)
        bce = F.binary_cross_entropy(p, ytr)
        inter = (p * ytr).sum(-1)
        union = p.sum(-1) + ytr.sum(-1) - inter
        sjac = (1.0 - (inter + 1.0) / (union + 1.0)).mean()
        w_mean = w.mean(0).clamp_min(1e-8)
        bal_ent = -(w_mean * w_mean.log()).sum()
        loss = bce + 0.35 * sjac - ent_reg * bal_ent
        loss.backward()
        opt.step()

    router.eval()
    with torch.no_grad():
        p_ev, w_ev = router(xev, pev)
    return p_ev.numpy(), w_ev.numpy(), router, (mu, sd)


def gather_all_experts(specs, dl, sizes, atc, d_hier, p_hier, co_adj, w, device, eta=0.2, blend=0.9):
    probs, counts = [], []
    y_ref = pat_ref = vis_ref = None
    kmax = None
    for _, arch, ckpt in specs:
        model, state = load_expert_model(arch, ckpt, sizes, atc, d_hier, p_hier, co_adj, w, device)
        kmax = state['kmax']
        sub_cfg = {
            **state['config'],
            'device': device,
            'eta': eta,
            'remask': True,
            'remask_mode': 'conflict',
            'unmask_mode': 'random',
            'blend': blend,
        }
        out = sample_all(model, dl, w, sub_cfg)
        probs.append(out['probability'])
        counts.append(out['count'])
        y_ref, pat_ref, vis_ref = out['y'], out['patient'], out['visit']
        del model
        torch.cuda.empty_cache()
    return np.stack(probs, axis=1), np.stack(counts, axis=1), y_ref, pat_ref, vis_ref, kmax


def eval_pareto_exact(probs, y, pat, w, rank, kmax, bias, gammas, solver_seconds, top_m, workers):
    ks = np.clip(np.round(probs.sum(1) + bias), 1, kmax).astype(int)
    rows = []
    for g in gammas:
        preds, states = decode_all(probs, ks, w, g, solver_seconds, top_m=top_m, workers=workers, fast=False)
        res = metrics(y, preds, pat, w, ranking=rank)
        res.pop('threshold')
        res['gamma'] = float(g)
        res['bias'] = float(bias)
        res['count_mae'] = float(np.abs(ks - y.sum(1)).mean())
        res['decode_status'] = {k: states.count(k) for k in sorted(set(states))}
        rows.append(res)
        print(f"  PARETO(MILP) g={g:.2f} -> jac={res['jaccard']:.4f} visit_jac={res['visit_jaccard']:.4f} ddi={res['ddi']:.4f} f1={res['f1']:.4f} prauc={res['prauc']:.4f} med={res['avg_med']:.2f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/mimic-iii_atc4_all')
    ap.add_argument('--ckpt-dir', default='checkpoints/mimic-iii_atc4_all')
    ap.add_argument('--output', default='results/mimic-iii_atc4_all/soft_moe')
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--eta', type=float, default=0.2)
    ap.add_argument('--blend', type=float, default=0.9)
    ap.add_argument('--ddi-cap', type=float, default=0.197)
    ap.add_argument('--top-k', type=int, default=None, help='Sparse Top-K experts (None = Soft-MoE)')
    ap.add_argument('--top-m', type=int, default=72)
    ap.add_argument('--solver-seconds', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--pareto-gammas', type=float, nargs='+', default=[0.0, 0.10, 0.20, 0.30, 0.40, 0.55, 0.75])
    ap.add_argument('--run-test', action='store_true')
    args = ap.parse_args()

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    specs = discover_experts(args.ckpt_dir)
    names = [s[0] for s in specs]
    print(f'Loaded {len(specs)} experts from {args.ckpt_dir}: {names}', flush=True)

    records, sizes, w, info = load_data(args.data)
    split = make_split(records, info, root / 'split.json', seed=2026, mode='ordered')
    atc, d_hier, p_hier = load_hierarchies(args.data, sizes)
    co_adj = training_cooccurrence(records, split['train'], sizes[2])

    val_dl = DataLoader(Visits(records, split['val'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=True)
    P_val, _, y_val, pat_val, _, kmax = gather_all_experts(specs, val_dl, sizes, atc, d_hier, p_hier, co_adj, w, args.device, args.eta, args.blend)
    X_val, meta_val = extract_patient_features(records, split['val'], [P_val[:, e, :] for e in range(P_val.shape[1])])

    uniq_pats = np.unique(pat_val)
    perm_pats = np.random.default_rng(2026).permutation(uniq_pats)
    fold_bins = np.array_split(perm_pats, args.folds)

    oof_p = np.zeros_like(y_val, dtype=np.float32)
    oof_w = np.zeros((len(y_val), P_val.shape[1]), dtype=np.float32)
    fold_routers = []
    for f, ev_pats in enumerate(fold_bins):
        ev_mask = np.isin(pat_val, ev_pats)
        tr_mask = ~ev_mask
        p_ev, w_ev, router, norm_stats = train_router_fold(
            X_val[tr_mask], P_val[tr_mask], y_val[tr_mask],
            X_val[ev_mask], P_val[ev_mask],
            top_k=args.top_k, seed=42 + f,
        )
        oof_p[ev_mask] = p_ev
        oof_w[ev_mask] = w_ev
        fold_routers.append((router, norm_stats))

    val_rank = ranking_metrics(y_val, oof_p, pat_val)
    unif_rank = ranking_metrics(y_val, P_val.mean(1), pat_val)
    print(f"VAL OOF MoE (top_k={args.top_k}) PRAUC = {val_rank['prauc']:.4f} (vs uniform {unif_rank['prauc']:.4f})", flush=True)

    f_mask = meta_val['is_followup'] == 0
    r_mask = meta_val['is_followup'] == 1
    routing_summary = {
        'names': names,
        'overall_mean_weight': {n: round(float(oof_w[:, i].mean()), 4) for i, n in enumerate(names)},
        'first_visit_mean_weight': {n: round(float(oof_w[f_mask, i].mean()), 4) for i, n in enumerate(names)},
        'followup_visit_mean_weight': {n: round(float(oof_w[r_mask, i].mean()), 4) for i, n in enumerate(names)},
    }
    print('=== ROUTING WEIGHTS (VAL OOF) ===', flush=True)
    print(json.dumps(routing_summary, indent=2), flush=True)

    # Validation grid search over (bias, gamma)
    grid_rows = []
    for bias in [-1.5, -1.0, -0.5, 0.0, 0.5]:
        ks = np.clip(np.round(oof_p.sum(1) + bias), 1, kmax).astype(int)
        for gamma in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.55, 0.70]:
            preds, _ = decode_all(oof_p, ks, w, gamma, args.solver_seconds, fast=True)
            res = metrics(y_val, preds, pat_val, w, ranking=val_rank)
            res.pop('threshold')
            grid_rows.append({'bias': bias, 'gamma': gamma, 'jaccard': res['jaccard'], 'ddi': res['ddi'], 'f1': res['f1'], 'avg_med': res['avg_med'], 'prauc': res['prauc']})
    save(root / 'val_grid.json', grid_rows)

    near = [r for r in grid_rows if r['ddi'] <= args.ddi_cap + 0.008]
    if not near:
        near = sorted(grid_rows, key=lambda r: (r['ddi'], -r['jaccard']))[:3]
    else:
        near.sort(key=lambda r: (r['jaccard'], -r['ddi']), reverse=True)
    shortlist = near[:3]

    best_exact = None
    best_cfg = None
    for cand in shortlist:
        ks = np.clip(np.round(oof_p.sum(1) + cand['bias']), 1, kmax).astype(int)
        val_preds, val_states = decode_all(oof_p, ks, w, cand['gamma'], args.solver_seconds, top_m=args.top_m, workers=args.workers, fast=False)
        val_res = metrics(y_val, val_preds, pat_val, w, ranking=val_rank)
        val_res.pop('threshold')
        val_res['count_mae'] = float(np.abs(ks - y_val.sum(1)).mean())
        val_res['decode_status'] = {k: val_states.count(k) for k in sorted(set(val_states))}
        if val_res['ddi'] <= args.ddi_cap or best_exact is None:
            if best_exact is None or (val_res['ddi'] <= args.ddi_cap and (best_exact['ddi'] > args.ddi_cap or (val_res['jaccard'], -val_res['ddi']) > (best_exact['jaccard'], -best_exact['ddi']))):
                best_exact = val_res
                best_cfg = {'experts': specs, 'top_k': args.top_k, 'eta': args.eta, 'blend': args.blend, **cand, 'top_m': args.top_m, 'ddi_cap': args.ddi_cap}

    best_exact['routing_summary'] = routing_summary
    best_exact['selected_config'] = best_cfg
    save(root / 'val_metrics.json', best_exact)
    print('=== SELECTED VAL OOF MoE (EXACT MILP) ===', flush=True)
    print(json.dumps(best_exact, indent=2), flush=True)

    print('=== VAL PARETO CURVE (EXACT MILP) ===', flush=True)
    val_pareto = eval_pareto_exact(oof_p, y_val, pat_val, w, val_rank, kmax, best_cfg['bias'], args.pareto_gammas, args.solver_seconds, args.top_m, args.workers)
    save(root / 'val_pareto.json', val_pareto)

    if args.run_test:
        test_dl = DataLoader(Visits(records, split['test'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=True)
        P_te, _, y_te, pat_te, vis_te, _ = gather_all_experts(specs, test_dl, sizes, atc, d_hier, p_hier, co_adj, w, args.device, args.eta, args.blend)
        X_te, meta_te = extract_patient_features(records, split['test'], [P_te[:, e, :] for e in range(P_te.shape[1])])

        te_ps, te_ws = [], []
        pte_t = torch.tensor(P_te, dtype=torch.float32)
        for router, (mu, sd) in fold_routers:
            xte_t = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
            with torch.no_grad():
                p_t, w_t = router(xte_t, pte_t)
            te_ps.append(p_t.numpy())
            te_ws.append(w_t.numpy())
        test_p = np.mean(te_ps, axis=0)
        test_w = np.mean(te_ws, axis=0)

        test_rank = ranking_metrics(y_te, test_p, pat_te)
        test_ks = np.clip(np.round(test_p.sum(1) + best_cfg['bias']), 1, kmax).astype(int)
        test_preds, test_states = decode_all(test_p, test_ks, w, best_cfg['gamma'], args.solver_seconds, top_m=args.top_m, workers=args.workers, fast=False)
        test_res = metrics(y_te, test_preds, pat_te, w, ranking=test_rank)
        test_res.pop('threshold')
        test_res['count_mae'] = float(np.abs(test_ks - y_te.sum(1)).mean())
        test_res['decode_status'] = {k: test_states.count(k) for k in sorted(set(test_states))}
        f_te = meta_te['is_followup'] == 0
        r_te = meta_te['is_followup'] == 1
        test_res['routing_summary'] = {
            'overall_mean_weight': {n: round(float(test_w[:, i].mean()), 4) for i, n in enumerate(names)},
            'first_visit_mean_weight': {n: round(float(test_w[f_te, i].mean()), 4) for i, n in enumerate(names)},
            'followup_visit_mean_weight': {n: round(float(test_w[r_te, i].mean()), 4) for i, n in enumerate(names)},
        }
        test_res['selected_config'] = best_cfg
        save(root / 'test_metrics.json', test_res)
        np.savez_compressed(
            root / 'test_predictions.npz',
            y=y_te,
            probability=test_p,
            router_weights=test_w,
            prediction=test_preds,
            patient=pat_te,
            visit=vis_te,
            count=test_ks,
            decode_status=np.asarray(test_states),
        )
        torch.save({
            'version': 'v8_moe',
            'fold_routers': [(r.state_dict(), mu, sd) for r, (mu, sd) in fold_routers],
            'in_dim': X_val.shape[1],
            'num_experts': P_val.shape[1],
            'top_k': args.top_k,
            'config': best_cfg,
        }, root / 'router.pt')
        print('=== HELD-OUT TEST MoE (EXACT MILP) ===', flush=True)
        print(json.dumps(test_res, indent=2), flush=True)

        print('=== HELD-OUT TEST PARETO CURVE (EXACT MILP) ===', flush=True)
        test_pareto = eval_pareto_exact(test_p, y_te, pat_te, w, test_rank, kmax, best_cfg['bias'], args.pareto_gammas, args.solver_seconds, args.top_m, args.workers)
        save(root / 'test_pareto.json', test_pareto)


if __name__ == '__main__':
    main()
