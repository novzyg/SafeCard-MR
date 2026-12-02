import os
"""Evaluate all 13 training-level hyperparameter sweep checkpoints with exact CC-SSD on Held-Out Test."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_data, make_split, Visits, collate, training_cooccurrence
from src.metrics import metrics, ranking_metrics
from run import load_hierarchies, sample_all, decode_all
from moe_router import load_expert_model


EXPERIMENTS = {
    'jaccard_weight': [
        ('0.00', 'jac_0.0'),
        ('0.20', 'jac_0.2'),
        ('0.45 (默认)', 'baseline'),
        ('0.80', 'jac_0.8'),
    ],
    'count_weight': [
        ('0.00', 'count_0.0'),
        ('0.03 (默认)', 'baseline'),
        ('0.20', 'count_0.2'),
        ('1.00', 'count_1.0'),
    ],
    'cross_layers': [
        ('0', 'cross_0'),
        ('1', 'cross_1'),
        ('2 (默认)', 'baseline'),
        ('3', 'cross_3'),
    ],
    'dim': [
        ('128', 'dim_128'),
        ('192', 'dim_192'),
        ('256 (默认)', 'baseline'),
        ('320', 'dim_320'),
    ],
}


def main():
    device = 'cuda:0'
    data_dir = os.environ.get('DATA_DIR', 'data/mimic-iii_atc4_all')
    run_base = ROOT / 'runs' / 'mimic-iii_atc4_all' / 'train_sweep'
    out_dir = ROOT / 'results' / 'mimic-iii_atc4_all' / 'hyperparam_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)

    records, sizes, w, info = load_data(data_dir)
    split = make_split(records, info, out_dir / 'split.json', seed=2026, mode='ordered')
    atc, d_hier, p_hier = load_hierarchies(data_dir, sizes)
    co_adj = training_cooccurrence(records, split['train'], sizes[2])

    test_dl = DataLoader(Visits(records, split['test'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)

    unique_runs = sorted({run_name for group in EXPERIMENTS.values() for _, run_name in group})
    cache = {}
    for name in unique_runs:
        ckpt = run_base / name / 'best_prauc.pt'
        model, state = load_expert_model('v6', str(ckpt), sizes, atc, d_hier, p_hier, co_adj, w, device)
        n_params = sum(p.numel() for p in model.parameters())
        kmax = state['kmax']
        sub_cfg = {
            **state['config'],
            'device': device,
            'eta': 0.2,
            'remask': True,
            'remask_mode': 'conflict',
            'unmask_mode': 'random',
            'blend': 0.9,
        }
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        out = sample_all(model, test_dl, w, sub_cfg)
        probs, y, pat = out['probability'], out['y'], out['patient']
        rank = ranking_metrics(y, probs, pat)
        ks = np.clip(np.round(probs.sum(1) - 0.5), 1, kmax).astype(int)
        preds, states = decode_all(probs, ks, w, 0.40, 1.0, top_m=72, workers=8, fast=False)
        res = metrics(y, preds, pat, w, ranking=rank)
        res.pop('threshold', None)
        res['count_mae'] = float(np.abs(ks - y.sum(1)).mean())
        res['head_count_mae'] = float(np.abs(out['count'] - y.sum(1)).mean())
        res['params_m'] = round(n_params / 1e6, 2)
        res['best_epoch'] = int(state.get('epoch', -1))
        cache[name] = res
        print(f"[{name:10s}] params={res['params_m']:.2f}M ep={res['best_epoch']:2d} -> jac={res['jaccard']:.4f} f1={res['f1']:.4f} prauc={res['prauc']:.4f} ddi={res['ddi']:.4f} med={res['avg_med']:.2f} mae={res['count_mae']:.2f} (head_mae={res['head_count_mae']:.2f})", flush=True)
        del model
        torch.cuda.empty_cache()

    grouped = {'dataset': 'mimic-iii_atc4_all', 'arch': 'v6', 'epochs': 24, 'eval_cfg': {'eta': 0.2, 'blend': 0.9, 'gamma': 0.40, 'bias': -0.5, 'top_m': 72}}
    for gname, items in EXPERIMENTS.items():
        grouped[gname] = [{**cache[rname], 'value': label, 'run': rname} for label, rname in items]

    out_path = out_dir / 'train_sweep_results.json'
    out_path.write_text(json.dumps(grouped, indent=2, ensure_ascii=False))
    print(f'\nSaved training hyperparameter sweep to {out_path}', flush=True)


if __name__ == '__main__':
    main()
