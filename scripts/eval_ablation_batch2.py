import os
"""Evaluate Batch 2 training ablations with exact CC-SSD on Held-Out Test."""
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


def main():
    device = 'cuda:0'
    data_dir = os.environ.get('DATA_DIR', 'data/mimic-iii_atc4_all')
    run_base = ROOT / 'runs' / 'mimic-iii_atc4_all' / 'ablation_train'
    out_dir = ROOT / 'results' / 'mimic-iii_atc4_all' / 'ablation'
    out_dir.mkdir(parents=True, exist_ok=True)

    records, sizes, w, info = load_data(data_dir)
    split = make_split(records, info, out_dir / 'split.json', seed=2026, mode='ordered')
    atc_orig, d_hier_orig, p_hier_orig = load_hierarchies(data_dir, sizes)
    co_orig = training_cooccurrence(records, split['train'], sizes[2])

    test_dl = DataLoader(Visits(records, split['test'], sizes[2]), batch_size=256, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)

    cases = [
        ('w/o Drug Graph Propagation', 'wo_drug_graph', atc_orig, d_hier_orig, p_hier_orig, None, None),
        ('w/o ICD-9 Hierarchy', 'wo_icd_hier', atc_orig, None, None, co_orig, w),
        ('w/o ATC Hierarchy', 'wo_atc_hier', np.zeros_like(atc_orig), d_hier_orig, p_hier_orig, co_orig, w),
        ('+ Train-Time Soft-DDI Loss (w=0.5)', 'train_ddi_loss', atc_orig, d_hier_orig, p_hier_orig, co_orig, w),
    ]
    rows = []
    for label, name, atc, dh, ph, co, da in cases:
        ckpt = run_base / name / 'best_prauc.pt'
        model, state = load_expert_model('v6', str(ckpt), sizes, atc, dh, ph, co, da, device)
        n_params = sum(p.numel() for p in model.parameters())
        kmax = state['kmax']
        sub_cfg = {**state['config'], 'device': device, 'eta': 0.2, 'remask': True, 'remask_mode': 'conflict', 'unmask_mode': 'random', 'blend': 0.9}
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        out = sample_all(model, test_dl, w, sub_cfg)
        probs, y, pat = out['probability'], out['y'], out['patient']
        rank = ranking_metrics(y, probs, pat)
        ks = np.clip(np.round(probs.sum(1) - 0.5), 1, kmax).astype(int)
        preds, _ = decode_all(probs, ks, w, 0.40, 1.0, top_m=72, workers=8, fast=False)
        res = metrics(y, preds, pat, w, ranking=rank)
        res.pop('threshold', None)
        # Also evaluate gamma=0 (raw) for train_ddi_loss comparison
        preds0, _ = decode_all(probs, ks, w, 0.0, 1.0, top_m=72, workers=8, fast=False)
        res0 = metrics(y, preds0, pat, w, ranking=rank)
        res['variant'] = label
        res['run'] = name
        res['params_m'] = round(n_params / 1e6, 2)
        res['count_mae'] = float(np.abs(ks - y.sum(1)).mean())
        res['raw_gamma0_jac'] = round(float(res0['jaccard']), 4)
        res['raw_gamma0_ddi'] = round(float(res0['ddi']), 4)
        rows.append(res)
        print(f"  {label:38s} ({res['params_m']:.2f}M) | g=0.40: jac={res['jaccard']:.4f} f1={res['f1']:.4f} prauc={res['prauc']:.4f} ddi={res['ddi']:.4f} | g=0: jac={res['raw_gamma0_jac']:.4f} ddi={res['raw_gamma0_ddi']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    (out_dir / 'ablation_batch2.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f'\nSaved Batch 2 ablations to {out_dir / "ablation_batch2.json"}', flush=True)


if __name__ == '__main__':
    main()
