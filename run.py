import argparse
import importlib
import inspect
import copy
import json
import os
import random
import fcntl
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import dill
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import load_data, make_split, Visits, collate, sha256, training_cooccurrence
from src.metrics import metrics, ranking_metrics
from src.model import Model
from src.inference import sample, decode, decode_fast


def seed(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(n)


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def checkpoint(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def loader(records, ids, m, batch, shuffle=False):
    return DataLoader(Visits(records, ids, m), batch_size=batch, shuffle=shuffle, collate_fn=collate, num_workers=int(os.environ.get('DL_WORKERS', '2')), pin_memory=True)


def move(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


def decode_all(probs, counts, w, gamma, solver_seconds, top_m=72, workers=8, fast=False):
    if fast:
        res = [decode_fast(pi, ki, w, gamma) for pi, ki in zip(probs, counts)]
    else:
        def _one(args):
            pi, ki = args
            return decode(pi, ki, w, gamma, solver_seconds, top_m=top_m)

        if workers > 1 and gamma > 0:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(_one, zip(probs, counts)))
        else:
            res = [_one((pi, ki)) for pi, ki in zip(probs, counts)]
    preds = np.asarray([r[0] for r in res])
    states = [r[1] for r in res]
    return preds, states


def sample_all(model, dl, w, cfg):
    model.eval()
    seed(cfg['eval_seed'])
    rows = {k: [] for k in ['y', 'probability', 'patient', 'visit', 'count']}
    wt = torch.tensor(w, device=cfg['device'])
    remask_mode = cfg.get('remask_mode', 'conflict')
    count_bias = cfg.get('count_bias', 0.0)
    use_amp = cfg.get('amp', True)
    unmask_mode = cfg.get('unmask_mode', 'random')
    blend = cfg.get('blend', 0.7)
    for b in dl:
        p, k = sample(
            model,
            move(b, cfg['device']),
            wt,
            cfg['eta'],
            cfg['remask'],
            remask_mode,
            count_bias,
            use_amp=use_amp,
            unmask_mode=unmask_mode,
            blend=blend,
        )
        rows['probability'].append(p.cpu().numpy())
        rows['count'].append(k.cpu().numpy())
        for key in ['y', 'patient', 'visit']:
            rows[key].append(b[key].numpy())
    return {k: np.concatenate(v) for k, v in rows.items()}


def evaluate(model, dl, w, cfg, fast_decode=False):
    out = sample_all(model, dl, w, cfg)
    preds, states = decode_all(
        out['probability'],
        out['count'],
        w,
        cfg['gamma'],
        cfg['solver_seconds'],
        top_m=cfg.get('top_m', 72),
        workers=cfg.get('decode_workers', 8),
        fast=fast_decode,
    )
    out['prediction'] = preds
    rank = ranking_metrics(out['y'], out['probability'], out['patient'])
    result = metrics(out['y'], out['prediction'], out['patient'], w, ranking=rank)
    result.pop('threshold')
    result['count_mae'] = float(np.abs(out['count'] - out['y'].sum(1)).mean())
    result['decode_status'] = {k: states.count(k) for k in sorted(set(states))}
    out['decode_status'] = np.asarray(states)
    return result, out


def load_hierarchies(data_dir, sizes):
    import re
    voc = dill.load(open(Path(data_dir) / 'voc_final.pkl', 'rb'))
    med_voc = voc['med_voc'].idx2word
    codes = [med_voc[i] for i in range(sizes[2])]
    is_atc4 = all(re.fullmatch('[A-Z][0-9]{2}[A-Z]{2}', x) for x in codes)
    is_atc3 = all(re.fullmatch('[A-Z][0-9]{2}[A-Z]', x) for x in codes)
    if not (is_atc4 or is_atc3):
        raise ValueError(f'Expected ATC3 or ATC4 vocabulary, got sample: {codes[:5]}')
    atc = np.zeros((sizes[2], 4), int)
    prefix_lens = [1, 3, 4, 5] if is_atc4 else [1, 3, 4, 4]
    for j, n in enumerate(prefix_lens):
        mapping = {x: i for i, x in enumerate(sorted({c[:n] for c in codes}))}
        atc[:, j] = [mapping[c[:n]] for c in codes]

    d_voc = voc['diag_voc'].idx2word
    d_codes = [str(d_voc[i]) for i in range(sizes[0])]
    d_p3 = [c.split('.')[0] for c in d_codes]
    d_p2 = [c[:2] for c in d_codes]
    d_hier = np.zeros((sizes[0], 2), int)
    for j, seq in enumerate([d_p3, d_p2]):
        mapping = {x: i for i, x in enumerate(sorted(set(seq)))}
        d_hier[:, j] = [mapping[x] for x in seq]

    p_voc = voc['pro_voc'].idx2word
    p_codes = [str(p_voc[i]) for i in range(sizes[1])]
    p_p2 = [c.split('.')[0] for c in p_codes]
    p_hier = np.zeros((sizes[1], 1), int)
    mapping = {x: i for i, x in enumerate(sorted(set(p_p2)))}
    p_hier[:, 0] = [mapping[x] for x in p_p2]
    return atc, d_hier, p_hier


class ModelEMA:
    def __init__(self, model, decay=0.97):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for ep, mp in zip(self.ema.parameters(), model.parameters()):
            ep.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for eb, mb in zip(self.ema.buffers(), model.buffers()):
            eb.data.copy_(mb.data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['train', 'test', 'tune'])
    ap.add_argument('--version', default='v6')
    ap.add_argument('--arch', default='v6', choices=['v3', 'v4', 'v5', 'v6'])
    ap.add_argument('--data', default='data/mimic-iii_atc4_all')
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--epochs', type=int, default=55)
    ap.add_argument('--patience', type=int, default=14)
    ap.add_argument('--batch-size', type=int, default=192)
    ap.add_argument('--eval-batch-size', type=int, default=256)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--code-dim', type=int, default=128)
    ap.add_argument('--cross-layers', type=int, default=2)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--dropout', type=float, default=0.35)
    ap.add_argument('--code-drop', type=float, default=0.20)
    ap.add_argument('--hist-drop', type=float, default=0.08)
    ap.add_argument('--zlpr-weight', type=float, default=0.08)
    ap.add_argument('--label-smoothing', type=float, default=0.0)
    ap.add_argument('--ema-decay', type=float, default=0.97)
    ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--weight-decay', type=float, default=2e-2)
    ap.add_argument('--count-weight', type=float, default=0.03)
    ap.add_argument('--jaccard-weight', type=float, default=0.40)
    ap.add_argument('--ddi-weight', type=float, default=0.0)
    ap.add_argument('--ddi-target', type=float, default=0.16)
    ap.add_argument('--eta', type=float, default=0.5)
    ap.add_argument('--gamma', type=float, default=0.45)
    ap.add_argument('--blend', type=float, default=0.7)
    ap.add_argument('--count-bias', type=float, default=0.0)
    ap.add_argument('--remask-mode', default='conflict', choices=['conflict', 'all'])
    ap.add_argument('--unmask-mode', default='random', choices=['confidence', 'random'])
    ap.add_argument('--top-m', type=int, default=72)
    ap.add_argument('--decode-workers', type=int, default=8)
    ap.add_argument('--solver-seconds', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--eval-seed', type=int, default=123)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--remask', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--fast-val-decode', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'RUNNING.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another process is using this run directory')
    torch.set_num_threads(args.threads)
    cfg = vars(args).copy()
    if args.command in ('test', 'tune'):
        if args.command == 'test' and (root / 'test_metrics.json').exists():
            raise FileExistsError('Test results already exist')
        state = torch.load(root / args.ckpt, map_location='cpu', weights_only=False)
        cfg = {**state['config'], 'device': args.device, 'decode_workers': args.decode_workers, 'eval_batch_size': args.eval_batch_size}
        if args.command == 'test' and args.top_m != 72:
            cfg['top_m'] = args.top_m

    records, sizes, w, info = load_data(cfg['data'])
    if cfg['smoke']:
        records = records[:6]
    split = make_split(records, info, root / 'split.json', seed=2026, mode='ordered')
    atc, d_hier, p_hier = load_hierarchies(cfg['data'], sizes)
    co_adj = training_cooccurrence(records, split['train'], sizes[2])
    ddi_model_adj = w
    if os.environ.get('ABLATE_NO_ICD_HIER') == '1':
        d_hier, p_hier = None, None
    if os.environ.get('ABLATE_NO_ATC_HIER') == '1':
        atc = np.zeros_like(atc)
    if os.environ.get('ABLATE_NO_DRUG_GRAPH') == '1':
        co_adj, ddi_model_adj = None, None
    kmax = max(len(set(v[2])) for p in split['train'] for v in records[p])
    fingerprint = {**info['fingerprints'], 'split': sha256(root / 'split.json')}
    if args.command in ('test', 'tune'):
        if state['fingerprint'] != fingerprint:
            raise ValueError('Data/split changed')
        kmax = state['kmax']

    seed(cfg['seed'])
    arch_map = {'v3': 'src.experts.v3_diag', 'v4': 'src.experts.v4_hist', 'v5': 'src.experts.v5_rank', 'v6': 'src.experts.v6_nbr'}
    arch_mod = importlib.import_module(arch_map[cfg.get('arch', 'v6')])
    m_kw = dict(
        diag_hier=d_hier,
        proc_hier=p_hier,
        co_adj=co_adj,
        ddi_adj=ddi_model_adj,
        code_drop=cfg.get('code_drop', 0.20),
        code_dim=cfg.get('code_dim', 128),
        cross_layers=cfg.get('cross_layers', 2),
        hist_drop=cfg.get('hist_drop', 0.15),
    )
    sig = inspect.signature(arch_mod.Model.__init__).parameters
    m_kw = {k: v for k, v in m_kw.items() if k in sig}
    model = arch_mod.Model(
        sizes, atc, kmax, cfg['dim'], cfg['heads'], cfg['layers'], cfg['dropout'], cfg['steps'], **m_kw
    ).to(cfg['device'])

    if args.command == 'test':
        model.load_state_dict(state['model'])
        result, pred = evaluate(model, loader(records, split['test'], sizes[2], cfg.get('eval_batch_size', 256)), w, cfg, fast_decode=False)
        np.savez_compressed(root / 'test_predictions.npz', **pred)
        save(root / 'test_metrics.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return

    if args.command == 'tune':
        model.load_state_dict(state['model'])
        val_dl = loader(records, split['val'], sizes[2], cfg.get('eval_batch_size', 256))
        rows = []
        best_feasible = None
        for blend in [0.5, 0.7, 0.85, 1.0]:
            for eta in [0.0, 0.5, 1.0]:
                for remask in [False, True]:
                    sub_cfg = {**cfg, 'eta': eta, 'remask': remask, 'remask_mode': 'conflict', 'unmask_mode': 'random', 'blend': blend}
                    out = sample_all(model, val_dl, w, sub_cfg)
                    rank = ranking_metrics(out['y'], out['probability'], out['patient'])
                    for count_bias in [-1.0, 0.0, 1.0]:
                        adj_k = np.clip(np.round(out['count'] + count_bias), 1, kmax).astype(int)
                        for gamma in [0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.80]:
                            preds, _ = decode_all(out['probability'], adj_k, w, gamma, cfg['solver_seconds'], fast=True)
                            res = metrics(out['y'], preds, out['patient'], w, ranking=rank)
                            res.pop('threshold')
                            row = {
                                'blend': blend, 'eta': eta, 'remask': remask, 'count_bias': count_bias, 'gamma': gamma,
                                'jaccard': res['jaccard'], 'ddi': res['ddi'], 'f1': res['f1'],
                                'prauc': res['prauc'], 'avg_med': res['avg_med'], 'precision': res['precision'], 'recall': res['recall'],
                            }
                            rows.append(row)
                            if row['ddi'] <= 0.19:
                                if best_feasible is None or (row['jaccard'], -row['ddi']) > (best_feasible['jaccard'], -best_feasible['ddi']):
                                    best_feasible = row
                                    print(f"NEW BEST(fast) blend={blend} eta={eta} rm={remask} bias={count_bias} g={gamma:.2f} -> jac={row['jaccard']:.4f} ddi={row['ddi']:.4f} f1={row['f1']:.4f} prauc={row['prauc']:.4f}", flush=True)
        save(root / 'tune_results.json', rows)
        if best_feasible is not None:
            print('BEST_FEASIBLE(fast):', json.dumps(best_feasible, indent=2), flush=True)
            tuned_cfg = {
                **state['config'],
                'blend': best_feasible['blend'],
                'eta': best_feasible['eta'],
                'remask': best_feasible['remask'],
                'remask_mode': 'conflict',
                'unmask_mode': 'random',
                'count_bias': best_feasible['count_bias'],
                'gamma': best_feasible['gamma'],
            }
            exact_res, _ = evaluate(model, val_dl, w, tuned_cfg, fast_decode=False)
            print('BEST_FEASIBLE(exact MILP):', json.dumps(exact_res, indent=2), flush=True)
            checkpoint(root / 'best_tuned.pt', {**state, 'config': tuned_cfg, 'tuned_validation': exact_res})
            save(root / 'val_tuned_metrics.json', exact_res)
        return

    sources = {str(p.relative_to(Path(__file__).parent)): sha256(p) for p in [Path(__file__)] + sorted((Path(__file__).parent / 'src').glob('*.py'))}
    manifest = {'version': cfg['version'], 'config': {k: v for k, v in cfg.items() if k not in ['resume', 'epochs', 'ckpt']}, 'fingerprint': fingerprint, 'source': sources, 'kmax': kmax}
    if (root / 'manifest.json').exists():
        if json.loads((root / 'manifest.json').read_text()) != manifest:
            raise ValueError('Configuration/data/source changed; use new output')
        if not args.resume:
            raise ValueError('Existing run; use --resume')
    else:
        save(root / 'manifest.json', manifest)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    warmup_epochs = min(3, max(1, cfg['epochs'] // 10))
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return (ep + 1) / warmup_epochs
        progress = (ep - warmup_epochs) / max(1, cfg['epochs'] - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=cfg['ema_decay']) if cfg['ema_decay'] > 0 else None

    start = 0
    best = -1.0
    best_ddi = float('inf')
    best_prauc = -1.0
    stale = 0
    if args.resume and (root / 'last.pt').exists():
        s = torch.load(root / 'last.pt', map_location=cfg['device'], weights_only=False)
        model.load_state_dict(s['model'])
        if ema is not None and 'ema' in s:
            ema.ema.load_state_dict(s['ema'])
        optimizer.load_state_dict(s['optimizer'])
        if 'scheduler' in s:
            scheduler.load_state_dict(s['scheduler'])
        start = s['epoch'] + 1
        best = s['best']
        stale = s['stale']
        best_ddi = s['best_ddi']
        best_prauc = s.get('best_prauc', -1.0)

    train_dl = loader(records, split['train'], sizes[2], cfg['batch_size'], True)
    val_dl = loader(records, split['val'], sizes[2], cfg['eval_batch_size'])
    use_cuda_amp = cfg['amp'] and str(cfg['device']).startswith('cuda')

    for epoch in range(start, cfg['epochs']):
        if stale >= cfg['patience']:
            break
        t0 = time.time()
        seed(cfg['seed'] + epoch)
        model.train()
        losses, d_losses, c_losses = [], [], []
        for batch_index, b in enumerate(train_dl):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_cuda_amp):
                l_kw = {
                    'count_weight': cfg['count_weight'],
                    'jaccard_weight': cfg['jaccard_weight'],
                    'label_smoothing': cfg['label_smoothing'],
                    'ddi_weight': cfg['ddi_weight'],
                    'ddi_target': cfg['ddi_target'],
                    'zlpr_weight': cfg.get('zlpr_weight', 0.0),
                }
                lsig = inspect.signature(model.loss).parameters
                l_kw = {k: v for k, v in l_kw.items() if k in lsig}
                loss, dl_val, cl_val = model.loss(move(b, cfg['device']), **l_kw)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            losses.append(loss.item())
            d_losses.append(dl_val.item())
            c_losses.append(cl_val.item())
            if cfg['smoke']:
                break
        scheduler.step()
        t_train = time.time() - t0
        eval_every = int(os.environ.get('EVAL_EVERY', '1'))
        if eval_every > 1 and (epoch % eval_every != 0) and (epoch != cfg['epochs']):
            continue
        t1 = time.time()
        eval_model = ema.ema if (ema is not None and epoch >= 2) else model
        result, pred = evaluate(eval_model, val_dl, w, cfg, fast_decode=cfg['fast_val_decode'])
        t_eval = time.time() - t1

        improved = (result['jaccard'], -result['ddi']) > (best, -best_ddi)
        if improved:
            best = result['jaccard']
            best_ddi = result['ddi']
            stale = 0
        else:
            stale += 1

        state = {'version': cfg['version'], 'model': eval_model.state_dict(), 'config': cfg, 'fingerprint': fingerprint, 'kmax': kmax, 'epoch': epoch, 'validation': result}
        if improved:
            checkpoint(root / 'best.pt', state)
            np.savez_compressed(root / 'val_predictions.npz', **pred)
        if result['prauc'] > best_prauc:
            best_prauc = result['prauc']
            checkpoint(root / 'best_prauc.pt', state)
        last_payload = {**state, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'best': best, 'best_ddi': best_ddi, 'best_prauc': best_prauc, 'stale': stale}
        if ema is not None:
            last_payload['ema'] = ema.ema.state_dict()
        checkpoint(root / 'last.pt', last_payload)
        row = {
            'version': cfg['version'],
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'loss': float(np.mean(losses)),
            'diff_loss': float(np.mean(d_losses)),
            'count_loss': float(np.mean(c_losses)),
            'train_sec': round(t_train, 1),
            'eval_sec': round(t_eval, 1),
            'validation': result,
        }
        print(f"[v={cfg['version']} ep={epoch:02d}] loss={row['loss']:.4f} (diff={row['diff_loss']:.4f} cnt={row['count_loss']:.4f}) | val jac={result['jaccard']:.4f} f1={result['f1']:.4f} ddi={result['ddi']:.4f} prauc={result['prauc']:.4f} med={result['avg_med']:.2f} mae={result['count_mae']:.2f} | train={t_train:.1f}s eval={t_eval:.1f}s", flush=True)
        with (root / 'history.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
