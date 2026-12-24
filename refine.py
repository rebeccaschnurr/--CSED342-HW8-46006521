"""Problem 3. Run after capture.py and baseline training have completed."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import torch
from data import (BPE_DIR, evaluate_language_model, load_manifest, load_split,
                  seed_everything, write_json)
from model_config import check_model_rules
from model_refined import GPT, GPTConfig, averaged_weights, fit_cache


def experiment(base, records, out, quick=False):
    seed_everything(2026, 4)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(base/'best.pt', map_location='cpu', weights_only=True)
    manifest = load_manifest(BPE_DIR)
    assert ck['dataset_fingerprint'] == manifest['dataset_fingerprint']
    val = load_split(BPE_DIR, 'val', manifest)
    train = load_split(BPE_DIR, 'train', manifest)
    if quick:
        val = val[:1027]
    else:
        summary = json.loads((base/'summary.json').read_text())
        assert summary['steps'] == 5000 and ck['step'] == summary['best_step']
    paths = sorted(records.glob('step-*.pt'))
    if paths:
        assert int(paths[-1].stem.split('-')[1]) == ck['step']
    else:
        paths = [base/'best.pt']
    trials = []
    best = float('inf')

    def score(model, steps, name, fit=None):
        nonlocal best
        cfg = model.config
        _, count = check_model_rules(model, cfg, 'model_refined')
        m = evaluate_language_model(model, val, cfg.block_size, 16, 'cpu', ck['tokenizer'])
        row = dict(name=name, steps=steps, config=asdict(cfg), parameters=count,
                   fit=fit, **m)
        trials.append(row)
        print(name, 'val PPL', round(m['perplexity'], 6), flush=True)
        write_json(out/'trials.json', trials)
        if m['nll'] < best:
            best = m['nll']
            result = dict(ck, model_state=model.state_dict(), module='model_refined',
                          model_config=asdict(cfg), val_metrics=m, best_val_nll=best,
                          refinement=row)
            torch.save(result, out/'best.pt')
        return m['nll']

    # First change only the number of record checkpoints.
    windows = sorted(set(min(n, len(paths)) for n in (1, 4, 10)))
    winner = None
    for window in windows:
        state, steps = averaged_weights(paths[-window:])
        cfg = GPTConfig(window=window, cache_depth=0)
        net = GPT(cfg)
        net.load_state_dict(dict(state, cache_weights=torch.zeros(0)))
        score(net, steps, f'mean-{window}')
        if trials[-1]['nll'] == best:
            winner = (cfg, state, steps)
    cfg, state, steps = winner
    # Fit on train only. Ablate the longer contexts without refitting.
    cache = GPT(replace(cfg, cache_depth=4))
    cache.load_state_dict(dict(state, cache_weights=torch.zeros(4)))
    fit = fit_cache(cache, train, n_blocks=4 if quick else 256)
    for depth in (1, 2, 4):
        net = GPT(replace(cfg, cache_depth=depth))
        net.load_state_dict(dict(state, cache_weights=cache.cache_weights.detach()[:depth]))
        score(net, steps, f'cache-{depth}', fit)
    # Apply the same temperature at every position. Each trial uses the full split.
    chosen = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    parent = chosen['refinement']
    for temp in (0.90, 0.95, 0.975, 1.025, 1.05, 1.10):
        config = GPTConfig(**dict(chosen['model_config'], temperature=temp))
        net = GPT(config)
        net.load_state_dict(chosen['model_state'])
        score(net, parent['steps'], f"{parent['name']} T={temp}", parent['fit'])
    best_trial = min(trials, key=lambda row: row['nll'])
    print('Selected', best_trial['name'], flush=True)


if __name__ == '__main__':
    experiment(Path('runs/baseline'), Path('runs/records'), Path('runs/refinement'))
