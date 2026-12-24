"""Diagnostic only. Break down validation NLL by previous in-block matches."""
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from data import BPE_DIR, load_checkpoint, load_manifest, load_split, write_json
from model_refined import recurrence


@torch.inference_mode()
def analyze():
    torch.set_num_threads(4)
    tokens = load_split(BPE_DIR, 'val', load_manifest(BPE_DIR))
    models = [load_checkpoint(Path('runs') / key / 'best.pt', 'cpu')[1].eval()
              for key in ('baseline', 'refinement')]
    count = torch.zeros(3, dtype=torch.long)
    losses = torch.zeros((2, 3), dtype=torch.float64)
    size = 128
    for start in range(0, len(tokens)-1, size*16):
        block = tokens[start:start+size*16+1]
        # Right padding affects no earlier position in a causal model.
        n = len(block)-1
        x = F.pad(block[:-1], (0, -n % size)).reshape(-1, size)
        y = block[1:]
        keys = [f.reshape(-1, 512)[:n].gather(1, y[:, None]).squeeze(1) > 0
                for f in recurrence(x, 512, 2)]
        group = keys[0].long()+keys[1].long()
        count += torch.bincount(group, minlength=3)
        for i, model in enumerate(models):
            logits = model(x).reshape(-1, 512)[:n]
            nll = F.cross_entropy(logits, y, reduction='none')
            losses[i].scatter_add_(0, group, nll.double())
    assert int(count.sum()) == len(tokens)-1
    rows = []
    for j, label in enumerate(('new token', 'token only', 'repeated pair')):
        rows.append(dict(group=label, n=int(count[j]),
                         baseline_nll=float(losses[0,j]/count[j]),
                         refined_nll=float(losses[1,j]/count[j])))
    for i, folder in enumerate(('baseline','refinement')):
        import json
        data = json.loads(Path('runs',folder,'val_metrics.json').read_text())
        assert math.isclose(float(losses[i].sum()/count.sum()), data['nll'], abs_tol=2e-5)
    write_json(Path('runs/refinement/prefixes.json'), rows)
    print(rows)


if __name__ == '__main__':
    analyze()
