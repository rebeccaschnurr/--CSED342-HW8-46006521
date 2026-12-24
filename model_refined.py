"""Optional refinements to our own trained Problem 2 model."""
import torch
from model import GPT as Baseline, train_step, generate, causal_lm_loss
from model_refined_config import GPTConfig


def averaged_weights(paths):
    """Online uniform mean over checkpoints from the same training trajectory."""
    mean = {}
    steps = []
    for n, path in enumerate(paths, 1):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["module"] != "model":
            raise ValueError("Expected baseline record.")
        key = (ck["dataset_fingerprint"], ck["train_config"], ck["model_config"])
        if n == 1:
            reference = key
        if key != reference or (steps and ck["step"] <= steps[-1]):
            raise ValueError("Inconsistent or unordered inputs.")
        steps.append(ck["step"])
        for name, tensor in ck["model_state"].items():
            if n == 1:
                # Clone each entry separately because the output and input are tied.
                mean[name] = tensor.clone()
            else:
                mean[name].lerp_(tensor, 1.0 / n)
    if not steps:
        raise ValueError("Missing records.")
    return mean, steps


def recurrence(idx, vocab_size, depth):
    """Log counts of token continuations seen within the visible prefix.

    Row t predicts t+1. Column j represents a candidate token already seen
    at position j <= t. For depth k>0 compare the k tokens before j to
    the last k tokens ending at t. Never access a future continuation.
    """
    batch, length = idx.shape
    pos = torch.arange(length, device=idx.device)
    match = (pos[None, :] <= pos[:, None]).expand(batch, -1, -1)
    ids = idx[:, None, :].expand_as(match)
    for k in range(depth):
        if k:
            # Left padding uses distinct negative sentinels (tokens are >= 0).
            left = torch.nn.functional.pad(idx, (k-1, 0), value=-1)[:, :length]
            right = torch.nn.functional.pad(idx, (k, 0), value=-2)[:, :length]
            match = match & (left[:, :, None] == right[:, None, :])
        counts = torch.zeros(batch, length, vocab_size, device=idx.device)
        counts.scatter_add_(2, ids, match.float())
        yield counts.log1p_()


class GPT(Baseline):
    def __init__(self, config):
        super().__init__(config)
        self.cache_weights = torch.nn.Parameter(torch.zeros(config.cache_depth))

    def forward(self, idx):
        scores = super().forward(idx)
        for weight, counts in zip(self.cache_weights.unbind(),
                                  recurrence(idx, scores.shape[-1], self.config.cache_depth)):
            scores = scores + weight * counts
        return scores / self.config.temperature


def fit_cache(model, train_tokens, n_blocks=256, max_iter=20):
    """Freeze the backbone, then fit four scalar coefficients on train only."""
    from torch.nn import functional as F
    size = model.config.block_size
    width = model.config.vocab_size
    depth = model.config.cache_depth
    # Deterministic non-overlapping training blocks selected without replacement.
    order = torch.randperm((train_tokens.numel()-1)//size,
                           generator=torch.Generator().manual_seed(2026))
    indices = order[:n_blocks, None]*size + torch.arange(size)[None, :]
    x, y = train_tokens[indices], train_tokens[indices+1].reshape(-1)
    model.eval()
    with torch.no_grad():
        raw = torch.cat([Baseline.forward(model, batch) for batch in x.split(16)])
        raw = raw.reshape(-1, width)
        features = [f.reshape(-1, width) for f in recurrence(x, width, depth)]
    weights = model.cache_weights
    solver = torch.optim.LBFGS([weights], max_iter=max_iter, line_search_fn="strong_wolfe")
    history = []

    def objective():
        solver.zero_grad()
        scores = raw
        for weight, feature in zip(weights.unbind(), features):
            scores = scores + weight*feature
        loss = F.cross_entropy(scores, y)
        loss.backward()
        history.append(loss.item())
        return loss

    solver.step(objective)
    objective()
    if not torch.isfinite(weights).all() or history[-1] > history[0]+1e-6:
        raise ValueError("Cache optimization failed")
    return dict(train_targets=len(y), initial_nll=history[0], final_nll=history[-1],
                coefficients=weights.detach().tolist())
