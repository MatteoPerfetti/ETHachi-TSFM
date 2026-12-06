import torch
from timesfm3.torch import util

import tuning.train_timesfm as train_timesfm


def _inputs(seed: int):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(3, 2, 32, generator=generator, dtype=torch.float64) * 100
    mask = torch.rand(3, 2, 32, generator=generator) < 0.3
    mask[0] = True                                   # a patch that is all padding
    n = torch.randint(0, 40, (3, 2), generator=generator).double()
    n[0] = 0                                         # ... at the start of the context
    mu = torch.randn(3, 2, generator=generator, dtype=torch.float64)
    sigma = torch.rand(3, 2, generator=generator, dtype=torch.float64)
    return n, mu, sigma, x, mask


def test_trainer_replaces_the_library_running_stats():
    assert util.update_running_stats is train_timesfm._update_running_stats


def test_same_values_as_the_library():
    reference = train_timesfm._timesfm_util.__dict__["get_running_stats"].__globals__  # module namespace
    assert reference["update_running_stats"] is train_timesfm._update_running_stats
    for seed in range(20):
        expected = _library_update_running_stats(*_inputs(seed))
        for got, want in zip(train_timesfm._update_running_stats(*_inputs(seed)), expected):
            assert torch.equal(got, want)


def _flat_patch_gradient(update) -> torch.Tensor:
    """Gradient through a zero-variance patch (e.g. the zero padding before a trimmed context) at the start."""
    x = torch.zeros(1, 1, 32, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(1, 1, 32, dtype=torch.bool)
    zero = torch.zeros(1, 1, dtype=torch.float64)
    _, new_mu, new_sigma = update(zero, zero, zero, x, mask)
    (new_mu.sum() + new_sigma.sum()).backward()
    return x.grad


def test_flat_patch_has_finite_gradients():
    assert not torch.isfinite(_flat_patch_gradient(_library_update_running_stats)).all()   # the library's NaN
    assert torch.isfinite(_flat_patch_gradient(train_timesfm._update_running_stats)).all()


def _library_update_running_stats(n, mu, sigma, x, mask):
    """The library's formula with torch.sqrt (copied from timesfm3.torch.util before the trainer replaced it)."""
    is_legit = ~mask
    inc_n = is_legit.float().sum(dim=-1)
    inc_sum = torch.where(is_legit, x, torch.zeros_like(x)).sum(dim=-1)
    inc_mu = torch.where(inc_n == 0, torch.zeros_like(inc_sum), inc_sum / inc_n)
    x_diff_sq = torch.where(is_legit, (x - inc_mu.unsqueeze(-1)) ** 2, torch.zeros_like(x))
    inc_var = torch.where(inc_n == 0, torch.zeros_like(inc_sum), x_diff_sq.sum(dim=-1) / inc_n)
    inc_sigma = torch.sqrt(inc_var)
    new_n = n + inc_n
    new_mu = torch.where(new_n == 0, torch.zeros_like(mu), (n * mu + inc_mu * inc_n) / new_n)
    new_sigma = torch.sqrt(torch.where(
        new_n == 0, torch.zeros_like(sigma),
        (n * sigma * sigma + inc_n * inc_sigma * inc_sigma + n * (mu - new_mu) * (mu - new_mu)
         + inc_n * (inc_mu - new_mu) * (inc_mu - new_mu)) / new_n,
    ))
    return new_n, new_mu, new_sigma
