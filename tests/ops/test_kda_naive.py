# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

try:
    from fla.ops.kda.naive import naive_chunk_kda, naive_recurrent_kda
except ModuleNotFoundError as exc:
    if exc.name != 'triton':
        raise
    _spec = importlib.util.spec_from_file_location(
        'fla_kda_naive',
        Path(__file__).resolve().parents[2] / 'fla/ops/kda/naive.py',
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    naive_chunk_kda = _mod.naive_chunk_kda
    naive_recurrent_kda = _mod.naive_recurrent_kda


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'chunk_size', 'decay_floor'),
    [
        pytest.param(1, 64, 2, 2, 16, 16, 64, -3.0, id='strong-decay-mha'),
        pytest.param(1, 64, 2, 4, 16, 24, 64, -5.0, id='strong-decay-gva'),
        pytest.param(2, 128, 2, 4, 16, 16, 64, -10.0, id='extreme-decay-multichunk'),
        pytest.param(1, 64, 2, 4, 16, 16, 64, -0.2, id='mild-decay-gva'),
        pytest.param(1, 4, 1, 2, 8, 8, 1, -5.0, id='chunk-size-1'),
    ],
)
def test_naive_chunk_kda_strong_decay_backward_matches_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    chunk_size: int,
    decay_floor: float,
):
    """Upper-triangular decay differences must not overflow exp() and poison backward gradients."""
    torch.manual_seed(42)
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32), p=2, dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32), p=2, dim=-1).requires_grad_(True)
    v = torch.randn(B, T, HV, V, dtype=torch.float32, requires_grad=True)
    g = (decay_floor - torch.rand(B, T, HV, K, dtype=torch.float32)).requires_grad_(True)
    beta = torch.rand(B, T, HV, dtype=torch.float32, requires_grad=True)
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32, requires_grad=True)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    inputs = (q, k, v, g, beta, h0)

    ref_o, ref_ht = naive_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
    )
    ref_grads = torch.autograd.grad((ref_o * do).sum() + (ref_ht * dht).sum(), inputs)

    chk_o, chk_ht = naive_chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
        chunk_size=chunk_size,
    )
    chk_grads = torch.autograd.grad((chk_o * do).sum() + (chk_ht * dht).sum(), inputs)

    assert torch.isfinite(chk_o).all()
    assert torch.isfinite(chk_ht).all()
    torch.testing.assert_close(chk_o, ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(chk_ht, ref_ht, rtol=1e-4, atol=1e-4)

    for name, ref_grad, chk_grad in zip(('dq', 'dk', 'dv', 'dg', 'dbeta', 'dh0'), ref_grads, chk_grads):
        assert torch.isfinite(chk_grad).all(), f'non-finite {name} gradient under strong decay'
        torch.testing.assert_close(chk_grad, ref_grad, rtol=1e-4, atol=1e-4, msg=f'mismatch in {name}')


def test_naive_chunk_kda_output_final_state_false():
    torch.manual_seed(0)
    B, T, H, HV, K, V = 1, 64, 2, 4, 16, 16
    q = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    k = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    v = torch.randn(B, T, HV, V)
    g = -5.0 * torch.ones(B, T, HV, K)
    beta = torch.full((B, T, HV), 0.5)

    ref_o, ref_ht = naive_recurrent_kda(q, k, v, g, beta, output_final_state=False)
    chk_o, chk_ht = naive_chunk_kda(q, k, v, g, beta, output_final_state=False, chunk_size=64)

    assert ref_ht is None
    assert chk_ht is None
    torch.testing.assert_close(chk_o, ref_o, rtol=1e-4, atol=1e-4)
