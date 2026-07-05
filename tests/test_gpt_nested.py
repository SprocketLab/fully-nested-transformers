import math

import pytest
import torch

from nanochat.gpt_nested import (
    BlockTriangularLinear,
    DynamicErf,
    GPT,
    GPTConfig,
    GroupRMSNorm,
    NestedLayout,
    PrefixRMSNorm,
    make_bridge,
)


def tiny_config(**kwargs):
    cfg = dict(
        sequence_len=32,
        vocab_size=128,
        n_layer=4,
        n_head=3,
        n_kv_head=3,
        n_embd=72,
        nested_block_heads=1,
        window_pattern="L",
    )
    cfg.update(kwargs)
    return GPTConfig(**cfg)


def make_model(**kwargs):
    torch.manual_seed(123)
    model = GPT(tiny_config(**kwargs))
    model.init_weights()
    model.eval()
    return model


def make_two_level_model(**kwargs):
    torch.manual_seed(321)
    cfg = tiny_config(n_head=2, n_kv_head=2, n_embd=48, **kwargs)
    model = GPT(cfg)
    model.init_weights()
    model.eval()
    return model


def test_block_triangular_linear_prefix_independence():
    layer = BlockTriangularLinear([8, 8, 8], [8, 8, 8])
    for p in layer.row_blocks:
        torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(2, 24)
    y = layer(x)
    x_mod = x.clone()
    x_mod[:, 16:] += 10
    y_mod = layer(x_mod)
    assert torch.allclose(y[:, :16], y_mod[:, :16], atol=1e-6)
    assert not torch.allclose(y[:, 16:], y_mod[:, 16:])


def test_block_triangular_linear_uses_one_linear_call(monkeypatch):
    layer = BlockTriangularLinear([8, 8, 8], [8, 8, 8])
    for p in layer.row_blocks:
        torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(2, 24)
    calls = 0
    orig_linear = torch.nn.functional.linear

    def counted_linear(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_linear(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "linear", counted_linear)
    y = layer(x)
    assert calls == 1
    assert y.shape == (2, 24)


@pytest.mark.parametrize("norm_type", ["prefix_rmsnorm", "group_rmsnorm", "derf"])
def test_residual_norms_are_prefix_safe(norm_type):
    layout = NestedLayout.from_config(tiny_config(
        nested_norm_type=norm_type,
        rmsnorm_groups_per_block=2,
    ))
    if norm_type == "prefix_rmsnorm":
        norm = PrefixRMSNorm(layout.block_dims)
    elif norm_type == "group_rmsnorm":
        norm = GroupRMSNorm(layout.block_dims, groups_per_block=2)
    else:
        norm = DynamicErf(sum(layout.block_dims))
        norm.reset_parameters()
    x = torch.randn(2, 5, layout.prefix_dims[-1])
    y = norm(x)
    for k in range(1, layout.K + 1):
        width = layout.dim_for(k)
        sub = x[..., :width].contiguous()
        assert torch.allclose(norm(sub, kfront=k), y[..., :width], atol=1e-6)


@pytest.mark.parametrize("bridge_type", ["none", "block_diag", "orthogonal_block_diag", "block_lower_triangular"])
def test_bridges_are_identity_and_prefix_safe_at_init(bridge_type):
    cfg = tiny_config(bridge_type=bridge_type)
    layout = NestedLayout.from_config(cfg)
    bridge = make_bridge(cfg, layout)
    x = torch.randn(2, 7, cfg.n_embd)
    if bridge is None:
        return
    bridge.reset_parameters()
    y = bridge(x)
    assert torch.allclose(y, x, atol=1e-6)
    for k in range(1, layout.K + 1):
        width = layout.dim_for(k)
        sub = x[..., :width].contiguous()
        assert torch.allclose(bridge(sub, kfront=k), y[..., :width], atol=1e-6)
    with torch.no_grad():
        for p in bridge.parameters():
            p.normal_(std=0.05)
    y = bridge(x)
    for k in range(1, layout.K + 1):
        width = layout.dim_for(k)
        sub = x[..., :width].contiguous()
        assert torch.allclose(bridge(sub, kfront=k), y[..., :width], atol=1e-6)


@pytest.mark.parametrize("norm_type", ["prefix_rmsnorm", "group_rmsnorm", "derf"])
@pytest.mark.parametrize("bridge_type", ["none", "block_diag", "orthogonal_block_diag", "block_lower_triangular"])
def test_exact_hidden_prefix_equivalence(norm_type, bridge_type):
    model = make_model(
        nested_norm_type=norm_type,
        rmsnorm_groups_per_block=2,
        bridge_type=bridge_type,
    )
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    full = model(x, return_hidden=True)
    for k in range(1, model.layout.K + 1):
        sub = model(x, return_hidden=True, kfront=k)
        width = model.layout.dim_for(k)
        assert torch.allclose(sub, full[..., :width], atol=2e-5, rtol=2e-5)


def test_exact_hidden_prefix_equivalence_after_dense_prefix():
    model = make_model(n_dense_prefix_layers=1, bridge_type="block_lower_triangular")
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    full = model(x, return_hidden=True)
    for k in range(1, model.layout.K + 1):
        sub = model(x, return_hidden=True, kfront=k)
        width = model.layout.dim_for(k)
        assert torch.allclose(sub, full[..., :width], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("bridge_type", ["block_diag", "orthogonal_block_diag", "block_lower_triangular"])
def test_exact_hidden_prefix_equivalence_with_trained_bridge(bridge_type):
    model = make_model(bridge_type=bridge_type)
    with torch.no_grad():
        for block in model.transformer.h:
            if block.bridge is not None:
                for p in block.bridge.parameters():
                    p.normal_(std=0.03)
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    full = model(x, return_hidden=True)
    for k in range(1, model.layout.K + 1):
        sub = model(x, return_hidden=True, kfront=k)
        width = model.layout.dim_for(k)
        assert torch.allclose(sub, full[..., :width], atol=2e-5, rtol=2e-5)


def test_forward_backward_cpu_smoke():
    model = make_model()
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    y = torch.randint(0, model.config.vocab_size, (2, 9))
    loss = model(x, y)
    loss.backward()
    assert loss.ndim == 0
    assert any(p.grad is not None for p in model.parameters())


def test_small_logits_match_full_prefix_lm_head():
    model = make_two_level_model()
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    full_hidden = model(x, return_hidden=True)
    small_hidden = model(x, return_hidden=True, kfront=1)
    from_full = model.logits_from_hidden(full_hidden, kfront=1)
    from_small = model.logits_from_hidden(small_hidden, kfront=1)
    assert torch.allclose(from_full, from_small, atol=2e-5, rtol=2e-5)


def test_split_lm_head_uses_one_gemm_per_piece(monkeypatch):
    model = make_two_level_model()
    hidden = torch.randn(2, 5, model.config.n_embd)
    calls = 0
    orig_linear = torch.nn.functional.linear

    def counted_linear(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_linear(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "linear", counted_linear)
    big, small = model.split_logits_from_hidden(hidden, small_kfront=1)
    assert calls == 2
    assert big.shape == small.shape == (2, 5, model.config.vocab_size)


def test_router_mean_head_is_zero_initialized():
    model = make_two_level_model(escalation_router=True)
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    hidden = model(x, return_hidden=True)
    router = model.router_from_hidden(hidden, small_kfront=1, return_components=True)
    assert torch.count_nonzero(model.router_head.mean_head.out.weight) == 0
    assert torch.count_nonzero(model.router_head.mean_head.out.bias) == 0
    assert torch.allclose(router["m_hat"], torch.zeros_like(router["m_hat"]))
    assert torch.all(torch.isfinite(router["d_hat"]))
    assert torch.all(router["d_hat"] >= 0)


def test_escalation_router_gradient_does_not_enter_trunk():
    from nanochat.nested_objectives import token_divergence

    model = make_two_level_model(escalation_router=True)
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    hidden = model(x, return_hidden=True)
    big, small = model.split_logits_from_hidden(hidden, small_kfront=1)
    d = token_divergence(big.detach(), small).detach()
    g = model.router_from_hidden(hidden, small_kfront=1)
    ((g - d).square().mean()).backward()
    router_ids = {id(p) for p in model.router_head.parameters()}
    assert any(p.grad is not None for p in model.router_head.parameters())
    assert all(p.grad is None for p in model.parameters() if id(p) not in router_ids)


def test_distill_gradient_does_not_enter_suffix_only_params():
    from nanochat.nested_objectives import token_divergence

    model = make_two_level_model(escalation_router=True)
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    hidden = model(x, return_hidden=True)
    big, small = model.split_logits_from_hidden(hidden, small_kfront=1)
    token_divergence(big.detach(), small).mean().backward()
    small_n = model.layout.dim_for(1)
    assert torch.count_nonzero(model.lm_head.weight.grad[:, small_n:]) == 0
    for module in model._all_btl_modules():
        for row in module.row_blocks[1:]:
            assert row.grad is None or torch.count_nonzero(row.grad) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_prefix_ce_matches_direct_losses_and_grads():
    from nanochat.prefix_ce_triton import is_available

    if not is_available():
        pytest.skip("triton is not available")

    torch.manual_seed(123)
    cfg = tiny_config(vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=64)
    model = GPT(cfg).cuda()
    model.init_weights()
    model.train()
    x = torch.randint(0, cfg.vocab_size, (2, 8), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (2, 8), device="cuda")

    hidden = model(x, return_hidden=True).detach().requires_grad_(True)
    weight = model.lm_head.weight.detach().clone().requires_grad_(True)
    direct = torch.stack([
        torch.nn.functional.cross_entropy(
            (15 * torch.tanh(
                torch.nn.functional.linear(
                    hidden[..., :k * model.layout.block_dim],
                    weight[:, :k * model.layout.block_dim].to(dtype=hidden.dtype),
                )[..., :cfg.vocab_size].float() / 15
            )).reshape(-1, cfg.vocab_size),
            y.reshape(-1),
        )
        for k in range(1, model.layout.K + 1)
    ])
    direct_loss = (direct * torch.tensor([0.25, 0.75], device="cuda")).sum()
    direct_grad_hidden, direct_grad_weight = torch.autograd.grad(direct_loss, (hidden, weight))

    hidden2 = hidden.detach().clone().requires_grad_(True)
    weight2 = weight.detach().clone().requires_grad_(True)
    from nanochat.prefix_ce_triton import prefix_ce_losses
    triton_losses = prefix_ce_losses(
        hidden2,
        weight2.to(dtype=hidden2.dtype),
        y,
        model.layout.K,
        model.layout.block_dim,
        cfg.vocab_size,
    )
    triton_loss = (triton_losses * torch.tensor([0.25, 0.75], device="cuda")).sum()
    triton_grad_hidden, triton_grad_weight = torch.autograd.grad(triton_loss, (hidden2, weight2))

    assert torch.allclose(triton_losses, direct, atol=2e-4, rtol=2e-4)
    assert torch.allclose(triton_grad_hidden, direct_grad_hidden, atol=3e-3, rtol=3e-3)
    assert torch.allclose(triton_grad_weight, direct_grad_weight, atol=3e-3, rtol=3e-3)


def test_optimizer_has_per_row_block_muon_lrs():
    model = make_model(bridge_type="block_lower_triangular")
    opt = model.setup_optimizer(matrix_lr=0.04)
    by_row = {}
    for group in opt.param_groups:
        if group.get("kind") == "muon" and "nested_row_block" in group:
            by_row.setdefault(group["nested_row_block"], set()).add(round(group["lr"], 8))
    assert set(by_row) == set(range(model.layout.K))
    for i in range(model.layout.K):
        assert round(0.04 / math.sqrt(i + 1), 8) in by_row[i]


def test_optimizer_accounting_with_dense_prefix_and_derf():
    model = make_model(n_dense_prefix_layers=1, nested_norm_type="derf", bridge_type="block_diag")
    opt = model.setup_optimizer(matrix_lr=0.04)
    grouped = sum(len(group["params"]) for group in opt.param_groups)
    assert grouped == len(list(model.parameters()))
