import pytest
import torch

from nanochat.gpt_nested import GPT, GPTConfig
from nanochat.nested_objectives import (
    compute_nested_losses,
    nested_objective_backward,
    nested_task_labels,
    nested_task_weights,
    parse_task_weights,
    token_divergence,
)


def make_model():
    torch.manual_seed(7)
    cfg = GPTConfig(
        sequence_len=32,
        vocab_size=128,
        n_layer=3,
        n_head=3,
        n_kv_head=3,
        n_embd=72,
        nested_block_heads=1,
        window_pattern="L",
    )
    model = GPT(cfg)
    model.init_weights()
    return model


def make_router_model():
    torch.manual_seed(17)
    cfg = GPTConfig(
        sequence_len=32,
        vocab_size=128,
        n_layer=3,
        n_head=2,
        n_kv_head=2,
        n_embd=48,
        nested_block_heads=1,
        window_pattern="L",
        escalation_router=True,
    )
    model = GPT(cfg)
    model.init_weights()
    return model


def batch(model):
    x = torch.randint(0, model.config.vocab_size, (2, 9))
    y = torch.randint(0, model.config.vocab_size, (2, 9))
    return x, y


def test_nested_task_weights_default_and_override():
    labels = nested_task_labels(4)
    weights = nested_task_weights(4, 0.3, labels)
    assert weights["XL"] == pytest.approx(0.7)
    assert weights["S"] == pytest.approx(0.1)
    parsed = parse_task_weights("1,2,3,4", labels)
    assert parsed["XL"] == pytest.approx(0.4)


def test_compute_nested_losses_all_prefixes():
    model = make_model()
    x, y = batch(model)
    losses = compute_nested_losses(model, x, y)
    assert list(losses) == ["k1", "k2", "k3"]
    assert all(loss.ndim == 0 for loss in losses.values())


@pytest.mark.parametrize("mode", ["weighted_ce", "main_ce", "weighted_sum_warmdown", "adjacent_kl"])
def test_nested_objective_backward_modes(mode):
    model = make_model()
    x, y = batch(model)
    info = nested_objective_backward(
        model,
        x,
        y,
        mode=mode,
        lambda_nested=0.2,
        step=1,
        total_steps=10,
    )
    assert info["loss"].ndim == 0
    assert any(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("mode", ["symmetric_pcgrad", "ordered_pcgrad", "filtration_pcgrad"])
def test_pcgrad_modes_set_gradients(mode):
    model = make_model()
    x, y = batch(model)
    info = nested_objective_backward(model, x, y, mode=mode, lambda_nested=0.2)
    assert info["loss"].ndim == 0
    assert any(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("mode", [
    "big_ce_small_kl_agree",
    "big_ce_small_kl_agree_cap025",
    "big_ce_small_kl_cew2_agree_cap025_frontload",
    "big_ce_small_ce_agree_fast_warmdown",
])
def test_big_ce_small_agree_modes_set_gradients(mode):
    model = make_model()
    x, y = batch(model)
    info = nested_objective_backward(
        model,
        x,
        y,
        mode=mode,
        step=1,
        total_steps=10,
        sub_loss_alpha=0.5,
        kl_beta=0.5,
    )
    assert info["loss"].ndim == 0
    assert info["losses"]["pcgrad_agree_filter"].item() == pytest.approx(1.0)
    assert any(p.grad is not None for p in model.parameters())


def test_big_ce_weighted_loss_mode_reports_ce_weight():
    model = make_model()
    x, y = batch(model)
    info = nested_objective_backward(
        model,
        x,
        y,
        mode="big_ce_small_kl_cew4_pcgrad_cap025_frontload",
        step=1,
        total_steps=10,
        sub_loss_alpha=0.5,
    )
    assert info["loss"].ndim == 0
    assert info["losses"]["big_ce_weight"].item() == pytest.approx(4.0)
    assert any(p.grad is not None for p in model.parameters())


def test_big_ce_small_pcgrad_late_ramp_aux_weight_schedule():
    model = make_model()
    x, y = batch(model)
    early = nested_objective_backward(
        model,
        x,
        y,
        mode="big_ce_small_kl_pcgrad_late_ramp",
        step=1,
        total_steps=10,
        sub_loss_alpha=0.5,
        sub_loss_min_alpha=0.0,
    )
    assert early["losses"]["aux_weight"].item() == pytest.approx(0.0)
    assert any(p.grad is not None for p in model.parameters())

    model = make_model()
    x, y = batch(model)
    late = nested_objective_backward(
        model,
        x,
        y,
        mode="big_ce_small_kl_pcgrad_late_ramp",
        step=9,
        total_steps=10,
        sub_loss_alpha=0.5,
        sub_loss_min_alpha=0.0,
    )
    assert late["losses"]["aux_weight"].item() == pytest.approx(0.5)
    assert any(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("mode,flag", [
    ("big_ce_small_kl_pcgrad_global", "pcgrad_global"),
    ("big_ce_small_kl_pcgrad_hidden", "pcgrad_hidden"),
    ("big_ce_small_kl_pcgrad_hidden_manual", "pcgrad_hidden"),
])
def test_big_ce_small_kl_optimized_pcgrad_modes_set_gradients(mode, flag):
    model = make_model()
    x, y = batch(model)
    info = nested_objective_backward(
        model,
        x,
        y,
        mode=mode,
        kl_beta=0.15,
        divergence_chunk_size=4,
    )
    assert info["loss"].ndim == 0
    assert info["losses"]["pcgrad_protect_big"].item() == pytest.approx(1.0)
    assert info["losses"][flag].item() == pytest.approx(1.0)
    assert any(p.grad is not None for p in model.parameters())


def test_token_divergence_masked_distill_gradients():
    logits_p = torch.tensor(
        [[[2.0, -1.0, 0.0], [8.0, -8.0, -8.0]]],
        requires_grad=False,
    )
    logits_q = torch.tensor(
        [[[1.8, -0.8, 0.0], [-8.0, 8.0, -8.0]]],
        requires_grad=True,
    )
    d = token_divergence(logits_p.detach(), logits_q, chunk_size=1)
    lam = float((d[0, 0] + d[0, 1]) / 2)
    mask = (d.detach() < lam).float()
    loss = (mask * d).mean()
    grad, = torch.autograd.grad(loss, logits_q)
    assert d[0, 0] < lam < d[0, 1]
    assert torch.allclose(loss.detach(), torch.stack([d[0, 0], d.new_tensor(0.0)]).mean())
    assert torch.count_nonzero(grad[0, 0]) > 0
    assert torch.count_nonzero(grad[0, 1]) == 0


def test_escalation_v0_backward_sets_router_grads():
    model = make_router_model()
    x, y = batch(model)
    info = nested_objective_backward(
        model,
        x,
        y,
        mode="escalation_v0",
        escalation_lam=0.1,
        escalation_alpha=1.0,
        escalation_beta=0.1,
        escalation_small_kfront=1,
        escalation_rho_target=0.15,
        escalation_lam_ema_momentum=0.99,
    )
    assert info["loss"].ndim == 0
    assert {"big_ce", "distill", "router_total", "router_scalar", "router_mean", "router_var"} <= set(info["losses"])
    assert "router_escalation_rate" in info["metrics"]
    assert "router_spearman" in info["metrics"]
    assert "router_mean_term_mean" in info["metrics"]
    assert "lam" in info["metrics"]
    assert torch.isfinite(model.escalation_lam).item()
    assert model.escalation_lam.item() > 0
    assert any(p.grad is not None for p in model.router_head.parameters())


def test_escalation_pcgrad_excludes_router_loss_from_projection():
    model_plain = make_router_model()
    model_pcgrad = make_router_model()
    model_pcgrad.load_state_dict(model_plain.state_dict())
    x, y = batch(model_plain)

    nested_objective_backward(
        model_plain,
        x,
        y,
        mode="escalation_v0",
        escalation_lam_mode="none",
        escalation_alpha=0.15,
        escalation_beta=0.1,
        escalation_small_kfront=1,
        escalation_pcgrad=False,
    )
    info = nested_objective_backward(
        model_pcgrad,
        x,
        y,
        mode="escalation_v0",
        escalation_lam_mode="none",
        escalation_alpha=0.15,
        escalation_beta=0.1,
        escalation_small_kfront=1,
        escalation_pcgrad=True,
    )

    assert info["metrics"]["pcgrad_protect_big"].item() == pytest.approx(1.0)
    assert info["metrics"]["pcgrad_router_excluded"].item() == pytest.approx(1.0)
    plain_router_grads = [p.grad for p in model_plain.router_head.parameters()]
    pcgrad_router_grads = [p.grad for p in model_pcgrad.router_head.parameters()]
    assert all(g is not None for g in plain_router_grads)
    assert all(g is not None for g in pcgrad_router_grads)
    for plain_grad, pcgrad_grad in zip(plain_router_grads, pcgrad_router_grads):
        assert torch.allclose(plain_grad, pcgrad_grad, atol=1e-6, rtol=1e-5)
