from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

import pytest

from ema_pytorch import EMA, EMAPytree, EMATensor, KarrasEMA, PostHocEMA

def exists(val):
    return val is not None

def test_readme_basic_ema():
    net = nn.Linear(512, 512)

    ema = EMA(
        net,
        beta = 0.9999,
        update_after_step = 100,
        update_every = 10,
    )

    with torch.no_grad():
        net.weight.copy_(torch.randn_like(net.weight))
        net.bias.copy_(torch.randn_like(net.bias))

    ema.update()

    data = torch.randn(1, 512)
    output = net(data)
    ema_output = ema(data)

    assert output.shape == (1, 512)
    assert ema_output.shape == (1, 512)

def test_readme_post_hoc_ema():
    net = nn.Linear(512, 512)

    emas = PostHocEMA(
        net,
        sigma_rels = (0.05, 0.28),
        update_every = 1,
        checkpoint_every_num_steps = 1,
        checkpoint_folder = './post-hoc-ema-checkpoints-test'
    )

    net.train()

    for _ in range(5):
        with torch.no_grad():
            net.weight.copy_(torch.randn_like(net.weight))
            net.bias.copy_(torch.randn_like(net.bias))

        emas.update()

    synthesized_ema = emas.synthesize_ema_model(sigma_rel = 0.15)
    data = torch.randn(1, 512)
    synthesized_ema_output = synthesized_ema(data)

    assert synthesized_ema_output.shape == (1, 512)

def test_post_hoc_checkpoint_preserves_counters(tmp_path):
    net = nn.BatchNorm1d(2)
    net.num_batches_tracked.fill_(70001)
    emas = PostHocEMA(net, gammas = (1., 2.), checkpoint_folder = tmp_path, update_every = 1)

    # Cross the float16 range without running an entire training loop.
    for ema in emas.ema_models:
        ema.step.fill_(69999)
    emas.update()

    state = torch.load(tmp_path / '0.70000.pt', weights_only = True)
    assert state['ema_model.weight'].dtype == torch.float16
    torch.testing.assert_close(state['step'], emas.step)
    torch.testing.assert_close(state['initted'], emas.ema_models[0].initted)
    torch.testing.assert_close(state['ema_model.num_batches_tracked'], net.num_batches_tracked)

def test_post_hoc_synthesis_preserves_complex_weights(tmp_path):
    net = nn.Linear(1, 1, bias = False, dtype = torch.complex64)
    with torch.no_grad():
        net.weight.fill_(1 + 2j)

    emas = PostHocEMA(net, gammas = (1., 2.), checkpoint_folder = tmp_path, checkpoint_every_num_steps = 1)
    emas.update()

    # Synthesizing a stored profile should recover its weights, including phase.
    restored = emas.synthesize_ema_model(gamma = 1.)
    torch.testing.assert_close(restored.ema_model.weight, net.weight)

def test_readme_switch_ema():
    net = nn.Linear(512, 512)

    ema = EMA(
        net,
        beta = 0.99,
        update_after_step = 0,
        update_every = 1,
        update_model_with_ema_every = 5
    )

    with torch.no_grad():
        net.weight.add_(torch.ones_like(net.weight))

    for _ in range(5):
        ema.update()

def test_ema_tensor_pytree():

    online_tree = {
        'w': torch.randn(10, 10),
        'b': torch.randn(10)
    }

    ema = EMA(
        online_tree,
        beta = 0.5,
        min_value = 0.5,
        update_after_step = 0,
        update_every = 1
    )

    ema.update()

    with torch.no_grad():
        online_tree['w'].add_(torch.ones(10, 10))
        online_tree['b'].add_(torch.ones(10))

    old_ema_w = ema.ema_model['w'].clone()
    ema.update()

    expected_w = 0.5 * old_ema_w + 0.5 * online_tree['w']
    assert torch.allclose(ema.ema_model['w'], expected_w)

def test_ema_tensor_detach_and_device():
    tensor1 = torch.randn(10, 10, requires_grad = True)
    tensor2 = torch.randn(10, 10, requires_grad = True)

    ema = EMATensor(
        (tensor1, tensor2),
        beta = 0.5,
        update_after_step = 0,
        update_every = 1,
        allow_different_devices = True
    )

    ema_tensor1, ema_tensor2 = ema.ema_model
    assert not ema_tensor1.requires_grad
    assert not ema_tensor2.requires_grad

    loss = (tensor1 ** 2).sum() + (tensor2 ** 2).sum()
    loss.backward()

    ema.update()

    ema_tensor1, ema_tensor2 = ema.ema_model
    assert not ema_tensor1.requires_grad
    assert not ema_tensor2.requires_grad

def test_nested_ema_deepcopy():
    class Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Linear(8, 8)
            self.ema_net = EMA(self.net, beta = 0.9, include_online_model = False, update_after_step = 0, update_every = 1)

    parent = Parent()
    outer = EMA(parent, beta = 0.9, include_online_model = False, update_after_step = 0, update_every = 1)
    outer.update()

    assert outer.ema_model.ema_net.model is outer.ema_model.net

@pytest.mark.parametrize('update_every', (1, 10, 100))
def test_karras_ema_profile_does_not_depend_on_update_every(update_every):
    gamma, num_steps = 6.94, 2000

    model = torch.nn.Linear(1, 1, bias = False)
    ema = KarrasEMA(model, gamma = gamma, update_every = update_every)

    for step in range(num_steps + 1):
        with torch.no_grad():
            model.weight.fill_(step)

        ema.update()

    # the power function average of theta(t) = t is t * (gamma + 1) / (gamma + 2)
    expected = num_steps * (gamma + 1) / (gamma + 2)

    assert abs(ema.ema_model.weight.item() - expected) / expected < 0.05
