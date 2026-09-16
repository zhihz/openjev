import pytest
import torch

from decisionmaking.model import DecisionHead, HeadConfig, grouped_probabilities


def fixture_model(set_comparison=False):
    torch.manual_seed(7)
    model = DecisionHead(HeadConfig(input_dim=24, width=16, heads=4, layers=2, ff_dim=32, set_comparison=set_comparison)).eval()
    states = torch.randn(1, 7, 24)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    queries = torch.randn(1, 5, 24)
    groups = torch.tensor([[0, 0, 0, 1, 1]])
    return model, states, mask, queries, groups


@pytest.mark.parametrize("sets", [False, True])
def test_option_permutation_and_question_independence(sets):
    model, s, mask, q, g = fixture_model(sets)
    original = grouped_probabilities(model(s, mask, q, g), g)
    perm = [2, 0, 1, 4, 3]
    changed = grouped_probabilities(model(s, mask, q[:, perm], g[:, perm]), g[:, perm])
    torch.testing.assert_close(changed, original[:, perm], atol=1e-6, rtol=1e-5)
    alone = grouped_probabilities(model(s, mask, q[:, :3], g[:, :3]), g[:, :3])
    torch.testing.assert_close(alone, original[:, :3], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(original[:, :3].sum(), torch.tensor(1.))
    torch.testing.assert_close(original[:, 3:].sum(), torch.tensor(1.))


def test_padding_and_batch_invariance():
    model, s, mask, q, g = fixture_model()
    before = model(s, mask, q, g)
    s[:, 4:] = 10000
    after = model(s, mask, q, g)
    torch.testing.assert_close(after, before)
    batch = model(torch.cat([s, s*2]), mask.repeat(2, 1), q.repeat(2, 1, 1), g.repeat(2, 1))
    torch.testing.assert_close(batch[:1], before, atol=1e-6, rtol=1e-5)


def test_invalid_memory_and_logits():
    model, s, mask, q, g = fixture_model()
    with pytest.raises(ValueError):
        model(s, torch.zeros_like(mask), q)
    with pytest.raises(ValueError):
        grouped_probabilities(torch.full((1, 5), float("nan")), g)
    with pytest.raises(ValueError):
        grouped_probabilities(torch.randn(1, 5), g, 0)


@pytest.mark.parametrize("sets", [False, True])
def test_gradients_learn_a_small_problem(sets):
    torch.set_num_threads(2)
    model, s, mask, q, g = fixture_model(sets)
    optim = torch.optim.Adam(model.parameters(), lr=.01)
    losses = []
    for _ in range(20):
        optim.zero_grad()
        z = model(s, mask, q[:, :3], g[:, :3])
        loss = torch.nn.functional.cross_entropy(z, torch.tensor([1]))
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optim.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * .2
