import numpy as np
import pytest

from ga_nn.network import MLP


def test_param_count_includes_biases():
    net = MLP([4, 4, 2, 1])
    assert net.num_params == (4 * 4 + 4) + (4 * 2 + 2) + (2 * 1 + 1)


def test_flatten_unflatten_round_trip():
    net = MLP([4, 3, 2])
    genome = np.arange(net.num_params, dtype=float)
    params = net.layers(genome)
    assert [w.shape for w, _ in params] == [(4, 3), (3, 2)]
    assert [b.shape for _, b in params] == [(3,), (2,)]
    np.testing.assert_array_equal(net.flatten(params), genome)


def test_forward_matches_manual_computation():
    net = MLP([2, 2, 1], hidden_activation="tanh")
    rng = np.random.default_rng(0)
    genome = rng.normal(size=net.num_params)
    (w1, b1), (w2, b2) = net.layers(genome)
    x = np.array([0.3, -1.2])
    expected = np.tanh(x @ w1 + b1) @ w2 + b2
    np.testing.assert_allclose(net.forward(net.layers(genome), x), expected)


def test_output_layer_is_linear_and_can_be_negative():
    net = MLP([1, 1], hidden_activation="relu")
    weight, bias = 1.0, -5.0
    genome = np.array([weight, bias])
    assert net.forward(net.layers(genome), np.array([0.0]))[0] == -5.0


def test_wrong_genome_length_is_rejected():
    with pytest.raises(ValueError):
        MLP([4, 1]).layers(np.zeros(3))


@pytest.mark.parametrize("sizes", [[4], [4, 0, 1]])
def test_invalid_layer_sizes_are_rejected(sizes):
    with pytest.raises(ValueError):
        MLP(sizes)


def test_init_genome_has_zero_biases():
    net = MLP([4, 8, 1])
    params = net.layers(net.init_genome(np.random.default_rng(0)))
    for weights, bias in params:
        assert np.all(bias == 0)
        assert np.any(weights != 0)


def test_neuron_groups_cover_incoming_weights_and_bias():
    net = MLP([2, 3, 1])
    groups = net.neuron_groups()
    assert groups.shape == (net.num_params,)
    genome = np.arange(net.num_params, dtype=float)
    (w1, b1), (w2, b2) = net.layers(genome)
    group_of = dict(zip(genome, groups, strict=True))
    for j in range(3):
        assert {group_of[v] for v in w1[:, j]} | {group_of[b1[j]]} == {j}
    assert {group_of[v] for v in w2[:, 0]} | {group_of[b2[0]]} == {3}


def test_population_forward_matches_one_by_one():
    net = MLP([5, 7, 3, 2])
    rng = np.random.default_rng(1)
    population = rng.normal(size=(4, net.num_params))
    inputs = rng.normal(size=(4, 6, 5))
    batched = net.forward(net.population_layers(population), inputs)
    assert batched.shape == (4, 6, 2)
    for p in range(4):
        np.testing.assert_allclose(batched[p], net.forward(net.layers(population[p]), inputs[p]))


def test_init_scale_keeps_unit_variance_preactivations():
    net = MLP([64, 64, 1])
    rng = np.random.default_rng(0)
    pre = []
    for _ in range(50):
        (w1, _), _ = net.layers(net.init_genome(rng))
        pre.append(rng.normal(size=(32, 64)) @ w1)
    assert 0.9 < np.var(pre) < 1.1
