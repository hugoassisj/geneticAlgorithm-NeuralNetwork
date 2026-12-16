from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np

Layers = list[tuple[np.ndarray, np.ndarray]]

ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "linear": lambda x: x,
}


class MLP:
    def __init__(self, layer_sizes: Sequence[int], hidden_activation: str = "tanh"):
        sizes = tuple(int(size) for size in layer_sizes)
        if len(sizes) < 2 or min(sizes) < 1:
            raise ValueError(f"need at least an input and an output layer of size >= 1, got {sizes}")
        if hidden_activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {hidden_activation!r}; choose from {sorted(ACTIVATIONS)}")
        self.layer_sizes = sizes
        self.hidden_activation = hidden_activation
        self.layer_shapes = list(pairwise(sizes))
        self.num_params = sum(n_in * n_out + n_out for n_in, n_out in self.layer_shapes)

    def layers(self, genome: np.ndarray) -> Layers:
        genome = np.asarray(genome, dtype=np.float64)
        if genome.shape != (self.num_params,):
            raise ValueError(f"genome must have shape ({self.num_params},), got {genome.shape}")
        return self._split(genome, ())

    def population_layers(self, population: np.ndarray) -> Layers:
        population = np.asarray(population, dtype=np.float64)
        if population.ndim != 2 or population.shape[1] != self.num_params:
            raise ValueError(f"population must have shape (P, {self.num_params}), got {population.shape}")
        return self._split(population, (len(population), 1))

    def _split(self, genomes: np.ndarray, bias_batch_shape: tuple[int, ...]) -> Layers:
        batch_shape = genomes.shape[:-1]
        layers = []
        start = 0
        for n_in, n_out in self.layer_shapes:
            weights = genomes[..., start:start + n_in * n_out].reshape(*batch_shape, n_in, n_out)
            start += n_in * n_out
            biases = genomes[..., start:start + n_out].reshape(*bias_batch_shape, n_out)
            start += n_out
            layers.append((weights, biases))
        return layers

    def flatten(self, layers: Layers) -> np.ndarray:
        return np.concatenate([np.concatenate([weights.ravel(), biases.ravel()]) for weights, biases in layers])

    def forward(self, layers: Layers, inputs: np.ndarray) -> np.ndarray:
        activation = ACTIVATIONS[self.hidden_activation]
        values = np.asarray(inputs, dtype=np.float64)
        for weights, biases in layers[:-1]:
            values = activation(values @ weights + biases)
        weights, biases = layers[-1]
        return values @ weights + biases

    def neuron_groups(self) -> np.ndarray:
        groups = []
        first_neuron = 0
        for n_in, n_out in self.layer_shapes:
            neurons = first_neuron + np.arange(n_out)
            groups += [np.tile(neurons, n_in), neurons]
            first_neuron += n_out
        return np.concatenate(groups)

    def init_genome(self, rng: np.random.Generator) -> np.ndarray:
        return self.flatten([
            (rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(n_in, n_out)), np.zeros(n_out))
            for n_in, n_out in self.layer_shapes
        ])
