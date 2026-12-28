import jax
import jax.numpy as jnp
import equinox as eqx


class NodeEncoder(eqx.Module):
    conv1: eqx.nn.Conv1d
    conv2: eqx.nn.Conv1d
    conv3: eqx.nn.Conv1d
    linear: eqx.nn.Linear

    def __init__(self, hidden_dim, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)

        self.conv1 = eqx.nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3, key=k1)
        self.conv2 = eqx.nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2, key=k2)
        self.conv3 = eqx.nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, key=k3)

        self.linear = eqx.nn.Linear(64, hidden_dim, key=k4)

    def __call__(self, x):
        # x: (T,)
        x = x[None, :]  # (1, T)

        x = jax.nn.relu(self.conv1(x))
        x = jax.nn.relu(self.conv2(x))
        x = jax.nn.relu(self.conv3(x))

        x = jnp.mean(x, axis=-1)  # (64,)

        return self.linear(x)


class EdgeEncoder(eqx.Module):
    mlp: eqx.nn.MLP

    def __init__(self, edge_dim, hidden_dim, key):
        self.mlp = eqx.nn.MLP(
            in_size=edge_dim,
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.relu,
            key=key,
        )

    def __call__(self, edge_features):
        return self.mlp(edge_features)


class GNNLayer(eqx.Module):
    message_mlp: eqx.nn.MLP
    update_mlp: eqx.nn.MLP

    def __init__(self, hidden_dim, key):
        k1, k2 = jax.random.split(key)

        self.message_mlp = eqx.nn.MLP(
            in_size=3 * hidden_dim,
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.relu,
            key=k1,
        )

        self.update_mlp = eqx.nn.MLP(
            in_size=2 * hidden_dim,
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.relu,
            key=k2,
        )

    def __call__(self, h, e, edge_index):
        # h: (N, H)
        # e: (E, H)
        # edge_index: (E, 2)

        src = edge_index[:, 0]
        dst = edge_index[:, 1]

        # Messages
        message_input = jnp.concatenate(
            [h[src], h[dst], e], axis=-1
        )

        messages = jax.vmap(self.message_mlp)(message_input)

        # Aggregate incoming messages
        aggregated = jnp.zeros_like(h)
        aggregated = aggregated.at[dst].add(messages)

        # Node update
        update_input = jnp.concatenate(
            [h, aggregated], axis=-1
        )

        dh = jax.vmap(self.update_mlp)(update_input)

        return h + dh, e + aggregated


class AcousticGNN(eqx.Module):
    node_encoder: NodeEncoder
    edge_encoder: EdgeEncoder
    gnn_layers: tuple
    node_decoder: eqx.nn.MLP

    unknown_pressure: jax.Array

    def __init__(
        self,
        graph,
        hidden_dim=64,
        num_layers=4,
        key=jax.random.PRNGKey(42),
    ):
        # Infer dimensions from graph
        num_nodes = graph["nodes"].shape[0]
        num_timesteps = graph["pressure"].shape[0]
        edge_dim = graph["edge_features"].shape[-1]

        keys = jax.random.split(key, num_layers + 4)

        self.node_encoder = NodeEncoder(hidden_dim, keys[0])
        self.edge_encoder = EdgeEncoder(edge_dim, hidden_dim, keys[1])

        self.gnn_layers = tuple(
            GNNLayer(hidden_dim, keys[i + 2])
            for i in range(num_layers)
        )

        self.node_decoder = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=1,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.relu,
            key=keys[-2],
        )

        self.unknown_pressure = jax.random.normal(
            keys[-1],
            (num_timesteps, num_nodes - int(graph["observed_mask"].sum()))
            )

    def __call__(self, pressure, edge_features, edge_index):
        h = jax.vmap(self.node_encoder)(pressure)
        e = jax.vmap(self.edge_encoder)(edge_features)

        for layer in self.gnn_layers:
            h, e = layer(h, e, edge_index)

        output = jax.vmap(self.node_decoder)(h)
        return jax.nn.softmax(output[:,0] / 5.0)
