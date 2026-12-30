import jax
import jax.numpy as jnp
import equinox as eqx

from model.acoustic_gnn import NodeEncoder, GNNLayer

class DirectOscParams(eqx.Module):
    diag_params: jax.Array
    edge_params: jax.Array

    def __init__(self, num_nodes, num_edges):
        self.diag_params = jnp.ones(num_nodes)
        self.edge_params = jnp.ones(num_edges)

    def __call__(self, q, edges):
        return jax.nn.softplus(self.diag_params), self.edge_params

class GraphPredOscParams(eqx.Module):
    node_encoder: NodeEncoder
    gnn_layers: tuple
    node_decoder: eqx.nn.MLP
    edge_decoder: eqx.nn.MLP

    def __init__(self, hidden_dim, num_layers, key):
        keys = jax.random.split(key, num_layers + 3)

        self.node_encoder = NodeEncoder(hidden_dim, keys[0])

        self.gnn_layers = tuple(
            GNNLayer(hidden_dim, keys[i + 1])
            for i in range(num_layers)
        )

        self.node_decoder = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=1,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.tanh,
            key=keys[-2],
        )
        self.edge_decoder = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=1,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.tanh,
            key=keys[-1],
        )

    def __call__(self, q, edges):
        h = jax.vmap(self.node_encoder)(q.T)
        e = 0.5 * (h[edges[:,0]] + h[edges[:,1]])

        for layer in self.gnn_layers:
            h, e = layer(h, e, edges)

        node_output = jax.vmap(self.node_decoder)(h)
        edge_output = jax.vmap(self.edge_decoder)(e)
        return jax.nn.softplus(node_output.reshape(-1)), edge_output.reshape(-1)

class HiddenHarmonicOsc(eqx.Module):
    # trainable
    x: jax.Array   # (T, num_hidden_nodes)
    osc_params: eqx.Module

    # static
    edges: jax.Array # int idx: src, dst

    def __init__(
            self,
            osc_params: eqx.Module,
            edges: jax.Array,
            num_timesteps: int,
            num_hidden_nodes: int,
            key: jax.Array,
            ):
        self.osc_params = osc_params
        self.edges = edges
        self.x = jax.random.normal(key, (num_timesteps, num_hidden_nodes)) # Only one hidden osc

    def get_osc_params(self, q):
        return self.osc_params(q, self.edges)

    def potential(self, q, osc_params):
        k_diag, k_edge = osc_params

        V = 0.5 *  jnp.sum(k_diag * q**2, axis=-1)

        qi = q[..., self.edges[:,0]]
        qj = q[..., self.edges[:,1]]
        V += jnp.sum(k_edge*qi*qj, axis=-1)

        return V

    def disc_langrangian(self, q0, q1, h, osc_params):
        qdot = (q1 - q0) / h[:, None]
        qmid = 0.5 * (q0 +q1)
        kinetic = 0.5*jnp.sum(qdot**2, axis=-1)
        return h * (kinetic - self.potential(qmid, osc_params))

    def forward(self, q0, q1, h, num_steps, osc_params=None):
        if osc_params is None:
            osc_params = self.get_osc_params(jnp.stack([q0, q1], axis=0))

        def pot_fn(q):
            return self.potential(q, osc_params)
        force_fn = jax.grad(pot_fn)

        def scan_fn(carry, _):
            q_prev, q_curr = carry
            q_next = 2.0*q_curr - q_prev - h**2 * force_fn(q_curr)
            return (q_curr, q_next), q_next

        _, q_future = jax.lax.scan(scan_fn, (q0, q1), length=num_steps)
        return q_future

    def build_state(self, q, x):
        # k_diag, _ = self.get_osc_params()
        # omega_min = jnp.sqrt(jnp.min(k_diag))
        # omega_max = jnp.sqrt(jnp.max(k_diag))
        # omega = jax.nn.sigmoid(self.omega) * (omega_max - omega_min) + omega_min
        #
        # phase_t = t[:, None, None] * omega[None, None, :] + self.phase[None, :]
        # x = jnp.sum(self.amp[None, :, :]*jnp.cos(phase_t), axis=-1)
        # q_full = jnp.concatenate([q, x], axis=1)
        q_full = jnp.concatenate([q, x], axis=-1)
        return q_full

    def loss(self, t_data, q_data):
        q = self.build_state(q_data, self.x)
        def action(q):
            return jnp.sum(
                    self.disc_langrangian(
                        q[:-1],
                        q[1:],
                        t_data[1:] - t_data[:-1],
                        self.get_osc_params(q)
                        )
                    )
        R = jax.grad(action)(q)
        del_loss = jnp.mean(R[1:-1]**2)

        # num_fsteps = min(q_data.shape[0] // 2, 50)
        # q0 = self.build_state(q_data[-num_fsteps-2], self.x[-num_fsteps-2])
        # q1 = self.build_state(q_data[-num_fsteps-1], self.x[-num_fsteps-1])
        # h = t_data[-num_fsteps-1] - t_data[-num_fsteps-2]
        # q_end_pred = self.forward(q0, q1, h, num_fsteps)
        # forward_loss = jnp.mean((q_end_pred[:,:-self.x.shape[1]] - q_data[-num_fsteps:])**2)

        return del_loss, None # forward_loss
