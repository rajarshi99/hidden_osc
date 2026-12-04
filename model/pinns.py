import jax.numpy as jnp
import equinox as eqx

class PINN(eqx.Module):
    mlp: eqx.nn.MLP
    diag_params: jnp.ndarray
    edge_params: jnp.ndarray

    def __call__(self, t):
        return self.mlp(jnp.atleast_1d(t))

    def get_osc_params(self):
        return self.diag_params, self.edge_params
