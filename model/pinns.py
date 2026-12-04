import jax
import jax.numpy as jnp
import equinox as eqx

class PINN(eqx.Module):
    mlp: eqx.nn.MLP
    diag_params: jnp.ndarray
    edge_params: jnp.ndarray

    def __call__(self, t):
        return self.mlp(jnp.atleast_1d(t))

    def get_osc_params(self):
        diag = jax.nn.softplus(self.diag_params)
        # edge = jax.nn.softplus(self.edge_params)
        return diag, self.edge_params
