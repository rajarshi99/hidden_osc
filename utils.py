import numpy as np
import equinox as eqx

def get_data():
    data = np.load("data/harmonic_osc_coupled.npz")
    n_train = data["t"].shape[0] // 2

    train_data = {}
    test_data = {}
    for k,v in data.items():
        train_data[k] = v[:n_train]
        test_data[k] = v[n_train:]

    full_data = np.load("data/harmonic_osc_coupled_sys_params.npz")

    return train_data, test_data, full_data

@eqx.filter_jit
def make_step(model, opt_state, optimizer, loss_fn):
    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss, aux

