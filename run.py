import numpy as np
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from model.hidden_harmonic_osc import HiddenHarmonicOsc, DirectOscParams, GraphPredOscParams
from model.pinns import PINN
from utils import get_data, make_step

import yaml
import time
from pathlib import Path
from datetime import datetime

def main(cfg, model, loss_fn, edges, K_og, x_fn, rollout_fn, get_osc_params_fn):
    out_dir = Path(cfg["out_dir"] + datetime.now().strftime("%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    num_test_steps = min(test_data["q"].shape[0], cfg["test_steps"])
    K = jnp.array(K_og[1:,1:])
    k = jnp.array(K_og[1:,:1])
    def eloss_fn(model):
        k_diag, k_edge = get_osc_params_fn(model)
        K_model = np.diag(k_diag)
        K_model[edges[:,0], edges[:,1]] = k_edge
        K_model[edges[:,1], edges[:,0]] = k_edge
        K2 = K_model[:-1,:-1]
        k2 = K_model[:-1,-1:]
        q = train_data["q"][:num_tsteps,:]
        model_x = x_fn(model)
        hidden = full_data["out_expm"][:num_tsteps,:1]
        f_true = K@q.T + k@hidden.T
        f_model = K2@q.T + k2@model_x.T
        return jnp.mean((f_true - f_model)**2) / jnp.mean(f_true**2)

    schedule = optax.exponential_decay(
                init_value=cfg["init_lr"],
                transition_steps=cfg["transition_steps"],
                decay_rate=cfg["decay_rate"]
                )
    optimizer = optax.adam(schedule)
    params = eqx.filter(model, eqx.is_inexact_array)
    opt_state = optimizer.init(params)

    step_list = []
    loss_list = []
    loss_aux_list = []
    eloss_list = []
    iter_t_list = []
    start = time.time()
    for step in range(cfg["iters"]):
        model, opt_state, loss, aux = make_step(model, opt_state, optimizer, loss_fn)
        if step % cfg["log_every"] == 0:
            iter_t_list.append((time.time() - start) / cfg["log_every"])
            step_list.append(step)
            loss_list.append(loss)
            loss_aux_list.append(aux)
            eloss_list.append(eloss_fn(model))
            lr = schedule(step)
            print(f"step={step} | loss={loss:.6e} | lr={float(lr):.3e}")
            start = time.time()

    plt.plot(step_list[1:], iter_t_list[1:])
    plt.ylabel("Average time elapse per iteration")
    plt.xlabel("Train Step")
    plt.savefig(out_dir / "avg_time.png")
    plt.close()

    for i in range(len(loss_aux_list[0])):
        plt.plot(step_list, [tup[i] for tup in loss_aux_list], label=f"Term {i}")
    plt.plot(step_list, loss_list, label="Total")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.xlabel("Train Step")
    plt.grid()
    plt.legend()
    plt.savefig(out_dir / "loss_breakdown.png")
    plt.close()

    plt.plot(step_list, loss_list, label="Train")
    plt.plot(step_list, eloss_list, label="Relative Acc")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.xlabel("Train Step")
    plt.grid()
    plt.legend()
    plt.savefig(out_dir / "loss.png")
    plt.close()

    q_pred = rollout_fn(model)
    err_wrt_time = jnp.linalg.norm(
            q_pred[:num_test_steps,:-1] - test_data["q"][:num_test_steps],
            axis=1
            )
    test_t = test_data["t"][:num_test_steps]
    plt.plot(test_t, err_wrt_time)
    plt.ylabel("Error Norm")
    plt.yscale("log")
    plt.xlabel("Test Time")
    plt.grid()
    plt.savefig(out_dir / "test.png")
    plt.close()

    np.savez(
            out_dir / "res.npz",
            diag_params=np.asarray(get_osc_params_fn(model)[0]),
            edge_params=np.asarray(get_osc_params_fn(model)[1]),
            edges=np.asarray(edges),
            test_t=np.asarray(test_t),
            test_t_err=np.asarray(err_wrt_time),
            train_steps=np.asarray(step_list),
            loss=np.asarray(loss_list),
            loss_aux=np.asarray(loss_aux_list),
            hidden=np.asarray(x_fn(model)),
            eloss=np.asarray(eloss_list)
            )

    with open(out_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, sort_keys=False)

    return {
            "test_time": test_t,
            "test_time_err": err_wrt_time,
            "exec_time_per_iter": float(np.array(iter_t_list).mean()),
            "phy_params": get_osc_params_fn(model)
            }

if __name__ == "__main__":
    with open ("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    train_data, test_data, full_data = get_data()
    num_tsteps, num_dims = train_data["q"].shape
    # Assume chain and one extra unknown osc connected to known
    edges = [[i,i+1] for i in range(num_dims-1)]
    for i in range(num_dims):
        edges.append([i, num_dims])
    edges = jnp.array(edges)
    K_og = np.diag(1/full_data["M"]) @ full_data["K"]

    # DEL specific setup and run
    key = jax.random.PRNGKey(cfg["seed"])
    direct_osc_params = DirectOscParams(
            num_dims+1,
            len(edges)
            )
    del_model = HiddenHarmonicOsc(
            osc_params=direct_osc_params,
            num_timesteps=num_tsteps,
            num_hidden_nodes=1,
            edges=edges,
            key=key
            )
    def del_loss_fn(model):
        del_loss, forward_loss = model.loss(train_data["t"], train_data["q"])
        return del_loss, (del_loss, forward_loss)
    def del_x_fn(model):
        return model.x
    def del_rollout_fn(model):
        return model.forward(
                q0=model.build_state(train_data["q"][-2], model.x[-2]),
                q1=model.build_state(train_data["q"][-1], model.x[-1]),
                h=train_data["t"][-1] - train_data["t"][-2],
                num_steps=cfg["del"]["test_steps"]
                )
    def del_osc_params_fn(model):
        q_data = train_data["q"][:num_tsteps,:]
        q = model.build_state(q_data, model.x)
        return model.get_osc_params(q)
    # def main(cfg, model, loss_fn, edges, K_og, x_fn, rollout_fn, get_osc_params_fn):
    del_res = main(
            cfg["del"],
            del_model,
            del_loss_fn,
            edges,
            K_og,
            del_x_fn,
            del_rollout_fn,
            del_osc_params_fn
            )

    key = jax.random.PRNGKey(cfg["seed"])
    key1, key2 = jax.random.split(key, 2)
    graph_pred_osc_params = GraphPredOscParams(64, 2, key1)
    cnn_gnn_del_model = HiddenHarmonicOsc(
            osc_params=graph_pred_osc_params,
            num_timesteps=num_tsteps,
            num_hidden_nodes=1,
            edges=edges,
            key=key2
            )
    def cnn_gnn_del_rollout_fn(model):
        return model.forward(
                q0=model.build_state(train_data["q"][-2], model.x[-2]),
                q1=model.build_state(train_data["q"][-1], model.x[-1]),
                h=train_data["t"][-1] - train_data["t"][-2],
                num_steps=cfg["del"]["test_steps"],
                osc_params=del_osc_params_fn(model)
                )
    cnn_gnn_del_res = main(
            cfg["cnn_gnn_del"],
            cnn_gnn_del_model,
            del_loss_fn,
            edges,
            K_og,
            del_x_fn,
            cnn_gnn_del_rollout_fn,
            del_osc_params_fn
            )

    if cfg["pinns"]["activation"] == "sin":
        activation = jnp.sin
        print("Activation is sin")
    else:
        activation = jax.nn.tanh
        print("Activation is tanh")
    key = jax.random.PRNGKey(cfg["seed"])
    pinns_model = PINN(
        eqx.nn.MLP(
            in_size=1,
            out_size=num_dims+1,
            width_size=64,
            depth=3,
            activation=activation,
            key=key
        ),
        diag_params=jnp.ones(num_dims+1),         # Only one hidden osc
        edge_params=jnp.ones(len(edges)),
    )
    t_full = jnp.concatenate([
        train_data["t"],
        test_data["t"][:cfg["pinns"]["test_steps"]]
        ])
    def pinns_loss_fn(model):
        q_pred = jax.vmap(model)(train_data["t"])
        data_loss = jnp.mean((q_pred[:, :-1] - train_data["q"]) ** 2)
        def q_fn(t):
            return model(t)
        d2q_fn = jax.jacfwd(jax.jacfwd(q_fn))
        q_full = jax.vmap(model)(t_full)
        d2q_full = jax.vmap(d2q_fn)(t_full)
        k_diag, k_edge = model.get_osc_params()
        force = q_full * k_diag
        force = force.at[:, edges[:,0]].add(q_full[:, edges[:,1]] * k_edge)
        force = force.at[:, edges[:,1]].add(q_full[:, edges[:,0]] * k_edge)
        residual = d2q_full + force
        phy_loss = jnp.mean(residual**2)
        return data_loss + cfg["pinns"].get("lambda", 1e-3)*phy_loss, (data_loss, phy_loss)
    def pinns_x_fn(model):
        return jax.vmap(model)(
                train_data["t"]
                )[:,-1:]
    def pinns_rollout_fn(model):
        return jax.vmap(model)(
                test_data["t"][:cfg["pinns"]["test_steps"]]
                )
    def pinns_osc_params_fn(model):
        return model.get_osc_params()
    # def main(cfg, model, loss_fn, edges, K_og, x_fn, rollout_fn, get_osc_params_fn):
    pinns_res = main(
            cfg["pinns"],
            pinns_model,
            pinns_loss_fn,
            edges,
            K_og,
            pinns_x_fn,
            pinns_rollout_fn,
            pinns_osc_params_fn
            )

    del_res_time = del_res["exec_time_per_iter"]
    print(f"DEL loss exec time per iter {del_res_time:.2e}")
    cnn_gnn_del_res_time = cnn_gnn_del_res["exec_time_per_iter"]
    print(f"CNN-GNN DEL loss exec time per iter {cnn_gnn_del_res_time:.2e}")
    pinns_res_time = pinns_res["exec_time_per_iter"]
    print(f"PINNs exec time per iter {pinns_res_time:.2e}")

    plt.plot(pinns_res["test_time"], pinns_res["test_time_err"], label="PINNs")
    plt.plot(del_res["test_time"], del_res["test_time_err"], label="DEL")
    plt.plot(cnn_gnn_del_res["test_time"], cnn_gnn_del_res["test_time_err"], label="CNN-GNN DEL")
    plt.ylabel("Error Norm")
    plt.yscale("log")
    plt.xlabel("Test Time")
    plt.grid()
    plt.legend()
    plt.savefig("test.png")
    plt.close()

    del_phy_params = del_res["phy_params"]
    cnn_gnn_del_phy_params = cnn_gnn_del_res["phy_params"]
    pinns_phy_params = pinns_res["phy_params"]
    with open("phy_params.txt", "w") as f:
        print("param del cnn_gnn_del pinns", file=f)
        for i in range(num_dims+1):
            print(f"diag_{i} {float(del_phy_params[0][i])} {float(cnn_gnn_del_phy_params[0][i])} {float(pinns_phy_params[0][i])}", file=f)
        for i, e in enumerate(edges):
            print(f"edge_{e[0]}_{e[1]} {float(del_phy_params[1][i])} {float(cnn_gnn_del_phy_params[1][i])} {float(pinns_phy_params[1][i])}", file=f)


