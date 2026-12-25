import jax
import jax.numpy as jnp
import equinox as eqx
import optax

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import yaml
import time
from itertools import product
from pathlib import Path
from datetime import datetime

from model.acoustic_gnn import AcousticGNN

@eqx.filter_jit
def make_step(model, opt_state, optimizer, loss_fn, lam):
    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model, lam)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss, aux

def harmonic_source(t, amplitude, frequency):
    """
    Causal harmonic source.

    amplitude: Pa*m^3/s^2
    frequency: Hz
    """
    return (
        amplitude
        * jnp.sin(2.0 * jnp.pi * frequency * t)
        * (t >= 0.0)
    )


def acoustic_pressure(
    t,
    nodes,
    source_positions,
    amplitudes,
    frequencies,
    c=343.0,
):
    """
    Analytical pressure from stationary 3D point sources.

    t:                (nt,)
    nodes:            (N, 3)
    source_positions: (S, 3)
    amplitudes:       (S,)
    frequencies:      (S,)

    Returns:
        pressure: (nt, N)
    """

    # (N, S)
    r = jnp.linalg.norm(
        nodes[:, None, :] - source_positions[None, :, :],
        axis=-1
    )

    # Avoid evaluating at a point source
    if bool(jnp.any(r == 0)):
        raise ValueError("Observation nodes cannot coincide with point sources.")

    # (nt, N, S)
    t_ret = t[:, None, None] - r[None, :, :] / c

    # (nt, N, S)
    signals = harmonic_source(
        t_ret,
        amplitudes[None, None, :],
        frequencies[None, None, :],
    )

    return jnp.sum(
        signals / (4.0 * jnp.pi * c**2 * r[None, :, :]),
        axis=-1
    )

def create_graph(c, source_positions, frequencies, amplitudes, n=5, dt=1e-4, num_steps=2000):
    # Nodes: (125, 3)
    coords = jnp.linspace(-2.0, 2.0, n)
    X, Y, Z = jnp.meshgrid(coords, coords, coords, indexing="ij")
    nodes = jnp.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    # Symmetric 26-neighbor connectivity
    def node_id(i, j, k):
        return i * n * n + j * n + k

    # offsets = [
    #     (di, dj, dk)
    #     for di, dj, dk in product((-1, 0, 1), repeat=3)
    #     if (di, dj, dk) != (0, 0, 0)
    # ]
    offsets = [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
            ]

    edges = []
    for i, j, k in product(range(n), repeat=3):
        src = node_id(i, j, k)

        for di, dj, dk in offsets:
            ni, nj, nk = i + di, j + dj, k + dk

            if 0 <= ni < n and 0 <= nj < n and 0 <= nk < n:
                edges.append((src, node_id(ni, nj, nk)))

    edge_index = jnp.array(edges, dtype=jnp.int32)

    # Edge features: relative position and distance
    src, dst = edge_index[:, 0], edge_index[:, 1]
    relative_pos = nodes[dst] - nodes[src]
    edge_length = jnp.linalg.norm(relative_pos, axis=-1, keepdims=True)
    edge_features = jnp.concatenate([relative_pos, edge_length], axis=-1)

    # Observed nodes: x < 2
    observed_mask = nodes[:, 0] < 2.0

    # Analytical pressure only at observed nodes
    t = dt * jnp.arange(num_steps)

    p_obs = acoustic_pressure(
        t,
        nodes[observed_mask],
        source_positions,
        amplitudes,
        frequencies,
        c,
    )

    # Pressure: (T, 125), zero at unobserved nodes
    pressure = jnp.zeros((num_steps, n**3))
    pressure = pressure.at[:, observed_mask].set(p_obs)

    return {
        "nodes": nodes,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "pressure": pressure,
        "observed_mask": observed_mask,
        "t": t,
    }

def init():
# ----------------------------------
# Parameters
# ----------------------------------

    c = 343.0

    source_positions = jnp.array([
        [2.0, -1.0, 0.0],
        [2.0,  1.0, 0.0],
    ])

    frequencies = jnp.array([100.0, 150.0])
    amplitudes = jnp.array([1e6, 0.7e6])

# Skip data gen if file exists
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    data_file = data_dir / "acoustic_graph_3d.npz"
    if data_file.exists():
        with np.load(data_file) as data:
            same_params = (
                    np.array_equal(data["c"], np.asarray(c))
                    and np.array_equal(data["source_positions"], source_positions)
                    and np.array_equal(data["frequencies"], frequencies)
                    and np.array_equal(data["amplitudes"], amplitudes)
                    )

            if same_params:
                print(f"Reading from {data_file.name}. Skipping data generation...")
                return c, {
                    "nodes": jnp.asarray(data["nodes"]),
                    "edge_index": jnp.asarray(data["edge_index"]),
                    "edge_features": jnp.asarray(data["edge_features"]),
                    "pressure": jnp.asarray(data["pressure"]),
                    "observed_mask": jnp.asarray(data["observed_mask"]),
                    "t": jnp.asarray(data["t"]),
                }

# ----------------------------------
# z = 0 plane
# ----------------------------------

    n = 201

    x = jnp.linspace(-2.0, 2.0, n)
    y = jnp.linspace(-2.0, 2.0, n)

    X, Y = jnp.meshgrid(x, y, indexing="ij")
    Z = jnp.zeros_like(X)

    nodes = jnp.stack([
        X.ravel(),
        Y.ravel(),
        Z.ravel(),
    ], axis=-1)

# ----------------------------------
# Time
# ----------------------------------

    dt = 1e-4
    num_steps = 200

    t = dt * jnp.arange(num_steps)

# ----------------------------------
# Evaluate analytical pressure
# ----------------------------------

# Exclude source singularities by moving the source
# evaluation points slightly off the exact positions.
# The original acoustic_pressure() checks for r == 0.
    distances = np.linalg.norm(
        nodes[:, None, :] - source_positions[None, :, :],
        axis=-1
    )

    source_mask = jnp.any(distances < 0.05, axis=1)

# Evaluate only away from source locations
    valid_nodes = nodes[~source_mask]

    p_valid = acoustic_pressure(
        t,
        valid_nodes,
        source_positions,
        amplitudes,
        frequencies,
        c,
    )

# Restore full grid, using NaN at masked points
    p = jnp.full((num_steps, n * n), jnp.nan)
    p = p.at[:, ~source_mask].set(p_valid)
    p = p.reshape(num_steps, n, n)

# ----------------------------------
# Animation
# ----------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))

    pmax = np.nanpercentile(np.abs(p), 99)

    im = ax.imshow(
        p[0].T,
        extent=(-2, 2, -2, 2),
        origin="lower",
        cmap="RdBu_r",
        vmin=-pmax,
        vmax=pmax,
        animated=True,
    )

    ax.scatter(
        np.asarray(source_positions[:, 0]),
        np.asarray(source_positions[:, 1]),
        color="black",
        marker="x",
        s=100,
        label="Sources",
    )

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Acoustic pressure, z = 0")
    ax.legend()

    plt.colorbar(im, ax=ax, label="Pressure [Pa]")

    def update(frame):
        im.set_data(p[frame].T)
        ax.set_title(f"z = 0, t = {float(t[frame]):.4f} s")
        return (im,)

    ani = FuncAnimation(
        fig,
        update,
        frames=num_steps,
        interval=40,
        blit=False,
    )

    ani.save("acoustic_z0.gif", writer="pillow", fps=25)

    plt.close()

# ----------------------------------
# Graph
# ----------------------------------
    graph = create_graph(
        c, source_positions, frequencies, amplitudes
    )

    # ----------------------------------
    # Graph node visualization
    # ----------------------------------
    nodes = graph["nodes"]
    observed_mask = graph["observed_mask"]

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Hidden nodes
    hidden = nodes[~observed_mask]
    ax.scatter(
        hidden[:, 0], hidden[:, 1], hidden[:, 2],
        c="black", s=30, label="Hidden"
    )

    # Known nodes
    known = nodes[observed_mask]
    ax.scatter(
        known[:, 0], known[:, 1], known[:, 2],
        c="blue", s=30, label="Known"
    )

    # Source locations
    ax.scatter(
        source_positions[:, 0],
        source_positions[:, 1],
        source_positions[:, 2],
        c="red", s=120, marker="*",
        label="Sources", depthshade=False
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    ax.set_proj_type("ortho")

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_zlim(-2, 2)

    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_zticks([-2, -1, 0, 1, 2])

    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-55)

    ax.legend()
    plt.tight_layout()
    plt.savefig("acoustic_graph_nodes.png", dpi=200)
    plt.close()


    np.savez(
        data_file,

        # Graph structure
        nodes=np.asarray(graph["nodes"]),
        edge_index=np.asarray(graph["edge_index"]),
        edge_features=np.asarray(graph["edge_features"]),

        # Observations
        pressure=np.asarray(graph["pressure"]),
        observed_mask=np.asarray(graph["observed_mask"]),
        t=np.asarray(graph["t"]),

        # Ground-truth source parameters
        source_positions=np.asarray(source_positions),
        frequencies=np.asarray(frequencies),
        amplitudes=np.asarray(amplitudes),
        c=np.asarray(c),
    )

    print("Saved graph data @", data_dir / "acoustic_graph_3d.npz")

    return c, graph

if __name__ == "__main__":
    c, graph = init()
    for key, value in graph.items():
        print(key, value.shape)
    with open ("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)["acoustic_gnn"]
    out_dir = Path(cfg["out_dir"] + datetime.now().strftime("%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Length and Time scales
    L0 = 1
    T0 = L0 / c

    # Normalise input pressure
    observed_pressure = graph["pressure"][:, graph["observed_mask"]]
    P_mean = jnp.mean(observed_pressure)
    P_std = jnp.std(observed_pressure)
    graph["pressure"] = (graph["pressure"] - P_mean) / P_std

    # Init model
    model = AcousticGNN(graph)
    def kin_energy(v):
        return 0.5 * jnp.sum(v**2, axis=-1)

    src = graph["edge_index"][:,0]
    dst = graph["edge_index"][:,1]
    edge_length = graph["edge_features"][:,3]
    k_edge = (L0 / edge_length)**2
    def pot_energy(q):
        return 0.25 * jnp.sum(k_edge*(q[...,src] - q[...,dst])**2, axis=-1)

    t = graph["t"] / T0
    h = t[1:] - t[:-1]
    tmid = 0.5 * (t[1:] + t[:-1])
    known_idx = jnp.where(graph["observed_mask"])[0]
    unknown_idx = jnp.where(~graph["observed_mask"])[0]
    def loss_fn(model, del_lambda):
        q = graph["pressure"]
        q = q.at[:, unknown_idx].set(model.unknown_pressure)

        source_mask = model(q.T, graph["edge_features"], graph["edge_index"])
        def action(q):
            qmid = 0.5 * (q[1:,:] + q[:-1,:])
            v = (q[1:,:] - q[:-1,:]) / h[:, None]
            return jnp.sum(
                    h * (kin_energy(v) - pot_energy(qmid))
                    )
        R = jax.grad(action)(q)[1:-1]
        entropy = -jnp.sum(source_mask * jnp.log(source_mask + 1e-8))
        # weight = jnp.exp(-5.0*source_mask)

        entropy_loss = (entropy - jnp.log(2.1))**2
        del_loss = jnp.mean(
                (R*(1.0 - source_mask[None,:]))**2
                )
        return entropy_loss + del_lambda*del_loss, (entropy_loss, del_loss)

    def pred(model):
        q = graph["pressure"]
        q = q.at[:, unknown_idx].set(model.unknown_pressure)
        return model(q.T, graph["edge_features"], graph["edge_index"])


    num_test_steps = max(10, cfg["test_steps"])

    schedule = optax.exponential_decay(
                init_value=cfg["init_lr"],
                transition_steps=cfg["transition_steps"],
                decay_rate=cfg["decay_rate"]
                )
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(
            eqx.filter(model, eqx.is_array)
            )

    step_list = []
    loss_list = []
    loss_aux_list = []
    iter_t_list = []
    start = time.time()
    for step in range(cfg["iters"]):
        lam = jnp.asarray(cfg["lambda_init"] + cfg["lambda_fin"] * step / cfg["iters"])
        model, opt_state, loss, aux = make_step(model, opt_state, optimizer, loss_fn, lam)
        if step % cfg["log_every"] == 0:
            iter_t_list.append((time.time() - start) / cfg["log_every"])
            step_list.append(step)
            loss_list.append(loss)
            loss_aux_list.append(aux)
            lr = schedule(step)
            sm = pred(model)
            top4 = jnp.argsort(sm)[-4:][::-1]
            nodes = graph["nodes"][top4]
            print(f"step={step} | loss={loss:.3e} | lr={float(lr):.3e} | lam={float(lam):.3e} | {nodes[0]} , {nodes[1]} , {nodes[2]}, {nodes[3]} | {sm[top4]}")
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
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.xlabel("Train Step")
    plt.grid()
    plt.savefig(out_dir / "loss.png")
    plt.close()

    # q_pred = rollout_fn(model)
    # err_wrt_time = jnp.linalg.norm(
    #         q_pred[:num_test_steps,:-1] - test_data["q"][:num_test_steps],
    #         axis=1
    #         )
    # test_t = test_data["t"][:num_test_steps]
    # plt.plot(test_t, err_wrt_time)
    # plt.ylabel("Error Norm")
    # plt.yscale("log")
    # plt.xlabel("Test Time")
    # plt.grid()
    # plt.savefig(out_dir / "test.png")
    # plt.close()

    source_mask = pred(model)
    pressure = np.asarray(P_std*graph["pressure"] + P_mean).copy()
    pressure[:,unknown_idx] = np.asarray(P_std*model.unknown_pressure + P_mean)

    np.savez(
            out_dir / "res.npz",
            train_steps=np.asarray(step_list),
            loss=np.asarray(loss_list),
            loss_aux=np.asarray(loss_aux_list),
            source_mask=np.asarray(source_mask),
            pressure=pressure,
            )

    with open(out_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, sort_keys=False)
