import jax.numpy as jnp
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from itertools import product
from pathlib import Path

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

    offsets = [
        (di, dj, dk)
        for di, dj, dk in product((-1, 0, 1), repeat=3)
        if (di, dj, dk) != (0, 0, 0)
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

    # Observed nodes: x < 0
    observed_mask = nodes[:, 0] < 0.0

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

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        data_dir / "acoustic_graph_3d.npz",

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

    return graph

if __name__ == "__main__":
    graph = init()
    for key, value in graph.items():
        print(key, value.shape)
