from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RANGE_MAX = 2**32 - 1


def assign_loads(
    keys: np.ndarray,
    ring_positions: np.ndarray,
    ring_to_server: np.ndarray,
    n_servers: int,
) -> np.ndarray:
    """Assign each key to the next clockwise ring position (wrap-around)."""
    loads = np.zeros(n_servers, dtype=np.int64)
    for k in keys:
        idx = bisect_left(ring_positions, int(k))
        if idx == len(ring_positions):
            idx = 0
        srv = int(ring_to_server[idx])
        loads[srv] += 1
    return loads


def stats(loads: np.ndarray) -> dict[str, float | int]:
    loads = np.asarray(loads)
    return {
        "min": int(loads.min()),
        "p25": float(np.percentile(loads, 25)),
        "median": float(np.median(loads)),
        "mean": float(loads.mean()),
        "p75": float(np.percentile(loads, 75)),
        "max": int(loads.max()),
        "std": float(loads.std(ddof=0)),
    }


def simulate(
    seed: int = 42,
    n_servers: int = 100,
    n_keys: int = 10_000,
    vnodes: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, RANGE_MAX + 1, size=n_keys, dtype=np.uint64)
    server_ids = rng.integers(0, RANGE_MAX + 1, size=n_servers, dtype=np.uint64)

    # For vnodes=1 we use server_ids as ring positions, each maps to itself.
    if vnodes == 1:
        order = np.argsort(server_ids)
        ring_positions = server_ids[order].astype(np.uint64)
        ring_to_server = order.astype(np.int64)
    else:
        # Create vnodes random positions per real server (e.g., 5 virtual nodes/server).
        ring_positions = rng.integers(
            0,
            RANGE_MAX + 1,
            size=n_servers * vnodes,
            dtype=np.uint64,
        )
        ring_to_server = np.repeat(np.arange(n_servers, dtype=np.int64), vnodes)

        # Shuffle so ring positions are independent of server index.
        perm = rng.permutation(n_servers * vnodes)
        ring_positions = ring_positions[perm]
        ring_to_server = ring_to_server[perm]

        # Sort ring by position.
        order = np.argsort(ring_positions)
        ring_positions = ring_positions[order]
        ring_to_server = ring_to_server[order]

    loads = assign_loads(keys, ring_positions, ring_to_server, n_servers)
    return keys, server_ids, loads, ring_positions, ring_to_server


def plot_hist(loads: np.ndarray, title: str, out_path: Path, bins: int = 20) -> None:
    """Save a histogram of server loads."""
    plt.figure(figsize=(8, 5))
    plt.hist(loads, bins=bins)
    plt.title(title)
    plt.xlabel("Load (number of keys assigned)")
    plt.ylabel("Number of servers")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    # Run both scenarios
    seed = 123
    n_servers = 100
    n_keys = 10_000

    _, _, loads1, _, _ = simulate(seed=seed, n_servers=n_servers, n_keys=n_keys, vnodes=1)
    _, _, loads5, _, _ = simulate(seed=seed, n_servers=n_servers, n_keys=n_keys, vnodes=5)

    s1, s5 = stats(loads1), stats(loads5)
    df = pd.DataFrame(
        [s1, s5],
        index=["No virtual nodes (1x)", "With 5 virtual nodes (5x)"],
    )
    print(df)

    # Plot and save histograms next to this script.
    here = Path(__file__).resolve().parent
    plot_hist(
        loads1,
        "Consistent hashing loads (100 servers, 10,000 keys) - 1 node/server",
        here / "consistent_hashing_loads_1x.png",
    )
    plot_hist(
        loads5,
        "Consistent hashing loads (100 servers, 10,000 keys) - 5 virtual nodes/server",
        here / "consistent_hashing_loads_5x.png",
    )
    print("Wrote: consistent_hashing_loads_1x.png")
    print("Wrote: consistent_hashing_loads_5x.png")


if __name__ == "__main__":
    main()