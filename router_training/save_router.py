"""Save the winning router as the file the gateway loads: gateway/routing/router.npz (committed).

    python -m router_training.save_router

It is the router scored in results/test.md: fitted, and its lambdas picked, on training data only.
"""
import numpy as np

from gateway.routing.router import ARTIFACT, choose, load, save
from router_training.embed_queries import path_for
from router_training.evaluate import ROUTERS, WINNER
from router_training.pool import POOL
from router_training.splits import load_table
from router_training.tune import operating_points, training_data


def main() -> None:
    make, train = ROUTERS[WINNER][0], training_data()
    router = make().fit(*train[:3])
    lambdas = {point: float(lam) for point, lam in operating_points(make, *train).items()}
    save(router, {"version": f"llmrouterbench-knn{router.k}", "models": POOL, "lambdas": lambdas})

    # The saved file must route exactly like the router that was evaluated.
    loaded, meta = load()
    emb = np.load(path_for(64))[load_table()[0]["split"] != "train"]
    for lam in meta["lambdas"].values():
        same = choose(*router.predict(emb), lam) == choose(*loaded.predict(emb), lam)
        assert same.all(), f"{(~same).sum()} of {len(same)} picks changed after saving"
    print(f"{ARTIFACT} ({ARTIFACT.stat().st_size / 1e6:.1f} MB): {len(emb):,} picks identical, {meta}")


if __name__ == "__main__":
    main()
