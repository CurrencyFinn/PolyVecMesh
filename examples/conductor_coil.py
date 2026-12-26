from PolyVecMesh import PolyVecMesh as pvm
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np


if __name__ == "__main__":
    vtmFile = r'resources\conductor_coil.vtm'
    mesh = pvm(vtmFile)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    colors = ["#cc3311", "#ee7733", "#0077bb"]

    seed = (0.0, 0.0)

    for i, name in enumerate(mesh.names):

        # Grow from seed
        polygons_seed = mesh.grow_from_seeds(
            regionName=name,
            seed_points=[seed],
            normal_tol=0.25
        )

        poly_seed = PolyCollection(
            polygons_seed,
            closed=True,
            facecolors=colors[i],
            edgecolors='k',
            linewidths=0.1,
            antialiased=False
        )
        axes[0].add_collection(poly_seed)

        # Create collection
        polygons_mesh = mesh.create_collection(name)

        poly_mesh = PolyCollection(
            polygons_mesh,
            closed=True,
            facecolors=colors[i],
            edgecolors='k',
            linewidths=0.1,
            antialiased=False
        )
        axes[1].add_collection(poly_mesh)

    def polygon_storage(polygons):
        return sum(p.nbytes for p in polygons)

    print(f"Grow from seed: {polygon_storage(polygons_seed) / 1024**2:.3f} MB")
    print(f"Create collection: {polygon_storage(polygons_mesh) / 1024**2:.3f} MB")

    # Formatting
    axes[0].set_title("Grow from seed")
    axes[1].set_title("Create collection")

    for ax in axes:
        ax.autoscale(enable=True, tight=True)
        ax.set_aspect('equal', adjustable='box')
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(r"imgs/multi_coil_comparison.svg", dpi=300, bbox_inches="tight")
    plt.show()