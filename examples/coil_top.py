from PolyVecMesh import PolyVecMesh as pvm
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import os

if __name__ == "__main__":
    vtmFile = r'resources\topview.vtm'
    mesh = pvm(vtmFile)

    # Extract geometry
    meshLines = mesh.create_collection("internalMesh")

    seed = (0.0, 0.0)
    polygons_seed = mesh.grow_from_seeds(
        regionName="internalMesh",
        seed_points=[seed],
        normal_tol=1e-3
    )

    # Three side-by-side plots
    fig, axes = plt.subplots(1, 3, figsize=(30, 10))
    ax1, ax2, ax3 = axes

    # 1. LineCollection
    ax1.add_collection(
        LineCollection(meshLines, linewidths=0.5, edgecolors="k")
    )
    ax1.set_title("LineCollection")

    # 2. PolyCollection
    ax2.add_collection(
        PolyCollection(
            meshLines,
            closed=True,
            facecolors="white",
            edgecolors="k",
            linewidths=0.5,
            antialiased=False
        )
    )
    ax2.set_title("PolyCollection")

    # 3. Grow from seed
    ax3.add_collection(
        PolyCollection(
            polygons_seed,
            closed=True,
            facecolors="white",
            edgecolors="k",
            linewidths=0.5,
            antialiased=False
        )
    )
    ax3.set_title("Grow from seed")

    # Formatting
    for ax in axes:
        ax.autoscale(enable=True, tight=True)
        ax.set_aspect('equal', adjustable='box')
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # Save individual SVGs and report file sizes
    plots = [
        ("LineCollection", meshLines, "linecollection"),
        ("PolyCollection", meshLines, "polycollection"),
        ("Grow from seed", polygons_seed, "grow_from_seed")
    ]

    print("\nSVG file sizes:")

    for title, polygons, filename in plots:
        fig_single, ax = plt.subplots(figsize=(10, 10))

        if filename == "linecollection":
            ax.add_collection(
                LineCollection(polygons, linewidths=0.5, edgecolors="k")
            )
        else:
            ax.add_collection(
                PolyCollection(
                    polygons,
                    closed=True,
                    facecolors="white",
                    edgecolors="k",
                    linewidths=0.5,
                    antialiased=False
                )
            )

        ax.autoscale(enable=True, tight=True)
        ax.set_aspect('equal', adjustable='box')
        ax.axis("off")

        filepath = f"imgs/{filename}.svg"
        fig_single.savefig(filepath, bbox_inches="tight")

        size_mb = os.path.getsize(filepath) / (1024**2)
        print(f"{title:20s}: {size_mb:10.3f} MB")

        plt.close(fig_single)