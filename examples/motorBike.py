from PolyVecMesh import PolyVecMesh as pvm
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.collections import PolyCollection
import numpy as np

def plot_mesh(ax, polygons, closed, color, title):

    ax.add_collection(
        PolyCollection(
            polygons,
            closed=closed,
            facecolors="white",
            edgecolors=color,
            linewidths=0.5,
            antialiased=True,
            zorder=-1
        ),
        autolim=True
    )

    ax.autoscale(enable=True, tight=True)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)

    # Zoom region
    x0, x1 = -0.3, 1.75
    y0, y1 = 0.0, 1.4

    aspectWidthToHeight = (y1 - y0) / (x1 - x0)
    inset_width = 5

    inset = inset_axes(
        ax,
        width=inset_width,
        height=inset_width * aspectWidthToHeight,
        bbox_to_anchor=(1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0
    )

    inset.add_collection(
        PolyCollection(
            polygons,
            closed=closed,
            facecolors="white",
            edgecolors=color,
            linewidths=0.5,
            antialiased=True
        )
    )

    inset.set_xlim(x0, x1)
    inset.set_ylim(y0, y1)
    inset.set_aspect("equal", adjustable="box")
    inset.tick_params(left=False, bottom=False,
                      labelleft=False, labelbottom=False)

    for spine in inset.spines.values():
        spine.set_linewidth(2)

    mark_inset(ax, inset, loc1=2, loc2=4,
               fc="none", ec="black", linewidth=2)

    ax.add_patch(
        plt.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor="black",
            linewidth=2, zorder=1
        )
    )

    ax.axis("off")


if __name__ == "__main__":

    vtkFile = r'resources\motorBike.vtm'
    mesh = pvm(vtkFile, tol=np.inf)

    # Extract geometry
    meshLines = mesh.create_collection("internalMesh")
    polygons_seed = mesh.grow_from_seeds(
        regionName="internalMesh",
        seed_points=[(-5, 8), (15, 8)],
        normal_tol=0.25
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 20))

    plot_mesh(axes[0], meshLines, False, "black", "Create collection")
    plot_mesh(axes[1], polygons_seed, True, "red", "Grow from seeds")

    plt.tight_layout()
    plt.savefig(r"imgs/motorBike_comparison.svg",
                dpi=300, bbox_inches="tight")
    plt.show()