"""Plotting functions for the classifier-visualization project.

The functions in this file only draw; the data split, scaling, fitting and
prediction calls are kept in ``main.py`` so the figures and the evaluation
setup stay separate.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


# Strong colours for the observed points and pastel colours for the regions.
POINT_COLORS = ["#2E6FBB", "#D9792B", "#2A9D8F"]
REGION_COLORS = ["#DCE8F7", "#FBE3D0", "#D5EFEA"]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def _class_axis_labels(ax):
    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")


# Task #1, slides 43--46: 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted class regions and overlay the measured flowers.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    xx, yy : 2D arrays from ``np.meshgrid`` (petal length, petal width)
    region : 2D array of predicted class IDs, shape ``xx.shape``
    X : array of shape (n, 2), columns are petal length and petal width
    y : array of class IDs in {0, 1, 2}
    """
    if region.shape != xx.shape:
        raise ValueError("region must have the same shape as xx and yy")

    levels = [-0.5, 0.5, 1.5, 2.5]
    region_cmap = ListedColormap(REGION_COLORS)
    region_norm = BoundaryNorm(levels, region_cmap.N)

    ax.contourf(
        xx,
        yy,
        region,
        levels=levels,
        cmap=region_cmap,
        norm=region_norm,
        alpha=0.9,
        antialiased=True,
    )
    # Thin class boundaries make the winning-class changes visible.
    ax.contour(
        xx,
        yy,
        region,
        levels=[0.5, 1.5],
        colors="#5E6A75",
        linewidths=0.8,
        alpha=0.55,
    )

    for k, name in enumerate(CLASS_NAMES):
        mask = y == k
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            s=22,
            color=POINT_COLORS[k],
            edgecolor="white",
            linewidth=0.45,
            label=name,
            zorder=3,
        )

    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    _class_axis_labels(ax)
    ax.set_title("Predicted regions and observed species", fontsize=11)
    ax.legend(loc="upper left", frameon=True, fontsize=8, title="Observed species")
    ax.grid(False)


# Task #1, slides 47--49: one probability map per class
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability panel per class using a common 0--1 scale.

    ``probabilities`` has shape ``(ny, nx, n_classes)``.  The columns follow
    ``class_names``, not necessarily the order of ``plt.scatter`` labels.
    """
    if probabilities.ndim != 3 or probabilities.shape[-1] != len(class_names):
        raise ValueError("probabilities must have shape (ny, nx, n_classes)")

    levels = np.linspace(0.0, 1.0, 11)
    cmap = plt.get_cmap("viridis")

    for k, (ax, name) in enumerate(zip(axes, class_names)):
        im = ax.contourf(
            xx,
            yy,
            probabilities[..., k],
            levels=levels,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            antialiased=True,
        )
        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))
        _class_axis_labels(ax)
        ax.set_title(f"P({name})", fontsize=11)
        cbar = ax.figure.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.035,
            ticks=[0.0, 0.5, 1.0],
        )
        cbar.set_label("Predicted probability", fontsize=8)
        cbar.ax.tick_params(labelsize=8)


# Task #2, slides 50--52: binary decision plane in 3D
def plot_boundary_3d(ax, model, X, y):
    """Plot the fitted binary model's P(virginica)=0.5 plane.

    The binary model is fitted in raw centimetres and uses columns
    ``[sepal width x2, petal length x3, petal width x4]``.
    """
    coef = np.asarray(model.coef_[0], dtype=float)
    intercept = float(np.asarray(model.intercept_).ravel()[0])
    if abs(coef[2]) < 1e-12:
        raise ValueError("x4 coefficient is zero; the boundary is not an x4 function")

    x2 = np.linspace(X[:, 0].min() - 0.10, X[:, 0].max() + 0.10, 25)
    x3 = np.linspace(X[:, 1].min() - 0.20, X[:, 1].max() + 0.20, 25)
    gx2, gx3 = np.meshgrid(x2, x3)

    # w2*x2 + w3*x3 + w4*x4 + b = 0  ->  solve for x4.
    gx4 = -(coef[0] * gx2 + coef[1] * gx3 + intercept) / coef[2]
    z_lo = float(min(X[:, 2].min(), np.nanmin(gx4)) - 0.10)
    z_hi = float(max(X[:, 2].max(), np.nanmax(gx4)) + 0.10)

    # The plane extends outside the flower range.  Showing the whole plane
    # avoids a misleading cut and keeps the linear geometry visible.
    ax.computed_zorder = False
    ax.plot_surface(
        gx2,
        gx3,
        gx4,
        color="#9EA9B7",
        alpha=0.28,
        linewidth=0,
        antialiased=True,
        shade=False,
        zorder=0,
    )

    for k, name in [(1, "versicolor"), (2, "virginica")]:
        mask = y == k
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            s=22,
            color=POINT_COLORS[k],
            edgecolor="black",
            linewidth=0.35,
            alpha=1.0,
            label=name,
            depthshade=False,
            zorder=5,
        )

    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=7)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=7)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=7)
    ax.set_xlim(float(x2.min()), float(x2.max()))
    ax.set_ylim(float(x3.min()), float(x3.max()))
    ax.set_zlim(z_lo, z_hi)
    ax.view_init(elev=22, azim=-62)
    ax.set_title("P(virginica) = 0.5 decision plane", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)


# Task #3, slide 53: probability volume in 3D
def plot_probability_3d(ax, model, X, y):
    """Show a class probability on a 3D probe grid.

    The model has ``classes_ == [1, 2]`` for versicolor and virginica, so the
    virginica probability is column 1.  The column is located by class ID,
    rather than assumed, to make the dependence explicit.
    """
    n2, n3, n4 = 11, 15, 11
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), n2)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), n3)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), n4)
    gx2, gx3, gx4 = np.meshgrid(x2, x3, x4, indexing="ij")
    probes = np.column_stack([gx2.ravel(), gx3.ravel(), gx4.ravel()])

    proba = model.predict_proba(probes)
    virginica_index = int(np.where(model.classes_ == 2)[0][0])
    p_virginica = proba[:, virginica_index]

    sc = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=10,
        alpha=0.48,
        depthshade=False,
    )

    for k, name in [(1, "versicolor"), (2, "virginica")]:
        mask = y == k
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            s=34,
            facecolors="none",
            edgecolors=POINT_COLORS[k],
            linewidths=1.1,
            label=f"{name} (observed)",
            depthshade=False,
            zorder=5,
        )

    cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.030, pad=0.10)
    cbar.set_label("P(virginica) at probe", fontsize=8)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=7)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=7)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=7)
    ax.set_xlim(float(x2.min()), float(x2.max()))
    ax.set_ylim(float(x3.min()), float(x3.max()))
    ax.set_zlim(float(x4.min()), float(x4.max()))
    ax.view_init(elev=20, azim=-58)
    ax.set_title("P(virginica) on a 3D probe grid", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)


# Task #4, optional extension hook: replay one saved classifier state
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved-state prediction map.

    ``state`` is ``(W, b, scaler)``; ``grid`` contains raw petal coordinates
    in centimetres, and ``X`` contains the raw measured flowers.
    """
    weights, bias, scaler = state
    scaled_grid = scaler.transform(grid)
    labels = np.argmax(scaled_grid @ weights + bias, axis=1).reshape(shape)
    gx = grid[:, 0].reshape(shape)
    gy = grid[:, 1].reshape(shape)
    levels = [-0.5, 0.5, 1.5, 2.5]
    ax.contourf(
        gx,
        gy,
        labels,
        levels=levels,
        cmap=ListedColormap(REGION_COLORS),
        norm=BoundaryNorm(levels, 3),
        alpha=0.9,
    )
    ax.contour(
        gx,
        gy,
        labels,
        levels=[0.5, 1.5],
        colors="#5E6A75",
        linewidths=0.7,
    )
    for k, name in enumerate(CLASS_NAMES):
        mask = y == k
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            s=14,
            color=POINT_COLORS[k],
            edgecolor="white",
            linewidth=0.25,
            label=name,
            zorder=3,
        )
    ax.set_xlim(float(grid[:, 0].min()), float(grid[:, 0].max()))
    ax.set_ylim(float(grid[:, 1].min()), float(grid[:, 1].max()))
    _class_axis_labels(ax)
