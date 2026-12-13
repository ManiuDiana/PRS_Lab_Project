"""Figures for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

import config  # noqa: E402

LANDUSE_COLORS = [
    "#ffffff",  # 0 no data
    "#b2182b",  # dense urban
    "#ef8a62",  # sparse urban
    "#7b3294",  # industrial
    "#636363",  # roads / rail
    "#4dac26",  # urban green
    "#e6d27a",  # agriculture / open
    "#1b7837",  # forest
    "#2166ac",  # water
]


def plot_maps(landuse, anomaly, zone_map, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(landuse, cmap=ListedColormap(LANDUSE_COLORS), vmin=0, vmax=len(LANDUSE_COLORS) - 1,
                   interpolation="nearest")
    axes[0].set_title("Land use (grouped)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LANDUSE_COLORS[g]) for g in config.LANDUSE_GROUPS]
    axes[0].legend(handles, config.LANDUSE_GROUPS.values(), loc="lower left", fontsize=7)

    limit = np.nanpercentile(np.abs(anomaly), 98)
    im = axes[1].imshow(anomaly, cmap="RdBu_r", vmin=-limit, vmax=limit)
    axes[1].set_title("Temperature anomaly (C vs. city median)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    zones = np.ma.masked_less(zone_map, 0)
    zone_cmap = plt.get_cmap("coolwarm", config.N_ZONES)
    im = axes[2].imshow(zones, cmap=zone_cmap, vmin=-0.5, vmax=config.N_ZONES - 0.5, interpolation="nearest")
    axes[2].set_title("k-means thermal zones")
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, ticks=range(config.N_ZONES))
    cbar.ax.set_yticklabels(config.ZONE_NAMES)

    for ax in axes:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca_scatter(components, zones, explained_ratio, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("coolwarm", config.N_ZONES)
    for z, name in enumerate(config.ZONE_NAMES):
        mask = zones == z
        ax.scatter(components[mask, 0], components[mask, 1], s=6, alpha=0.6, color=cmap(z), label=name)
    ax.set_xlabel(f"PC1 ({explained_ratio[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({explained_ratio[1]:.0%} of variance)")
    ax.set_title("Patches on the first two principal components")
    ax.legend(title="Real zone")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(config.ZONE_NAMES)), config.ZONE_NAMES)
    ax.set_yticks(range(len(config.ZONE_NAMES)), config.ZONE_NAMES)
    ax.set_xlabel("Predicted zone")
    ax.set_ylabel("Real zone")
    ax.set_title(title)
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_prediction_map(df, real_zones, predicted_zones, path):
    """Real vs. predicted zone per patch, drawn on the patch grid."""
    shape = (df["row"].max() + 1, df["col"].max() + 1)
    real = np.full(shape, np.nan)
    pred = np.full(shape, np.nan)
    real[df["row"], df["col"]] = real_zones
    pred[df["row"], df["col"]] = predicted_zones

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    cmap = plt.get_cmap("coolwarm", config.N_ZONES)
    for ax, data, title in zip(axes, (real, pred), ("Real zones", "Predicted zones (cross-validated)")):
        ax.imshow(data, cmap=cmap, vmin=-0.5, vmax=config.N_ZONES - 0.5, interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
