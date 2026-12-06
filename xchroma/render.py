"""Render the approved orange map without transforming the stored prediction."""
from pathlib import Path


def render_prediction(npz_path, png_path):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(npz_path, allow_pickle=False) as data:
        matrix = data["prediction"].copy()
        start, end = int(data["start"]), int(data["end"])
        cell = str(data["cell"].item()) if "cell" in data else ""
        chrom = str(data["chrom"].item())
    if matrix.shape != (1000, 1000) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 1000 × 1000 prediction")
    low, high = np.percentile(matrix, [1, 99])
    if high <= low:
        high = low + 1
    cmap = matplotlib.colormaps["YlOrRd"].copy()
    cmap.set_bad("white")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(7.6, 6.8), layout="constrained")
        try:
            artist = ax.imshow(matrix, origin="upper", interpolation="nearest", cmap=cmap,
                               vmin=low, vmax=high,
                               extent=(start / 1000, end / 1000, end / 1000, start / 1000))
            label = "Position in submitted DNA (kb)" if chrom == "submitted_sequence" else f"{chrom} position (kb)"
            ax.set_xlabel(label)
            ax.set_ylabel(label)
            ax.set_title(f"{cell} · predicted 3D genome" if cell else "Predicted 3D genome", pad=12)
            fig.colorbar(artist, ax=ax, shrink=.8, label="ln(O/E)")
            fig.savefig(Path(png_path), dpi=160, facecolor="white")
        finally:
            plt.close(fig)
    return {"colormap": "YlOrRd", "color_limits": [float(low), float(high)],
            "rule": "P1–P99; display only; numerical values unchanged",
            "diagonal": "top-left to bottom-right"}
