"""
GoldTrace — Automatic Sentinel-2 Hub Area Measurement & Visual Generator.

Computes scale-invariant spectral + texture segmentation of gold processing hubs
(e.g., Souq Al-Abidiya) from openEO Sentinel-2 L2A GeoTIFF composites.

Outputs:
  - demo/<hub>_area_<mode>.csv
  - demo/<hub>_area_chart.png (Slide 5 ready)
  - demo/<hub>_swir_<label>.png (clean SWIR frames with Copernicus attribution)
  - demo/<hub>_2026_vs_2019_overlay.png (2026 SWIR with 2019 dashed contour)
  - demo/<hub>_validation_grid.png (visual QA of automatic contours for all periods)

Contains modified Copernicus Sentinel data 2019–2026.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import rasterio
from scipy import ndimage
from skimage import measure, morphology

BAND_NAMES = ["B02", "B03", "B04", "B08", "B11", "B12"]


def load_tif(path: Path) -> tuple[np.ndarray, float]:
    """Load (6, H, W) float32 array and pixel area in km^2."""
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        px_w, px_h = abs(src.res[0]), abs(src.res[1])
        px_area_km2 = (px_w * px_h) / 1e6
    return arr, px_area_km2


def normalize_to_desert_background(arr: np.ndarray, border_px: int = 45) -> np.ndarray:
    """
    Standardize each band relative to the undisturbed desert border using median & MAD.
    Cancels out sun-angle, atmospheric drift, and ESA PB04.00 (+1000 DN) offsets.
    """
    bands, h, w = arr.shape
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border_px, :] = True
    border_mask[-border_px:, :] = True
    border_mask[:, :border_px] = True
    border_mask[:, -border_px:] = True

    z = np.zeros_like(arr, dtype=np.float32)
    for i in range(bands):
        b = arr[i]
        vals = b[border_mask & np.isfinite(b)]
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        scale = max(1.4826 * mad, 1e-3)
        z[i] = np.where(np.isfinite(b), (b - med) / scale, 0.0)
    return z


def local_std(img: np.ndarray, size: int = 5) -> np.ndarray:
    """Fast local standard deviation over a size x size window."""
    mean = ndimage.uniform_filter(img, size=size, mode="nearest")
    mean_sq = ndimage.uniform_filter(img * img, size=size, mode="nearest")
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(var)


def segment_processing_hub(
    arr: np.ndarray,
    texture_thresh: float = 1.05,
    closing_radius: int = 3,
    seed_radius_px: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Segment the central gold processing hub from surrounding desert & dark basalt ridges.

    Uses:
      1. Multi-band local spatial texture (high-frequency built-up roofs, milling yards, tailings)
         — separates anthropogenic hub structures from both smooth desert and smooth dark rock.
      2. Morphological opening/closing + hole filling + center-seeded connected component.
    """
    z = normalize_to_desert_background(arr)

    # Local texture across visible (B02, B03, B04) + NIR (B08) + SWIR (B11, B12)
    # Visible bands (10 m native) give sharpest response to anthropogenic roofs & yards
    weights = [1.2, 1.2, 1.2, 1.0, 0.7, 0.7]
    tex = np.zeros(arr.shape[1:], dtype=np.float32)
    for i, w_b in enumerate(weights):
        tex += w_b * local_std(z[i], size=5)
    tex /= sum(weights)

    # Slight smoothing to merge individual sheds/yards into a contiguous hub footprint
    score = ndimage.gaussian_filter(tex, sigma=1.6)

    raw_mask = score > texture_thresh

    # Clean up small desert speckles and bridge internal streets/alleys
    selem_open = morphology.disk(2)
    selem_close = morphology.disk(closing_radius)
    cleaned = morphology.opening(raw_mask, selem_open)
    cleaned = morphology.closing(cleaned, selem_close)
    cleaned = ndimage.binary_fill_holes(cleaned)

    # Keep only connected component(s) touching the central seed box of the hub
    labeled, num = ndimage.label(cleaned)
    h, w = cleaned.shape
    cy, cx = h // 2, w // 2
    seed_slice = labeled[
        max(0, cy - seed_radius_px) : min(h, cy + seed_radius_px),
        max(0, cx - seed_radius_px) : min(w, cx + seed_radius_px),
    ]
    seed_labels = [lbl for lbl in np.unique(seed_slice) if lbl > 0]

    if not seed_labels:
        return np.zeros((h, w), dtype=bool), score

    # Keep the primary hub component (and any large adjacent yard >= 10% of main area inside seed)
    counts = {lbl: int(np.sum(labeled == lbl)) for lbl in seed_labels}
    main_lbl = max(counts, key=counts.get)
    main_area = counts[main_lbl]
    keep = {lbl for lbl, cnt in counts.items() if cnt >= 0.10 * main_area}

    hub_mask = np.isin(labeled, list(keep))
    return hub_mask, score


def make_swir_rgb(arr: np.ndarray) -> np.ndarray:
    """
    Create consistent SWIR composite (R=B12, G=B11, B=B04) normalized via desert z-scores
    so 2019..2026 have identical visual contrast.
    """
    z = normalize_to_desert_background(arr)
    # Map z in [-3.5, +3.5] -> [0, 1]
    rgb = np.stack([z[5], z[4], z[2]], axis=-1)
    rgb = np.clip((rgb + 3.5) / 7.0, 0.0, 1.0)
    return (rgb * 255).astype(np.uint8)


def add_attribution(img_uint8: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img_uint8)
    draw = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    box_h = 22
    draw.rectangle([0, h - box_h, w, h], fill=(10, 14, 22, 185))
    draw.text((8, h - box_h + 5), text, fill=(235, 240, 248, 255))
    return im


def parse_period_to_float_year(label: str) -> float:
    m_q = re.match(r"^(\d{4})_Q([1-4])$", label)
    if m_q:
        return int(m_q.group(1)) + (int(m_q.group(2)) - 0.5) / 4.0
    m_y = re.match(r"^(\d{4})$", label)
    if m_y:
        # November dry-season midpoint
        return int(m_y.group(1)) + 10.5 / 12.0
    return 0.0


def classify_risk(area_km2: float, is_shrinking_2yr: bool, sanctioned_country: bool = True) -> str:
    """Draft GoldTrace risk rule (12-metodika-rascheta-riska.md)."""
    if is_shrinking_2yr:
        return "Low"
    if sanctioned_country and area_km2 >= 1.0:
        return "High"
    return "Medium"


def plot_growth_chart(df: pd.DataFrame, out_path: Path, hub_title: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    x = df["year_float"].values
    y = df["area_km2"].values
    roll = df["rolling_3yr_km2"].values

    ax.grid(True, linestyle="--", alpha=0.4, color="#94A3B8")
    if "area_low_km2" in df.columns and "area_high_km2" in df.columns:
        ax.fill_between(
            x,
            df["area_low_km2"].values,
            df["area_high_km2"].values,
            color="#93C5FD",
            alpha=0.32,
            label="Threshold sensitivity band (±0.08)",
        )
    ax.plot(x, y, "o-", color="#2563EB", linewidth=1.8, markersize=7, label="Measured hub area (Sentinel-2 L2A)")
    ax.plot(x, roll, "-", color="#DC2626", linewidth=2.8, label="3-year rolling average")

    # Annotate key points
    for xi, yi, lbl in zip(x, y, df["period"]):
        if lbl in {"2019", "2022", "2026"} or lbl.endswith("_Q4"):
            ax.annotate(
                f"{yi:.2f}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    # Vertical line: April 2023 Sudan war start
    war_x = 2023 + 3.5 / 12.0
    ax.axvline(war_x, color="#B91C1C", linestyle="--", linewidth=1.6, alpha=0.85)
    ax.text(
        war_x + 0.08,
        ax.get_ylim()[0] + 0.15 * (max(y) - min(y) + 1),
        "April 2023\nSudan war begins",
        color="#991B1B",
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
    )

    is_yearly = all(re.match(r"^\d{4}$", p) for p in df["period"])
    ax.set_title(f"{hub_title} — Automatic Footprint Growth (2019–2026)", fontsize=13, fontweight="bold", color="#0F172A", pad=12)
    ax.set_ylabel("Processing Hub Area (km²)", fontsize=10.5, fontweight="bold", color="#334155")
    ax.set_xlabel(
        "Year (November dry-season composite)" if is_yearly else "Year (Quarterly cloud-masked median composites)",
        fontsize=10.5,
        fontweight="bold",
        color="#334155",
    )
    if is_yearly:
        ax.set_xticks(x)
        ax.set_xticklabels(df["period"].tolist(), fontsize=9.5)
    ax.set_ylim(bottom=0, top=max(y) * 1.22)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)

    fig.text(
        0.99,
        0.01,
        "Source: Copernicus Sentinel-2 L2A (openEO CDSE). Contains modified Copernicus Sentinel data 2019–2026.",
        ha="right",
        fontsize=7.5,
        color="#64748B",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_overlay_2026_vs_2019(
    rgb_2026: np.ndarray,
    mask_2019: np.ndarray,
    mask_2026: np.ndarray,
    area_2019: float,
    area_2026: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=220)
    ax.imshow(rgb_2026)

    for contour in measure.find_contours(mask_2019.astype(float), 0.5):
        ax.plot(contour[:, 1], contour[:, 0], linestyle="--", linewidth=2.2, color="#FACC15", label="Nov 2019 footprint")
    for contour in measure.find_contours(mask_2026.astype(float), 0.5):
        ax.plot(contour[:, 1], contour[:, 0], linestyle="-", linewidth=2.2, color="#EF4444", label="Nov 2026 footprint")

    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(),
        [
            f"Nov 2019 (~{area_2019:.2f} km²)",
            f"Nov 2026 (~{area_2026:.2f} km², ×{area_2026 / max(area_2019, 1e-6):.2f})",
        ],
        loc="upper right",
        facecolor="#0F172A",
        edgecolor="#475569",
        labelcolor="white",
        fontsize=9.5,
    )
    ax.set_axis_off()
    ax.set_title("Souq Al-Abidiya — SWIR Expansion (2019 vs 2026)", fontsize=12, fontweight="bold", color="#0F172A", pad=8)
    fig.text(
        0.5,
        0.015,
        "Contains modified Copernicus Sentinel data 2019–2026 | GoldTrace automatic outline",
        ha="center",
        fontsize=8,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_validation_grid(
    items: list[tuple[str, np.ndarray, np.ndarray, float]],
    out_path: Path,
) -> None:
    n = len(items)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (label, rgb, mask, area_km2) in zip(axes_flat, items):
        ax.imshow(rgb)
        for contour in measure.find_contours(mask.astype(float), 0.5):
            ax.plot(contour[:, 1], contour[:, 0], color="#EF4444", linewidth=1.6)
        ax.set_title(f"{label}: {area_km2:.2f} km²", fontsize=11, fontweight="bold")
        ax.set_axis_off()

    for ax in axes_flat[n:]:
        ax.set_axis_off()

    plt.suptitle("GoldTrace — Automatic Segmentation QA (Souq Al-Abidiya)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Sentinel-2 hub composites and generate GoldTrace demo assets")
    parser.add_argument("--hub", default="abidiya")
    parser.add_argument("--mode", choices=["yearly", "quarterly"], default="yearly")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--demo-dir", type=Path, default=Path("demo"))
    parser.add_argument("--thresh", type=float, default=1.05, help="Segmentation score threshold")
    parser.add_argument("--closing-radius", type=int, default=3, help="Morphological closing radius (pixels)")
    args = parser.parse_args()

    in_dir = args.data_dir / args.hub / args.mode
    tif_files = sorted(in_dir.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(f"No .tif files found in {in_dir}")

    args.demo_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    qa_items = []
    stored_rgb: dict[str, np.ndarray] = {}
    stored_mask: dict[str, np.ndarray] = {}

    hub_short = "Souq Al-Abidiya" if args.hub == "abidiya" else ("Jebel Amer" if args.hub == "jebel_amer" else args.hub)

    for tif_path in tif_files:
        label = tif_path.stem
        arr, px_area_km2 = load_tif(tif_path)
        mask, _ = segment_processing_hub(
            arr,
            texture_thresh=args.thresh,
            closing_radius=args.closing_radius,
        )
        mask_low, _ = segment_processing_hub(
            arr,
            texture_thresh=args.thresh + 0.08,
            closing_radius=args.closing_radius,
        )
        mask_high, _ = segment_processing_hub(
            arr,
            texture_thresh=max(0.5, args.thresh - 0.08),
            closing_radius=args.closing_radius,
        )
        area_km2 = float(mask.sum()) * px_area_km2
        area_low_km2 = float(mask_low.sum()) * px_area_km2
        area_high_km2 = float(mask_high.sum()) * px_area_km2
        rgb = make_swir_rgb(arr)

        stored_rgb[label] = rgb
        stored_mask[label] = mask
        qa_items.append((label, rgb, mask, area_km2))

        rows.append(
            {
                "period": label,
                "year_float": parse_period_to_float_year(label),
                "area_km2": round(area_km2, 3),
                "area_low_km2": round(min(area_low_km2, area_km2), 3),
                "area_high_km2": round(max(area_high_km2, area_km2), 3),
                "pixels": int(mask.sum()),
            }
        )

        # Save clean SWIR frame for key slide years (or all yearly frames)
        if args.mode == "yearly" or label in {"2019_Q4", "2022_Q4", "2026_Q4"}:
            out_png = args.demo_dir / f"{args.hub}_swir_{label}.png"
            add_attribution(
                rgb,
                f"{hub_short} ({label}) | Contains modified Copernicus Sentinel data {label[:4]}",
            ).save(out_png)

    df = pd.DataFrame(rows).sort_values("year_float").reset_index(drop=True)
    window = 3 if args.mode == "yearly" else 12
    df["rolling_3yr_km2"] = df["area_km2"].rolling(window=window, min_periods=1).mean().round(3)

    base_area = df.loc[0, "area_km2"]
    df["growth_vs_start_x"] = (df["area_km2"] / max(base_area, 1e-6)).round(2)

    # Check 2-year consecutive shrink on rolling avg
    shrinking = False
    if len(df) >= 3:
        shrinking = bool(
            df["rolling_3yr_km2"].iloc[-1] < df["rolling_3yr_km2"].iloc[-2]
            and df["rolling_3yr_km2"].iloc[-2] < df["rolling_3yr_km2"].iloc[-3]
        )
    df["risk_level"] = [
        classify_risk(a, shrinking if i == len(df) - 1 else False, sanctioned_country=True)
        for i, a in enumerate(df["area_km2"])
    ]

    csv_path = args.demo_dir / f"{args.hub}_area_{args.mode}.csv"
    df.to_csv(csv_path, index=False)

    print(f"\n=== GoldTrace Results ({args.hub} / {args.mode}, thresh={args.thresh}) ===")
    print(df[["period", "area_km2", "rolling_3yr_km2", "growth_vs_start_x", "risk_level"]].to_string(index=False))

    hub_title = "Souq Al-Abidiya (River Nile State, Sudan)" if args.hub == "abidiya" else args.hub
    plot_growth_chart(df, args.demo_dir / f"{args.hub}_area_chart_{args.mode}.png", hub_title)
    plot_validation_grid(qa_items[:12], args.demo_dir / f"{args.hub}_validation_grid_{args.mode}.png")

    start_key = "2019" if "2019" in stored_mask else ("2019_Q4" if "2019_Q4" in stored_mask else df["period"].iloc[0])
    end_key = "2026" if "2026" in stored_mask else ("2026_Q4" if "2026_Q4" in stored_mask else df["period"].iloc[-1])
    if start_key in stored_mask and end_key in stored_mask:
        plot_overlay_2026_vs_2019(
            stored_rgb[end_key],
            stored_mask[start_key],
            stored_mask[end_key],
            float(df.loc[df["period"] == start_key, "area_km2"].iloc[0]),
            float(df.loc[df["period"] == end_key, "area_km2"].iloc[0]),
            args.demo_dir / f"{args.hub}_overlay_{start_key}_vs_{end_key}.png",
        )

    print(f"\n[GoldTrace] Saved CSV and visuals to {args.demo_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
