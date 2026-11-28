# GoldTrace — Satellite Check of Gold Origin for EU Importers

**CASSINI Hackathon 2026 · Challenge 3 — Countering transnational crime and terrorism with space data**

> *We check the ground, not the paperwork.*

GoldTrace uses free EU **Copernicus Sentinel-2 L2A** imagery via **CDSE openEO** to automatically measure the footprint and multi-year expansion of artisanal gold processing hubs (mill markets) in sanctioned jurisdictions, providing EU importers (Regulation (EU) 2017/821 & Council Regulation (EU) 2026/1724) with an independent pre-audit risk signal.

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/) and a free [Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/) account.

```bash
# 1. Install dependencies
uv sync

# 2. Fetch cloud-masked Sentinel-2 L2A median composites via CDSE openEO
uv run python fetch_openeo.py --hub abidiya --mode yearly
# (Optional quarterly series:)
uv run python fetch_openeo.py --hub abidiya --mode quarterly

# 3. Run automatic hub segmentation, generate CSV, SWIR frames & Slide 5 chart
uv run python analyze_hub.py --hub abidiya --mode yearly

# 4. Launch the interactive EU Compliance Signal Dashboard
uv run streamlit run app.py
```

## Project Structure

- `fetch_openeo.py` — Connects to `openeo.dataspace.copernicus.eu` via OIDC, masks clouds using the Sentinel-2 `SCL` band, and downloads median composites (`B02, B03, B04, B08, B11, B12`).
- `analyze_hub.py` — Performs background-normalized spectral + local texture segmentation, computes exact area in km² (10 m UTM pixels), and exports CSV time series, SWIR frames, 2019-vs-2026 contour overlay, QA grid, and growth chart.
- `app.py` — Offline-safe Streamlit compliance dashboard with interactive Plotly chart, SWIR comparison layers, 3D PyDeck transit map, downloadable PDF/Markdown/JSON compliance reports, and embedded 4-act live demo.
- `GoldTrace-live-demo1.html` — Self-contained 4-act interactive pitch walkthrough (*Locate → Measure → Score → Report*) using the automatic openEO measurements.

## Attribution & Ethics

- *Contains modified Copernicus Sentinel data 2019–2026.*
- Monitors land surfaces at 10 m resolution only — no individuals, no vehicles, no personal data (GDPR-safe).
- Outputs a ground-level **risk signal**, not forensic proof of origin for an individual gold bar.
