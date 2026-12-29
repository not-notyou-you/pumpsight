"""Draw app/contours.svg: altitude contours of Tanzania from the pump records.

Needs contourpy (installed with matplotlib). Run: python notebooks/build_background.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from contourpy import contour_generator
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
W, H = 1600, 1000

df = pd.read_csv(ROOT / "data/training set values.csv", usecols=["longitude", "latitude", "gps_height"])
df = df[(df["longitude"] > 20) & (df["gps_height"] > 0)]  # 0 means "not recorded"
cells = df.groupby([(df["longitude"] * 4).round() / 4, (df["latitude"] * 4).round() / 4])["gps_height"].median()
points = np.array(cells.index.tolist())

x = np.linspace(points[:, 0].min(), points[:, 0].max(), 200)
y = np.linspace(points[:, 1].min(), points[:, 1].max(), 125)
gx, gy = np.meshgrid(x, y)
rbf = RBFInterpolator(points, cells.to_numpy(), neighbors=40, smoothing=1, kernel="linear")
z = gaussian_filter(rbf(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape), 2.2)

gen = contour_generator(np.linspace(0, W, 200), np.linspace(H, 0, 125), z)
paths = []
for i, level in enumerate(range(100, 2500, 100)):
    d = "".join("M" + "L".join(f"{a:.0f} {b:.0f}" for a, b in line) for line in gen.lines(level) if len(line) > 12)
    if d:
        paths.append(f'<path d="{d}" stroke-width="{2 if i % 5 == 4 else 1}"/>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice">'
       f'<g fill="none" stroke="#0B6E8A" stroke-opacity=".2" stroke-linejoin="round">{"".join(paths)}</g></svg>')
(ROOT / "app/contours.svg").write_text(svg, encoding="utf-8")
