#!/usr/bin/env python3
"""Regression for point2dem's default search radius across raster tiles.

Run: python3 test_point2dem_tile_halo.py /path/to/point2dem
Requires numpy, rasterio, and pyproj. All fixture files are temporary.
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import rasterio
from pyproj import Transformer


def main(point2dem):
    # Full 16-point subblocks span 15 intervals of 10 m, so ASP's
    # estimated spacing (and default radius at 1 m resolution) is 9.375 m.
    rows, cols = np.mgrid[:72, :72]
    x = 500000.0 + 10.0 * cols
    y = -1200000.0 - 10.0 * rows
    z = 100.0 + 25.0 * np.sin(0.71 * cols) + 19.0 * np.cos(0.49 * rows)
    xyz = Transformer.from_crs("EPSG:3031", "EPSG:4978", always_xy=True).transform(x, y, z)
    projection = "+proj=stere +lat_0=-90 +lat_ts=-71 +lon_0=0 +datum=WGS84 +units=m +no_defs"
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        cloud = root / "cloud.tif"
        with rasterio.open(cloud, "w", driver="GTiff", width=72, height=72,
                           count=4, dtype="float64") as ds:
            ds.write(np.stack([*xyz, np.full_like(z, 0.1)]))

        def rasterize(shift, radius, filt):
            prefix = root / f"dem-{shift}-{radius}-{filt}"
            xmin, ymax = 500020 + shift, -1200020 - shift
            args = [point2dem, str(cloud), "-o", str(prefix), "--t_srs", projection,
                    "--tr", "1", "--threads", "1", "--tile-size", "256", "256",
                    "--rounding-error", "0", "--gdal-tap", "--t_projwin",
                    str(xmin), str(ymax - 600), str(xmin + 600), str(ymax),
                    "--search-radius-factor", str(radius), "--filter", filt]
            subprocess.run(args, check=True)
            suffix = "-DEM.tif" if filt == "weighted_average" else f"-{filt}-DEM.tif"
            with rasterio.open(str(prefix) + suffix) as ds:
                assert ds.shape == (600, 600)
                assert tuple(ds.bounds) == (xmin, ymax - 600, xmin + 600, ymax)
                return ds.read(1, masked=True), ds.transform

        # Keep an explicit-radius negative control. A shift of 32 m
        # changes the tile boundary locations but not the pixel centers.
        for radius, filt in [(10, "weighted_average"), (0, "weighted_average"),
                             (0, "count")]:
            a, ta = rasterize(0, radius, filt)
            b, tb = rasterize(32, radius, filt)
            assert ta.a == tb.a == 1 and ta.e == tb.e == -1
            assert tb.c - ta.c == ta.f - tb.f == 32
            left, right = a[52:580, 52:580], b[20:548, 20:548]
            masks_match = np.array_equal(np.ma.getmaskarray(left),
                                         np.ma.getmaskarray(right))
            assert masks_match, "NoData changed with tile phase"
            np.testing.assert_allclose(left.compressed(), right.compressed(),
                                       rtol=0, atol=1e-5,
                                       err_msg="Raster values changed with tile phase")
            if filt == "count":
                for r in (254, 255, 256, 257, 511, 512):
                    for c in (254, 255, 256, 257, 511, 512):
                        px, py = ta * (c + 0.5, r + 0.5)
                        d2 = (x - px)**2 + (y - py)**2
                        expected = np.count_nonzero(d2 <= 9.375**2)
                        assert not np.ma.getmaskarray(a)[r, c]
                        assert a[r, c] == expected, (r, c, a[r, c], expected)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(str(pathlib.Path(sys.argv[1]).resolve()))
