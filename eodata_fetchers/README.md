# eodata_fetchers

The imagery library of GeoSeek. It returns a picture of any place on any day from five sensors, read from public
archives without credentials:

| function | sensor | archive |
|---|---|---|
| `sentinel2_rgb` | Sentinel-2 | Planetary Computer |
| `landsat_rgb` | Landsat 8/9 | Planetary Computer |
| `sentinel1_rtc` | Sentinel-1 | Planetary Computer |
| `modis` | MODIS | NASA GIBS |
| `viirs` | VIIRS | NASA GIBS |

```python
import datetime as dt
import eodata_fetchers as eo

day = dt.datetime(2024, 7, 14)
res = eo.sentinel2_rgb(46.5, 8.0, radius_m=5000, time=(day, day + dt.timedelta(days=1)), result=True)
res.image          # a PIL image in the local UTM grid
res.grid           # its CRS, transform, width and height
res.provenance     # the scenes it was read from

eo.inventory(46.5, 8.0, radius_m=5000, time=(day, day + dt.timedelta(days=30)), modalities=["sentinel2_rgb"])
```

`inventory` lists the scenes a sensor has over an area and a window of days.

**Cache.** Catalogue answers, the pixels read from the archives and map tiles are cached on disk under `EODATA_CACHE`.
The GeoSeek backend sets it from `[fetcher] eodata_cache` in its config.

**Tests.** `python -m pytest` in this folder; none of them uses the network.
