# Data

## What's already here

- `raw/landslides/`: the Rabby & Li (2020) landslide inventory for the
  Chittagong Hill Tracts (730 mapped landslides, 2001–2017). It's open data
  under CC BY, so it's included as-is.
- `processed/points_random.csv`, `points_buffered.csv`, `points_slope_matched.csv`
 : the actual points the case study uses. Landslide cells are `label = 1`,
  non-landslide cells are `label = 0`, drawn three different ways (fully
  random, at least 500 m from any landslide, or matched on slope).
  Coordinates are UTM zone 46N (EPSG:32646), and each row already has the
  seven predictor values.
- `processed/candidates.npz`: random cells across the whole study area,
  used as "the rest of the map" when the scripts need it.

That's enough to run every analysis script without downloading anything.

## What's not here (and why)

The raw source layers are about 1.7 GB together, and GitHub won't take files
over 100 MB. The GADM boundaries also can't be redistributed under their
licence. So these are left out:

    raw/dem/          Copernicus GLO-30 elevation tiles (~250 MB)
    raw/osm/          OpenStreetMap roads and waterways (~1.3 GB zipped)
    raw/boundaries/   GADM 4.1 Bangladesh (~190 MB)
    processed/        features.tif (~855 MB) and domain.gpkg, built from the above

**P.S.** You only need these if you want to rebuild the point files from
scratch. In that case run:

```
python data/download_large_files.py
python scripts/01_build_terrain_features.py
python scripts/02_make_point_dataset.py
```

The download is big, so give it time (there's a progress bar). If one of the
downloads fails, the script tells you the link and where to put the file by
hand. Heads up: rebuilding will overwrite the point files above. OpenStreetMap
gets edited all the time, so the road and river distances (and your
numbers) may shift a little from mine.

## Credits

- Landslide inventory: Rabby, Y. W., & Li, Y. (2020). Landslide inventory
  (2001–2017) of Chittagong Hilly Areas, Bangladesh. *Data*, 5(1), 4. CC BY.
- Elevation: Copernicus DEM GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence
  and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
- Roads and waterways: © OpenStreetMap contributors, available under the
  Open Database License (ODbL), via Geofabrik.
- District boundaries: GADM 4.1, used only to cut out the study area.
