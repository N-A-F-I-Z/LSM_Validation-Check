"""Downloads the big source files that are too large for GitHub (~1.7 GB).

    python data/download_large_files.py

Downloads
- Copernicus DEM GLO-30 tiles (AWS open data, no account needed)
- OpenStreetMap shapefiles for Bangladesh (Geofabrik) -> roads, waterways
- GADM 4.1 Bangladesh boundaries (district level)
- The Rabby & Li (2020) landslide inventory, only if it's missing (it's already
  included in data/raw/landslides/)

If any single download fails, the script tells you what to fetch by hand and
where to put it. Re-running skips files already present.
"""
import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import config as C  # noqa: E402

SOURCES = {
    "osm": ("https://download.geofabrik.de/asia/bangladesh/bangladesh-latest-free.shp.zip",
            C.RAW / "osm" / "bangladesh-latest-free.shp.zip"),
    "gadm": ("https://geodata.ucdavis.edu/gadm/gadm4.1/gpkg/gadm41_BGD.gpkg",
             C.RAW / "boundaries" / "gadm41_BGD.gpkg"),
    "landslides": ("https://www.mdpi.com/2306-5729/5/1/4/s1",
                   C.RAW / "landslides" / "rabby_li_2020_supplementary"),
}


def fetch(url: str, dest: Path, chunk=1 << 20) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {dest.name}")
        return True
    try:
        with requests.get(url, stream=True, timeout=120,
                          headers={"User-Agent": "lsm-validation-cht/0.1 (research)"}) as r:
            if r.status_code != 200:
                print(f"  FAILED {r.status_code}: {url}")
                return False
            tmp = dest.with_suffix(dest.suffix + ".part")
            total = int(r.headers.get("content-length", 0))
            got, t0, last = 0, time.time(), 0.0
            with open(tmp, "wb") as f:
                for b in r.iter_content(chunk):
                    f.write(b)
                    got += len(b)
                    now = time.time()
                    if now - last > 1:  # progress line, refreshed once a second
                        last = now
                        speed = got / max(now - t0, 1e-6)
                        if total:
                            pct = got / total
                            bar = "#" * int(30 * pct) + "." * (30 - int(30 * pct))
                            left = (total - got) / max(speed, 1)
                            print(f"\r  [{bar}] {got / 1e6:6.0f}/{total / 1e6:.0f} MB  "
                                  f"{speed / 1e6:4.1f} MB/s  ~{int(left // 60)}m{int(left % 60):02d}s left",
                                  end="", flush=True)
                        else:
                            print(f"\r  {got / 1e6:6.0f} MB  {speed / 1e6:4.1f} MB/s", end="", flush=True)
            print()
            tmp.replace(dest)
        print(f"  got {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    except requests.RequestException as e:
        print(f"  FAILED {e.__class__.__name__}: {url}")
        return False


def dem_tiles():
    lon0, lat0, lon1, lat1 = C.BBOX_LONLAT
    import math
    for lat in range(math.floor(lat0), math.floor(lat1) + 1):
        for lon in range(math.floor(lon0), math.floor(lon1) + 1):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            yield (f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif",
                   C.RAW / "dem" / f"{name}.tif")


def unpack_landslides(path: Path):
    """The MDPI link serves a file whose type we only learn on download."""
    head = path.read_bytes()[:4]
    if head.startswith(b"PK"):
        with zipfile.ZipFile(path) as z:
            z.extractall(path.parent)
        print(f"  unzipped landslide file into {path.parent}")
    else:
        print(f"  landslide file is not a zip (first bytes {head!r}); "
              "rename it with the right extension if loading fails")


def main():
    failed = []
    print("DEM tiles (ocean tiles do not exist; a 404 there is fine):")
    for url, dest in dem_tiles():
        fetch(url, dest)
    for key, (url, dest) in SOURCES.items():
        print(f"{key}:")
        if key == "landslides" and any(C.RAW.joinpath("landslides").rglob("*.shp")):
            print("  inventory already included, skipping")
            continue
        if not fetch(url, dest):
            failed.append((key, url, dest))
        elif key == "landslides":
            unpack_landslides(dest)
    osm_zip = SOURCES["osm"][1]
    if osm_zip.exists():
        with zipfile.ZipFile(osm_zip) as z:
            for n in z.namelist():
                if n.startswith(("gis_osm_roads_free_1", "gis_osm_waterways_free_1")):
                    z.extract(n, osm_zip.parent)
        print("  extracted roads and waterways")

    if failed:
        print("\nDownload these by hand and save them at the path shown:")
        for key, url, dest in failed:
            print(f"- {key}: {url}\n    -> {dest}")
        print("For the landslide inventory: open https://www.mdpi.com/2306-5729/5/1/4, "
              "find 'Supplementary Materials', download it and put the unzipped files in "
              f"{C.RAW / 'landslides'}")
    else:
        print("\nAll downloads done. Next: python scripts/01_build_terrain_features.py")


if __name__ == "__main__":
    main()
