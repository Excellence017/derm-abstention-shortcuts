"""Build data/ from the public sources.

  python -m trapsel.prepare --download        fetch HAM10000 (Harvard Dataverse, ~2.7 GB) and the artifact labels
  python -m trapsel.prepare --ham-zips p1.zip p2.zip --ham-meta HAM10000_metadata.csv --labels isic_inferred_wocarcinoma.csv
                                              use files you downloaded yourself

Result (or point DERM_DATA to an existing copy):
  data/ham10000/meta.csv           HAM10000 metadata (lesion_id, image_id, dx, ...)
  data/ham10000/cache256/*.jpg     images resized so the shorter side is 256 px (JPEG q95)
  data/bissoto/inferred.csv        inferred artifact labels of Bissoto et al. (2022)
"""
import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

from .data import DATA

# HAM10000, doi:10.7910/DVN/DBW86T (CC BY-NC 4.0): image parts 1 and 2 and the metadata file
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
HAM_FILES = {"images_part_1.zip": "3172585", "images_part_2.zip": "3172584", "HAM10000_metadata.csv": "4338392"}
LABELS_URL = ("https://raw.githubusercontent.com/alceubissoto/artifact-generalization-skin/main/"
              "isic_inferred_wocarcinoma.csv")


def fetch(url, dst):
    if dst.exists():
        return dst
    print("downloading", url)
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--ham-zips", nargs="+", type=Path)
    ap.add_argument("--ham-meta", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--limit", type=int, help="convert only this many images (quick check)")
    a = ap.parse_args()
    raw = DATA / "raw"; raw.mkdir(parents=True, exist_ok=True)
    if a.download:
        files = {k: fetch(DATAVERSE + v, raw / k) for k, v in HAM_FILES.items()}
        a.ham_zips = [files["images_part_1.zip"], files["images_part_2.zip"]]
        a.ham_meta = files["HAM10000_metadata.csv"]
        a.labels = fetch(LABELS_URL, raw / "isic_inferred_wocarcinoma.csv")
    if not (a.ham_zips and a.ham_meta and a.labels):
        ap.error("give --download, or all of --ham-zips, --ham-meta and --labels")

    out = DATA / "ham10000/cache256"; out.mkdir(parents=True, exist_ok=True)
    n = 0
    for zp in a.ham_zips:
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.lower().endswith(".jpg") or (a.limit and n >= a.limit):
                    continue
                dst = out / Path(name).name
                if not dst.exists():
                    im = Image.open(io.BytesIO(z.read(name))).convert("RGB")
                    s = 256 / min(im.size)
                    im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC).save(dst, quality=95)
                n += 1
    shutil.copyfile(a.ham_meta, DATA / "ham10000/meta.csv")
    (DATA / "bissoto").mkdir(exist_ok=True)
    shutil.copyfile(a.labels, DATA / "bissoto/inferred.csv")
    print(f"{n} images -> {out}; metadata and labels copied to {DATA}")


if __name__ == "__main__":
    main()
