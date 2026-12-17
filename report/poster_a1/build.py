"""Print the A1 poster (report/poster_a1/index.html) to a PDF with headless Microsoft Edge or Chrome.

Usage, from the repository root:
    python report/poster_a1/build.py [--png]

Writes poster_a1.pdf next to this script; --png also writes a full-page preview image there.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE
CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]


def browser() -> str:
    for c in CANDIDATES:
        p = shutil.which(c) or (c if Path(c).is_file() else None)
        if p:
            return p
    raise SystemExit("No Edge or Chrome executable found.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true", help="also write a full-page PNG preview")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    url = (HERE / "index.html").as_uri() + "?static"  # ?static: the LMC-Synth drawing is painted finished
    base = [browser(), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
            "--virtual-time-budget=6000"]
    pdf = OUT / "poster_a1.pdf"
    subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", url], check=True,
                   stderr=subprocess.DEVNULL)
    print(f"PDF: {pdf}")
    if args.png:
        png = OUT / "poster_a1_preview.png"
        subprocess.run(base + ["--window-size=2245,3179", f"--screenshot={png}", url], check=True,
                       stderr=subprocess.DEVNULL)
        print(f"PNG: {png}")


if __name__ == "__main__":
    main()
