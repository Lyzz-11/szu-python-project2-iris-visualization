"""Check that the expected Project 2 artifacts exist and are non-empty.

This is a submission sanity check, not a model test.  Run it from the
project root after ``main.py`` and ``extension.py``.
"""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXPECTED = [
    "logistic_regions.png",
    "logistic_probabilities.png",
    "forest_regions.png",
    "forest_probabilities.png",
    "boundary_3d.png",
    "probability_3d.png",
    "learning_replay.png",
    "learning_accuracy.png",
]


def main():
    missing = []
    for name in EXPECTED:
        path = OUT / name
        if not path.exists() or path.stat().st_size == 0:
            missing.append(name)
            continue
        with Image.open(path) as image:
            width, height = image.size
        print(f"OK  {name:28s} {width:4d} x {height:4d}")

    report = ROOT / "Project2_Report_李云舟.pdf"
    if not report.exists() or report.stat().st_size == 0:
        missing.append("Project2_Report_李云舟.pdf")
    else:
        print(f"OK  {report.name:28s} {report.stat().st_size // 1024} KB")

    if missing:
        print("\nMISSING / EMPTY:")
        for name in missing:
            print("  -", name)
        raise SystemExit(1)
    print("\nAll expected artifacts are present.")


if __name__ == "__main__":
    main()
