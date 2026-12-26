import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard_visualizations import export_publication_figures


def main():
    parser = argparse.ArgumentParser(
        description="Export dashboard figures as 600-DPI PNG and vector PDF/SVG."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "publication_figures",
        help="Directory for the exported figures.",
    )
    args = parser.parse_args()
    output_dir = export_publication_figures(ROOT, args.output_dir)
    print(f"Publication figures written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
