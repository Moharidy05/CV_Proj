import argparse
import csv
import sys
from pathlib import Path

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.integrated_test_pipeline import run_pipeline
from src.data.config import image_exts


def has_images(path):
    if path.is_file():
        return path.suffix.lower() in image_exts
    return any(p.is_file() and p.suffix.lower() in image_exts for p in path.iterdir())


def resolve_input(raw_path):
    p = Path(raw_path)
    if p.is_absolute():
        return p
    for base in (Path.cwd(), script_dir, project_root):
        cand = base / p
        if cand.exists():
            return cand.resolve()
    return (Path.cwd() / p).resolve()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=None)
    p.add_argument("--output-dir", default=str(script_dir / "custom_test"))
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    args = p.parse_args(argv)

    if args.input:
        inp = resolve_input(args.input)
        if not inp.exists():
            print(f"input not found: {inp}", file=sys.stderr)
            sys.exit(1)
        if not has_images(inp):
            print(f"no supported images found in {inp}", file=sys.stderr)
            sys.exit(1)
    else:
        inp = script_dir / "test_images"
        if not inp.exists():
            inp.mkdir(parents=True, exist_ok=True)
            print(f"created {inp} — drop images ({', '.join(sorted(image_exts))}) there and rerun test.py")
            return
        if not has_images(inp):
            print(f"no images found in {inp} — drop images ({', '.join(sorted(image_exts))}) there and rerun test.py")
            return

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()

    pipe_args = ["--input", str(inp), "--output-dir", str(out_dir)]
    if args.device:
        pipe_args += ["--device", args.device]

    gal_dir = project_root / "outputs" / "integrated_pipeline" / "galleries"
    gal_da = gal_dir / "part_d_a_gallery.pth"
    gal_db = gal_dir / "part_d_b_gallery.pth"
    if gal_da.is_file():
        pipe_args += ["--gallery-da", str(gal_da)]
    if gal_db.is_file():
        pipe_args += ["--gallery-db", str(gal_db)]

    rows = run_pipeline(pipe_args)
    save_predictions_csv(rows, out_dir / "predictions.csv")


def save_predictions_csv(rows, csv_path):
    cols = [
        "image_name",
        "animal_type",
        "animal_confidence",
        "breed_or_species",
        "breed_or_species_confidence",
    ]
    out_rows = []
    for r in rows:
        if r["parent_class"] == "bird":
            sims = [v for v in (r.get("bird_cropped_sim"), r.get("bird_segmented_sim")) if v is not None]
            sub_conf = max(sims) if sims else ""
        else:
            sub_conf = r.get("pet_confidence", "")
        out_rows.append({
            "image_name": r["image_name"],
            "animal_type": r["parent_class"],
            "animal_confidence": r["parent_confidence"],
            "breed_or_species": r["subclass"],
            "breed_or_species_confidence": sub_conf,
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)

    print()
    print(f"{'image':<28} {'type':<6} {'conf':>7}  {'breed / species':<28} {'conf':>7}")
    for r in out_rows:
        sub_c = r["breed_or_species_confidence"]
        sub_str = f"{float(sub_c):>7.4f}" if sub_c != "" else f"{'n/a':>7}"
        print(
            f"{str(r['image_name']):<28} {r['animal_type']:<6} {r['animal_confidence']:>7.4f}  "
            f"{str(r['breed_or_species']):<28} {sub_str}"
        )
    print(f"saved predictions -> {csv_path}")


if __name__ == "__main__":
    main()
