import sys

from scripts.individual_bird_test import run_fewshot
from scripts.integrated_test_pipeline import run_pipeline

usage = (
    "usage:\n"
    "  python main.py predict --input <image_or_folder> [--output-dir outputs/integrated_pipeline ...]\n"
    "  python main.py fewshot --anchor <anchor_image> --candidates <folder_or_images> [--output-dir outputs/individual_test ...]"
)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(usage)
        return

    cmd, rest = args[0].lower(), args[1:]
    if cmd == "predict":
        run_pipeline(rest)
    elif cmd == "fewshot":
        run_fewshot(rest)
    else:
        print(f"unknown command: {cmd}\n{usage}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
