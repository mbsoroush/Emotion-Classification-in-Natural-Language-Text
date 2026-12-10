"""Download fine-tuned models from the Hugging Face Hub into the models folder.

    python scripts/download_models.py --fabert <user>/<repo> --tooka-large <user>/<repo> --dest models

The repositories are the ones you uploaded the files of `artifacts/models/<name>` to.
"""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fabert", help="Hub repository of the fine-tuned FaBERT model")
    parser.add_argument("--tooka-large", help="Hub repository of the fine-tuned TookaBERT-Large model")
    parser.add_argument("--dest", default="models")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    for name, repo in (("fabert", args.fabert), ("tooka_large", args.tooka_large)):
        if repo:
            target = Path(args.dest) / name
            snapshot_download(repo_id=repo, local_dir=str(target))
            print(f"{repo} -> {target}")


if __name__ == "__main__":
    main()
