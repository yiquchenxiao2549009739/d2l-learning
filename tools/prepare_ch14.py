"""检查第 14 章资源。仅显式指定 --download 时，才按分组补充缺失文件。"""
import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lessons/ch14"))
from lab import DATA, resource


D2L = ["https://d2l-data.s3.amazonaws.com/", "https://d2l-data.s3-accelerate.amazonaws.com/"]
WIKI = ["https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/",
        "https://cdn.jsdelivr.net/gh/pytorch/examples@main/word_language_model/data/wikitext-2/"]
GROUPS = {
    "ptb": {"ptb.zip": [s+"ptb.zip" for s in D2L]},
    "glove": {"glove.6B.50d.zip": [s+"glove.6B.50d.zip" for s in D2L]},
    "wiki": {"wiki."+k+".tokens": [s+k+".txt" for s in WIKI] for k in ("train", "valid")},
}


def fetch(name, urls):
    DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA) as folder:
        path = Path(folder)/name
        for url in urls:
            try:
                print("下载并校验", url, flush=True)
                with urlopen(url, timeout=90) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                resource(name, root=Path(folder))
            except (OSError, ValueError) as error:
                print(error)
                continue
            if not (DATA/name).exists():
                path.rename(DATA/name)
            return
    raise OSError(f"{name} 未能下载或校验，请查看 reports/ch14/verification.md。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["all", *GROUPS], default="all", nargs="?")
    parser.add_argument("--download", action="store_true", help="只获取缺少的文件")
    args = parser.parse_args()
    failures = []
    for group, files in GROUPS.items():
        if args.group not in ("all",group):
            continue
        for name, urls in files.items():
            try:
                if args.download and not (DATA/name).exists():
                    fetch(name, urls)
                print("通过", resource(name))
            except (OSError, ValueError) as error:
                failures.append(str(error))
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
