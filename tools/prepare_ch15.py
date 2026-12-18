"""本章资源准备。默认只核验，用 --build 从本地原文件生成小样本，--download 才联网。"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ch15"
D2L = "https://d2l-data.s3.amazonaws.com/"
HF = ("https://huggingface.co/datasets/stanfordnlp/snli/resolve/"
      "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text/")
SOURCES = {
    "imdb": [("aclImdb_v1.tar.gz", "01ada507287d82875905620988597833ad4e0903",
              [D2L+"aclImdb_v1.tar.gz", "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"])],
    "snli": [("train.parquet", "ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620",
              [HF+"train-00000-of-00001.parquet"]),
             ("validation.parquet", "00f5ed8deaed007fef3022f0215b287efbab815b1bb31ac3f3ff4f4129d41ffe",
              [HF+"validation-00000-of-00001.parquet"])],
    "bert": [("bert.small.torch.zip", "c72329e68a732bef0452e4b96a1c341c8910f81f",
              [D2L+"bert.small.torch.zip","https://d2l-data.s3-accelerate.amazonaws.com/bert.small.torch.zip"])],
    "glove": [("glove.6B.50d.zip", "0b8703943ccdb6eb788e6f091b8946e82231bc4d",
               [D2L+"glove.6B.50d.zip","https://d2l-data.s3-accelerate.amazonaws.com/glove.6B.50d.zip"])],
}


def verify(path, digest):
    h = hashlib.new("sha1" if len(digest)==40 else "sha256")
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"请核对 {path.name} 的版本与来源")


def obtain(path, digest, urls):
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        partial = Path(temp)/path.name
        for url in urls:
            try:
                print("获取", path.name, flush=True)
                with urlopen(url, timeout=90) as src, partial.open("wb") as out:
                    shutil.copyfileobj(src, out)
                verify(partial, digest)
            except (OSError, ValueError) as e:
                print(e)
                continue
            if not path.exists():
                partial.rename(path)
            return
    raise OSError(f"未能取得 {path.name}，见 reports/ch15/verification.md")


def clean(text):
    return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", re.sub(r"<br\s*/?>"," ",text.lower())))


def key(text):
    return hashlib.sha256(text.encode("utf8")).digest()


def imdb():
    # 逐项读压缩包，只取官方 train 中的有标签影评，避免落地解压。
    records = defaultdict(dict)
    with tarfile.open(DATA/"aclImdb_v1.tar.gz", "r|gz") as archive:
        for f in archive:
            hit = re.fullmatch(r"aclImdb/train/(neg|pos)/[0-9]+_[0-9]+\.txt", f.name)
            if not hit or not f.isfile():
                continue
            text = clean(archive.extractfile(f).read().decode("utf8"))
            if len(text.split()) >= 5:
                records[int(hit[1]=="pos")][key(text)] = text
    common = set(records[0]) & set(records[1])
    train, valid = [], []
    for label in (0,1):
        keys = sorted(set(records[label])-common)
        assert len(keys) >= 2000
        for i, k in enumerate(keys[:2000]):
            (train if i < 1600 else valid).append([records[label][k],label])
    assert len({x for x,_ in train+valid}) == 4000
    return dict(train=train, valid=valid)


def snli():
    # 只在生成 JSON 时需要 pyarrow。演示程序只读 JSON。
    import pyarrow.parquet as pq
    names = ["entailment","contradiction","neutral"]
    def sample(split, each):
        f = pq.ParquetFile(DATA/(split+".parquet"))
        metadata = json.loads(f.schema_arrow.metadata[b"huggingface"])
        source = metadata["info"]["features"]["label"]["names"]
        assert set(source)==set(names)
        buckets = [[],[],[]]
        seen = set()
        for batch in f.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if row["label"] < 0:
                    continue
                y = names.index(source[row["label"]])
                if len(buckets[y]) == each:
                    continue
                a,b = clean(row["premise"]),clean(row["hypothesis"])
                if not a or not b or (a,b) in seen:
                    continue
                seen.add((a,b))
                buckets[y].append([a,b,y])
            if all(len(x)==each for x in buckets):
                break
        assert all(len(x)==each for x in buckets)
        return [row for bucket in buckets for row in bucket]
    train, valid = sample("train",3200), sample("validation",300)
    assert not ({x[:2] for x in map(tuple,train)} & {x[:2] for x in map(tuple,valid)})
    return dict(train=train, valid=valid)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", nargs="?", default="all", choices=["all", *SOURCES])
    p.add_argument("--download", action="store_true", help="补充缺少的源文件")
    p.add_argument("--build", action="store_true", help="从语料生成教学子集")
    args = p.parse_args()
    for group, items in SOURCES.items():
        if args.group not in (group,"all"):
            continue
        for name, digest, urls in items:
            path = (ROOT/"data/ch14" if group=="glove" else DATA)/name
            if not path.exists() and args.download:
                obtain(path, digest, urls)
            verify(path, digest)
            print("源文件通过校验", name, flush=True)
        if args.build and group in ("imdb","snli"):
            result = imdb() if group=="imdb" else snli()
            path = DATA/(group+".json")
            data = json.dumps(result,ensure_ascii=False,separators=(",",":")).encode("utf8")
            if path.exists() and path.read_bytes()!=data:
                raise ValueError(f"{path} 已有其他内容，请核实。")
            if not path.exists():
                path.write_bytes(data)
            print(path.name, len(result["train"]), len(result["valid"]), hashlib.sha256(data).hexdigest())


if __name__=="__main__":
    main()
