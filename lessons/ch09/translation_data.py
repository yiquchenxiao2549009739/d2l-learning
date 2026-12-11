"""英法翻译的教材数据、源句分组切分和词元批次。"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
import unicodedata
from urllib.request import urlopen
import zipfile

import torch

from lessons.ch09.recurrent_lab import ROOT, preprocess


ARCHIVE = ROOT / 'data/fra-eng.zip'
SHA1 = '94646ad1522d915e7b0f9296181140edcf86a4f5'
URLS = ('https://d2l-data.s3-accelerate.amazonaws.com/fra-eng.zip',
        'https://d2l-data.s3.amazonaws.com/fra-eng.zip')
RESERVED = ('<pad>', '<bos>', '<eos>')
UNK, PAD, BOS, EOS = range(4)
STEPS = 10
TRAIN, VALIDATION, TEST = 8192, 512, 512
SCAN = 30000
TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*|[^\w\s]", re.UNICODE)


def checked_archive(download=False):
    if not ARCHIVE.is_file():
        if not download:
            raise FileNotFoundError('缺少 data/fra-eng.zip，请加 --download 下载并校验教材语料')
        last_error = None
        for url in URLS:
            try:
                with urlopen(url, timeout=20) as stream:
                    payload = stream.read(10_000_001)
                break
            except OSError as exc:
                last_error = exc
        else:
            raise OSError('教材的两个存储地址均不可用') from last_error
        if hashlib.sha1(payload).hexdigest() != SHA1:
            raise ValueError('下载文件校验失败')
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=ARCHIVE.parent, suffix='.tmp', delete=False) as file:
            pending = Path(file.name)
            try:
                file.write(payload)
                file.close()
                pending.replace(ARCHIVE)
            finally:
                file.close()
                pending.unlink(missing_ok=True)
    payload = ARCHIVE.read_bytes()
    if hashlib.sha1(payload).hexdigest() != SHA1:
        raise ValueError('本地 data/fra-eng.zip 与教材 SHA-1 不符')
    return payload


def tokenize(text):
    text = unicodedata.normalize('NFKC', text).replace('’', "'")
    return TOKEN.findall(text.lower())


def split_bucket(source):
    joined = ' '.join(source).encode('utf8')
    bucket = int.from_bytes(hashlib.blake2b(joined, digest_size=8).digest(), 'big') % 20
    return 0 if bucket < 16 else (1 if bucket < 18 else 2)


@lru_cache(maxsize=2)
def pairs(download=False):
    with zipfile.ZipFile(io.BytesIO(checked_archive(download))) as archive:
        raw = archive.read('fra-eng/fra.txt').decode('utf-8-sig')
    unique = {}
    for line in raw.splitlines()[:SCAN]:
        fields = line.split('\t')
        if len(fields) < 2:
            continue
        source, target = map(tokenize, fields[:2])
        if 0 < len(source) < STEPS and 0 < len(target) < STEPS:
            unique[tuple(source), tuple(target)] = None
    shuffled = list(unique)
    random.Random(9501).shuffle(shuffled)
    grouped = [[], [], []]
    for pair in shuffled:
        grouped[split_bucket(pair[0])].append(pair)
    result = tuple(rows[:count] for rows, count in zip(grouped, (TRAIN, VALIDATION, TEST)))
    if tuple(map(len, result)) != (TRAIN, VALIDATION, TEST):
        raise ValueError('符合长度限制和分组条件的语料不足')
    return result


def vocabularies(train, min_freq=2):
    src, tgt = zip(*train)
    return tuple(preprocess.Vocab(rows, min_freq=min_freq, reserved=RESERVED) for rows in (src, tgt))


def encode(tokens, vocab, width=STEPS):
    if width < 1:
        raise ValueError('批次宽度至少为 1，给 EOS 留一格')
    ids = vocab[tokens[:width-1]] + [EOS]
    valid = len(ids)
    return ids + [PAD]*(width-valid), valid


@dataclass
class Fold:
    source: torch.Tensor
    lengths: torch.Tensor
    target: torch.Tensor
    target_lengths: torch.Tensor


def encode_fold(rows, source_vocab, target_vocab):
    src, sl = zip(*(encode(seq, source_vocab) for seq, _ in rows))
    tgt, tl = zip(*(encode(seq, target_vocab) for _, seq in rows))
    return Fold(torch.tensor(src), torch.tensor(sl), torch.tensor(tgt), torch.tensor(tl))


@dataclass
class Corpus:
    rows: tuple
    vocabs: tuple
    folds: tuple


def load_corpus(download=False):
    rows = pairs(download)
    vocabs = vocabularies(rows[0])
    return Corpus(rows, vocabs, tuple(encode_fold(fold, *vocabs) for fold in rows))


PROMPTS = [
    ('it is very cold .', 'il fait très froid .'),
    ('come with me !', 'viens avec moi !'),
    ('he is at home .', 'il est à la maison .'),
    ('you are right .', 'tu as raison .'),
]
