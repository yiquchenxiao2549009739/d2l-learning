"""9.5 英法语料的分词、训练词表、长度、填充与加载。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import DataLoader, TensorDataset

from lessons.ch09.chapter_cli import run
from lessons.ch09.translation_data import (PAD, EOS, SCAN, SHA1, encode, load_corpus,
                                            tokenize, vocabularies)


def report_fold(fold):
    return dict(rows=len(fold.source), source_width=fold.source.shape[1],
                target_width=fold.target.shape[1],
                source_length_bins=torch.bincount(fold.lengths, minlength=11).tolist(),
                target_length_bins=torch.bincount(fold.target_lengths, minlength=11).tolist(),
                source_unk_rate=float((fold.source == 0).sum()/fold.lengths.sum()),
                target_unk_rate=float((fold.target == 0).sum()/fold.target_lengths.sum()),
                source_pad=int((fold.source == PAD).sum()), target_pad=int((fold.target == PAD).sum()))


def experiment(args):
    corpus = load_corpus(args.download)
    train = corpus.rows[0]
    sizes = [128, 512, 2048, len(train)]
    sweep = []
    for n in sizes:
        for frequency in (1, 2):
            vs, vt = vocabularies(train[:n], frequency)
            sweep.append(dict(examples=n, min_frequency=frequency, source_vocab=len(vs), target_vocab=len(vt)))
    sources = [set(source for source, _ in rows) for rows in corpus.rows]
    assert all(not sources[i].intersection(sources[j]) for i, j in [(0,1), (0,2), (1,2)])
    fold = corpus.folds[0]
    loader = DataLoader(TensorDataset(fold.source, fold.lengths, fold.target, fold.target_lengths),
                        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(9502))
    x, xl, y, yl = next(iter(loader))
    assert bool((x[torch.arange(len(x)),xl-1] == EOS).all())
    assert bool((y[torch.arange(len(y)),yl-1] == EOS).all())
    for values, lengths in [(x,xl), (y,yl)]:
        valid = torch.arange(values.shape[1])[None] < lengths[:,None]
        assert torch.equal(values != PAD, valid)
    demo = tokenize("J’aime\u202fles chats!")
    trunc, kept = encode(demo, corpus.vocabs[1], 3)
    return dict(summary={'句对': [len(rows) for rows in corpus.rows],
                         '训练词表大小': [len(v) for v in corpus.vocabs],
                         '首批形状': list(x.shape)},
                archive_sha1=SHA1, scanned=SCAN, sweep=sweep,
                folds={name: report_fold(f) for name,f in zip(('train','validation','test'),corpus.folds)},
                first_batch=[list(t.shape) for t in (x,xl,y,yl)], disjoint_sources=True,
                tokenization=demo, example_truncated_tokens=corpus.vocabs[1].to_tokens(trunc),
                example_valid_length=kept)


if __name__ == '__main__':
    run('9.5', experiment, '机器翻译与数据集', uses_corpus=True)
