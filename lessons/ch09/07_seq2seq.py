"""9.7 训练英法 seq2seq 并比较掩码、反馈方式与循环单元。"""
from collections import Counter
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torch.nn import functional as F

from lessons.ch09.chapter_cli import run
from lessons.ch09.recurrent_lab import ROOT
from lessons.ch09.translation_data import EOS, PROMPTS, SHA1, STEPS, encode, load_corpus, tokenize
from lessons.ch09.translation_model import (Config, Seq2Seq, decoded, feedback_logits,
                                             greedy, sequence_loss, teacher_inputs)


CHECKPOINT = ROOT / 'artifacts/ch09/9_7_gru.pt'
UPDATES = 320
BATCH = 64


def config_for(corpus, **kwargs):
    return Config(*(len(vocab) for vocab in corpus.vocabs), **kwargs)


def train(corpus, config, *, updates=UPDATES, mask=True, feedback=False, lr=.008, track=True,
          model_factory=Seq2Seq):
    torch.manual_seed(9701)
    model = model_factory(config)
    fold = corpus.folds[0]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, foreach=False)
    generator = torch.Generator().manual_seed(9702)
    history = []
    losses, tokens = 0., 0
    train_seconds = 0.
    for step in range(1, updates+1):
        model.train()
        start = perf_counter()
        idx = torch.randint(len(fold.source), (BATCH,), generator=generator)
        x, xl, y, yl = fold.source[idx], fold.lengths[idx], fold.target[idx], fold.target_lengths[idx]
        optimizer.zero_grad(set_to_none=True)
        logits = (feedback_logits(model, x, xl, y.shape[1]) if feedback
                  else model(x, xl, teacher_inputs(y)))
        total, count = sequence_loss(logits, y, yl, mask)
        (total/count).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses += float(total.detach())
        tokens += int(count)
        train_seconds += perf_counter() - start
        if track and (step == 1 or step % 80 == 0 or step == updates):
            history.append(dict(step=step, train_token_ce=losses/tokens,
                                objective_positions=tokens, validation=teacher_score(model, corpus.folds[1])))
            losses, tokens = 0., 0
    return model.eval(), history, train_seconds


@torch.inference_mode()
def teacher_score(model, fold):
    model.eval()
    total, count = 0., 0
    for start in range(0, len(fold.target), BATCH):
        s = slice(start, start+BATCH)
        logits = model(fold.source[s], fold.lengths[s], teacher_inputs(fold.target[s]))
        subtotal, n = sequence_loss(logits, fold.target[s], fold.target_lengths[s])
        total += float(subtotal)
        count += int(n)
    ce = total / count
    return dict(tokens=count, ce=ce, perplexity=math.exp(ce))


def ngrams(tokens, n):
    return Counter(tuple(tokens[j:j+n]) for j in range(len(tokens)-n+1))


def sentence_bleu(words, reference, k=2):
    if not words or len(words) < k:
        return 0.
    score = math.exp(min(0., 1-len(reference)/len(words)))
    for n in range(1, k+1):
        hits = sum((ngrams(words,n) & ngrams(reference,n)).values())
        score *= (hits/(len(words)-n+1)) ** (0.5**n)
    return score


def generation_metrics(results, references, vocab):
    if len(results) != len(references) or not results:
        raise ValueError('预测和参考条数须相同且大于零')
    predictions = [decoded(row, vocab) for row in results]
    count = len(results)
    return dict(rows=count, mean_sentence_bleu2=sum(sentence_bleu(p, r) for p,r in zip(predictions,references))/count,
                exact_match=sum(tuple(p)==tuple(r) for p,r in zip(predictions,references))/count,
                eos_rate=sum(EOS in row for row in results)/count)


@torch.inference_mode()
def evaluate_generation(model, corpus, split, limit=None):
    fold = corpus.folds[split]
    n = min(len(fold.source),limit) if limit is not None else len(fold.source)
    outputs = []
    for i in range(0,n,BATCH):
        s = slice(i,min(i+BATCH,n))
        outputs.extend(greedy(model, fold.source[s], fold.lengths[s], STEPS).tolist())
    refs = [target for _,target in corpus.rows[split][:n]]
    return generation_metrics(outputs, refs, corpus.vocabs[1])


def masked_loss_probe():
    logits = torch.tensor([[[1.,.5,-.5],[.1,-.4,.8],[2.,.3,-2.]],
                           [[-.7,.8,1.1],[.5,.4,-.2],[-1.,2.,.2]]], dtype=torch.float64)
    y = torch.tensor([[0,2,1],[2,1,1]])
    valid = torch.tensor([2,1])
    keep = torch.arange(3)[None] < valid[:,None]
    total, n = sequence_loss(logits,y,valid)
    separate = F.cross_entropy(logits[keep],y[keep],reduction='sum')
    torch.testing.assert_close(total,separate)
    g_logits = logits.clone().requires_grad_()
    (sequence_loss(g_logits,y,valid)[0]/n).backward()
    assert not bool(g_logits.grad[~keep].any())
    all_total, all_n = sequence_loss(logits,y,valid,False)
    return dict(masked_tokens=int(n), unmasked_positions=int(all_n),
                masked_ce=float(total/n), unmasked_ce=float(all_total/all_n), pad_gradient=0.)


def signature(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode('utf8'))
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(model, corpus):
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CHECKPOINT.parent, suffix='.tmp', delete=False) as file:
        pending = Path(file.name)
        try:
            torch.save(dict(config=asdict(model.config), weights=model.state_dict(), corpus_sha1=SHA1,
                            vocabularies=[v.idx_to_token for v in corpus.vocabs], updates=UPDATES), file)
            file.close()
            pending.replace(CHECKPOINT)
        finally:
            file.close()
            pending.unlink(missing_ok=True)


def frozen_gru(corpus, quick=False):
    config = config_for(corpus)
    if not quick and CHECKPOINT.is_file():
        checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        if (checkpoint['config'] != asdict(config) or checkpoint['corpus_sha1'] != SHA1
                or checkpoint['updates'] != UPDATES
                or checkpoint['vocabularies'] != [v.idx_to_token for v in corpus.vocabs]):
            raise ValueError('当前检查点与实验不匹配，请先运行 9.7 的 --record')
        model = Seq2Seq(config)
        model.load_state_dict(checkpoint['weights'])
        return model.eval(), 'checkpoint'
    model, _, _ = train(corpus,config, updates=8 if quick else UPDATES, track=False)
    return model, 'trained'


@torch.inference_mode()
def examples(model, vocabs):
    rows = []
    for prompt, reference in PROMPTS:
        ids, valid = encode(tokenize(prompt),vocabs[0])
        result = greedy(model,torch.tensor([ids]),torch.tensor([valid]),STEPS)[0].tolist()
        words = decoded(result,vocabs[1])
        rows.append(dict(prompt=prompt, prediction=' '.join(words), ended=EOS in result,
                         demonstration_reference=reference, bleu2=sentence_bleu(words,tokenize(reference))))
    return rows


def experiment(args):
    corpus = load_corpus(args.download)
    cfg = config_for(corpus)
    width = config_for(corpus,encoder_hidden=96,decoder_hidden=96)
    lstm = config_for(corpus,encoder_cell='lstm',decoder_cell='lstm')
    cases = [('gru',cfg,True,False,.008), ('no_mask',cfg,False,False,.008),
             ('feedback',cfg,True,True,.008), ('lstm',lstm,True,False,.008),
             ('wide_gru',width,True,False,.008)]
    rows = {}
    updates = 8 if args.quick else UPDATES
    for key,config,mask,feedback,lr in cases:
        model, history, seconds = train(corpus,config,updates=updates,mask=mask,feedback=feedback,lr=lr)
        row = dict(config=asdict(config), parameters=sum(p.numel() for p in model.parameters()),
                   history=history, updates=updates, learning_rate=lr, mask=mask,
                   feedback=feedback, training_seconds=seconds,
                   generated_validation=evaluate_generation(model,corpus,1,128))
        if key == 'gru':
            row['teacher_test'] = teacher_score(model,corpus.folds[2])
            row['generated_test'] = evaluate_generation(model,corpus,2)
            row['examples'] = examples(model,corpus.vocabs)
            row['weight_sha256'] = signature(model)
            if args.record:
                save_checkpoint(model,corpus)
        rows[key] = row
    return dict(summary={key: {'验证 PPL': row['history'][-1]['validation']['perplexity'],
                               '验证平均句级 BLEU-2': row['generated_validation']['mean_sentence_bleu2']}
                         for key,row in rows.items()}, batch_size=BATCH, measured_validation_sources=128,
                training_draws=BATCH*updates, steps=STEPS, masked_loss_probe=masked_loss_probe(), models=rows)


if __name__ == '__main__':
    run('9.7', experiment, '序列到序列学习', uses_corpus=True)
