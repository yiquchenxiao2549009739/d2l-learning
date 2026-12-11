"""9.8 比较贪心、穷举和束搜索，并复用 9.7 的冻结翻译模型。"""
from dataclasses import dataclass
from importlib import import_module
import math
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.nn import functional as F

from lessons.ch09.chapter_cli import run
from lessons.ch09.translation_data import BOS, EOS, PAD, PROMPTS, STEPS, encode, load_corpus, tokenize
from lessons.ch09.translation_model import decoded, greedy

seq = import_module('lessons.ch09.07_seq2seq')


@dataclass(frozen=True)
class Hypothesis:
    tokens: tuple
    log_prob: float
    state: object


def rank(item, alpha):
    return item.log_prob / max(1, len(item.tokens))**alpha


def beam_search(step, start_state, *, bos, eos, width, max_steps, alpha=0.):
    """对候选做全局排序，终止序列占用束槽且无需再展开。"""
    if width < 1 or max_steps < 1 or alpha < 0:
        raise ValueError('束宽和最大长度须为正整数，长度指数须非负')
    beam = [Hypothesis((), 0., start_state)]
    expanded, trace = 0, []
    for _ in range(max_steps):
        candidates = []
        for item in beam:
            if item.tokens and item.tokens[-1] == eos:
                candidates.append(item)
                continue
            last = item.tokens[-1] if item.tokens else bos
            choices, carry = step(last,item.state,width)
            expanded += 1
            for token, log_p in choices:
                candidates.append(Hypothesis(item.tokens+(token,),item.log_prob+log_p,carry))
        if not candidates:
            raise ValueError('没有可用的下一词元')
        beam = sorted(candidates, key=lambda h: rank(h,alpha), reverse=True)[:width]
        trace.append([(h.tokens,h.log_prob) for h in beam])
        if all(h.tokens[-1] == eos for h in beam):
            break
    ended = [h for h in beam if h.tokens[-1] == eos]
    return (ended or beam)[0], expanded, trace


def toy():
    tree = {(): {'A':.6,'B':.4}, ('A',): {'C':.6,'D':.4}, ('B',): {'C':.9,'D':.1},
            ('A','C'): {'EOS':.55,'D':.45}, ('A','D'): {'EOS':.6,'C':.4},
            ('B','C'): {'EOS':.9,'D':.1}, ('B','D'): {'EOS':1.}}
    full = []

    def enumerate_paths(prefix, prob):
        if len(prefix) == 3 or (prefix and prefix[-1]=='EOS'):
            full.append((prefix,prob))
            return
        for token,p in tree[prefix].items():
            enumerate_paths(prefix+(token,),prob*p)

    def step(last, state, width):
        prefix = (*state,last) if last!='BOS' else ()
        choices = sorted(tree[prefix].items(), key=lambda item: -item[1])
        return [(token,math.log(prob)) for token,prob in choices[:width]],prefix

    enumerate_paths((),1.)
    best = max((result for result in full if result[0][-1]=='EOS'),key=lambda item:item[1])
    rows = {}
    for width in (1,2,8):
        result, calls, trace = beam_search(step,(),bos='BOS',eos='EOS',width=width,max_steps=3)
        rows[str(width)] = dict(tokens=result.tokens, probability=math.exp(result.log_prob),
                                decoder_calls=calls, trace=trace)
    assert rows['1']['probability'] < best[1] and rows['2']['tokens'] == rows['8']['tokens'] == best[0]
    assert math.isclose(rows['8']['probability'],best[1])
    return dict(candidates=len(full), best=best, widths=rows)


@torch.inference_mode()
def translate(model, ids, valid, width, alpha):
    def step(last, state, limit):
        tokens = ids.new_tensor([[last]])
        logits, carry = model.decoder(tokens,state)
        probs = F.log_softmax(logits[0,0], dim=-1)
        probs[[PAD,BOS]] = -torch.inf
        scores, indices = probs.topk(min(limit,probs.numel()-2))
        return list(zip(indices.tolist(),scores.tolist())),carry

    state = model.start(ids,valid)
    result, calls, _ = beam_search(step,state,bos=BOS,eos=EOS,width=width,max_steps=STEPS,alpha=alpha)
    return result,calls


def experiment(args):
    corpus = load_corpus(args.download)
    model, source = seq.frozen_gru(corpus, quick=args.quick)
    fold = corpus.folds[1]
    n = 8 if args.quick else 64
    refs = [target for _,target in corpus.rows[1][:n]]
    vocab = corpus.vocabs[1]
    # 宽度 1 与 9.7 同一解码协议；按每句实际 EOS 截止核对。
    greedy_ids = greedy(model,fold.source[:n],fold.lengths[:n],STEPS).tolist()
    configs = [(1,0.), (2,0.), (4,0.), (8,0.), (4,.75)]
    rows = []
    for width,alpha in configs:
        translate(model,fold.source[:1],fold.lengths[:1],width,alpha)
        times, scores, calls = [], [], []
        for _ in range(1 if args.quick else 3):
            started = perf_counter()
            paths = [translate(model,fold.source[i:i+1],fold.lengths[i:i+1],width,alpha) for i in range(n)]
            times.append((perf_counter()-started)*1000/n)
            scores = [item.tokens for item,_ in paths]
            calls = [count for _,count in paths]
        if width == 1:
            assert [decoded(row,vocab) for row in scores] == [decoded(row,vocab) for row in greedy_ids]
        demos = []
        for prompt,_ in PROMPTS:
            ids,valid = encode(tokenize(prompt),corpus.vocabs[0])
            item,_ = translate(model,torch.tensor([ids]),torch.tensor([valid]),width,alpha)
            demos.append(dict(prompt=prompt,prediction=' '.join(decoded(item.tokens,vocab)),
                              log_probability=item.log_prob, ended=item.tokens[-1]==EOS))
        rows.append(dict(width=width,alpha=alpha, scores=seq.generation_metrics(scores,refs,vocab),
                         milliseconds_per_sentence=sorted(times)[len(times)//2], timing_runs=times,
                         mean_decoder_calls=sum(calls)/n, examples=demos))
    tiny = toy()
    return dict(summary={'玩具最优概率': tiny['best'][1],
                         '翻译束宽对照': [{k:r[k] for k in ('width','alpha','scores','mean_decoder_calls')}
                                     for r in rows]},
                toy=tiny, validation_sentences=n, weight_sha256=seq.signature(model),
                weight_source=source, max_steps=STEPS, translation=rows)


if __name__ == '__main__':
    run('9.8', experiment, '束搜索', uses_corpus=True)
