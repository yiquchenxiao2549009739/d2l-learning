"""10.4 对照固定上下文和 Bahdanau 动态上下文。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataclasses import replace
from typing import NamedTuple

import torch
from torch import nn

from lessons.ch09.translation_model import Encoder, Seq2Seq, cell_class, hidden_h, teacher_inputs
from lessons.ch09.translation_data import PAD, PROMPTS, encode, tokenize
from lessons.ch10.attention import AdditiveAttention, scaled_dot, valid_mask
from lessons.ch10.lab import run, seq, translation_runs, translation_summary


class State(NamedTuple):
    memory: torch.Tensor
    allowed: torch.Tensor
    hidden: object


class AttentionDecoder(nn.Module):
    def __init__(self, cfg, scoring):
        super().__init__()
        width = cfg.decoder_hidden
        self.embedding = nn.Embedding(cfg.target_vocab,cfg.embedding,padding_idx=PAD)
        self.core = cell_class(cfg.decoder_cell)(cfg.embedding+width,width,batch_first=True)
        self.head = nn.Linear(width,cfg.target_vocab)
        self.additive = AdditiveAttention(width,width,width) if scoring == 'additive' else None

    def decode(self,tokens,state):
        memory,allowed,hidden = state
        outputs, weights = [], []
        for word in self.embedding(tokens).split(1,dim=1):
            query = hidden_h(hidden)[-1].unsqueeze(1)
            if self.additive is None:
                context, distribution = scaled_dot(query,memory,memory,allowed)
            else:
                context, distribution = self.additive(query,memory,memory,allowed)
            x,hidden = self.core(torch.cat((word,context),dim=-1),hidden)
            outputs.append(x)
            weights.append(distribution)
        return self.head(torch.cat(outputs,dim=1)),State(memory,allowed,hidden),torch.cat(weights,dim=1)

    def forward(self,tokens,state):
        logits,next_state,_ = self.decode(tokens,state)
        return logits,next_state


class AttentiveSeq2Seq(nn.Module):
    def __init__(self,cfg,scoring='additive'):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.decoder = AttentionDecoder(cfg,scoring)

    def start(self,source,lengths):
        encoded = self.encoder(source,lengths)
        return State(encoded.memory,valid_mask(lengths,source.shape[1])[:,None],encoded.hidden)

    def forward(self,source,lengths,tokens):
        return self.decoder(tokens,self.start(source,lengths))[0]


def cases(corpus):
    gru = seq.config_for(corpus)
    lstm = replace(gru,encoder_cell='lstm',decoder_cell='lstm')
    return [('additive_gru',gru,AttentiveSeq2Seq,.008),
            ('fixed_gru',gru,Seq2Seq,.008),
            ('additive_lstm',lstm,AttentiveSeq2Seq,.008),
            ('dot_gru',gru,lambda cfg:AttentiveSeq2Seq(cfg,'dot'),.008)]


@torch.inference_mode()
def verify_and_plot_data(model,corpus):
    fold = corpus.folds[1]
    source,lengths = fold.source[:3],fold.lengths[:3]
    target = teacher_inputs(fold.target[:3])
    state = model.start(source,lengths)
    full,_,weights = model.decoder.decode(target,state)
    first,carry = model.decoder(target[:,:3],state)
    last,_ = model.decoder(target[:,3:],carry)
    torch.testing.assert_close(torch.cat((first,last),dim=1),full)
    assert not bool(weights.masked_select(~state.allowed.expand_as(weights)).any())
    torch.testing.assert_close(weights.sum(dim=-1),torch.ones_like(weights[...,0]))
    prompt = PROMPTS[2][0]
    ids,n = encode(tokenize(prompt),corpus.vocabs[0])
    state = model.start(torch.tensor([ids]),torch.tensor([n]))
    current = torch.tensor([[2]])
    rows,tokens = [],[]
    for _ in range(10):
        score,state,weight = model.decoder.decode(current,state)
        current = score.detach().clone()
        current[..., [1,2]] = -torch.inf
        current = current.argmax(dim=-1)
        rows.append(weight[0,0,:n].tolist())
        word = corpus.vocabs[1].to_tokens(int(current))
        tokens.append(word)
        if word == '<eos>':
            break
    return dict(source=tokenize(prompt)+['<eos>'],generated=tokens,weights=rows,
                shape=list(weights.shape),masked_weight=0.,split_matches=True)


def experiment(args):
    corpus,model,results = translation_runs(args,cases)
    return dict(summary=translation_summary(results),models=results,
                attention=verify_and_plot_data(model,corpus))


if __name__ == '__main__':
    run('10.4',experiment,'Bahdanau 注意力',uses_corpus=True)
