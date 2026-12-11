"""10.7 手写 Transformer、逐步 KV 缓存与英法训练。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataclasses import dataclass
import math
from time import perf_counter
from typing import NamedTuple

import torch
from torch import nn

from lessons.ch09.translation_data import PAD, PROMPTS, STEPS, encode, tokenize
from lessons.ch09.translation_model import next_ids, teacher_inputs
from lessons.ch10.attention import AdditiveAttention, MultiHead, causal_mask, scaled_dot, sinusoidal, valid_mask
from lessons.ch10.lab import run, translation_runs, translation_summary


@dataclass(frozen=True)
class Config:
    source_vocab: int
    target_vocab: int
    layers: int = 2
    width: int = 64
    heads: int = 4
    ff: int = 128
    dropout: float = .1


class AddNorm(nn.Module):
    def __init__(self,width,dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self,old,update):
        return self.norm(old + self.dropout(update))


def ffn(cfg):
    return nn.Sequential(nn.Linear(cfg.width,cfg.ff),nn.ReLU(),nn.Linear(cfg.ff,cfg.width))


class EncoderBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.attention = MultiHead(cfg.width,cfg.heads,cfg.dropout)
        self.first = AddNorm(cfg.width,cfg.dropout)
        self.second = AddNorm(cfg.width,cfg.dropout)
        self.ffn = ffn(cfg)

    def forward(self,x,allowed):
        update,weights = self.attention(x,x,x,allowed)
        x = self.first(x,update)
        return self.second(x,self.ffn(x)),weights


class DecoderBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.self_attn = MultiHead(cfg.width,cfg.heads,cfg.dropout)
        self.cross = MultiHead(cfg.width,cfg.heads,cfg.dropout)
        self.norms = nn.ModuleList(AddNorm(cfg.width,cfg.dropout) for _ in range(3))
        self.ffn = ffn(cfg)

    def forward(self,x,cache,cross,causal,source_mask):
        keys,values = self.self_attn.key_values(x,x)
        if cache is not None:
            keys = torch.cat((cache[0],keys),dim=-2)
            values = torch.cat((cache[1],values),dim=-2)
        update,own_weights = self.self_attn.attend(x,keys,values,causal)
        x = self.norms[0](x,update)
        update,cross_weights = self.cross.attend(x,*cross,source_mask)
        x = self.norms[1](x,update)
        return self.norms[2](x,self.ffn(x)),(keys,values),(own_weights,cross_weights)


class State(NamedTuple):
    source_mask: torch.Tensor
    cross: tuple
    cache: tuple
    seen: int


def embed(tokens,table,offset):
    word = table(tokens)
    positions = torch.arange(offset,offset+tokens.shape[1],device=tokens.device)
    return word*math.sqrt(word.shape[-1])+sinusoidal(positions,word.shape[-1],word.dtype)


class Decoder(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.embedding = nn.Embedding(cfg.target_vocab,cfg.width,padding_idx=PAD)
        self.blocks = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.layers))
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.width,cfg.target_vocab)

    def init_state(self,memory,source_mask):
        cross = tuple(block.cross.key_values(memory,memory) for block in self.blocks)
        return State(source_mask,cross,(None,)*len(self.blocks),0)

    def decode(self,tokens,state):
        x = self.dropout(embed(tokens,self.embedding,state.seen))
        end = state.seen+tokens.shape[1]
        causal = causal_mask(torch.arange(state.seen,end,device=x.device),torch.arange(end,device=x.device))[None]
        cached,weights = [],[]
        for i,block in enumerate(self.blocks):
            x,cache,info = block(x,state.cache[i],state.cross[i],causal,state.source_mask)
            cached.append(cache)
            weights.append(info)
        return self.head(x),State(state.source_mask,state.cross,tuple(cached),end),weights

    def forward(self,tokens,state):
        output,state,_ = self.decode(tokens,state)
        return output,state


class Transformer(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.embedding = nn.Embedding(cfg.source_vocab,cfg.width,padding_idx=PAD)
        self.encoder = nn.ModuleList(EncoderBlock(cfg) for _ in range(cfg.layers))
        self.dropout = nn.Dropout(cfg.dropout)
        self.decoder = Decoder(cfg)

    def encode(self,source,lengths):
        x = self.dropout(embed(source,self.embedding,0))
        allowed = valid_mask(lengths,source.shape[1])[:,None]
        weights = []
        for block in self.encoder:
            x,w = block(x,allowed)
            weights.append(w)
        return x,allowed,weights

    def start(self,source,lengths):
        x,allowed,_ = self.encode(source,lengths)
        return self.decoder.init_state(x,allowed)

    def forward(self,source,lengths,tokens):
        return self.decoder(tokens,self.start(source,lengths))[0]


def cases(corpus):
    sizes = [len(v) for v in corpus.vocabs]
    return [(f'layers_{depth}',Config(*sizes,layers=depth),Transformer,.003) for depth in (2,1,3)]


@torch.inference_mode()
def verify(model,corpus):
    f = corpus.folds[1]
    src,lens = f.source[:3],f.lengths[:3]
    tokens = teacher_inputs(f.target[:3])
    init = model.start(src,lens)
    full,_,maps = model.decoder.decode(tokens,init)
    state = init
    pieces = []
    for word in tokens.split(1,dim=1):
        out,state = model.decoder(word,state)
        pieces.append(out)
    cached = torch.cat(pieces,dim=1)
    torch.testing.assert_close(full,cached,rtol=1e-4,atol=2e-5)
    first,carry = model.decoder(tokens[:,:4],init)
    last,_ = model.decoder(tokens[:,4:],carry)
    torch.testing.assert_close(full,torch.cat((first,last),dim=1),rtol=1e-4,atol=2e-5)
    changed = tokens.clone()
    changed[:,4:] = (changed[:,4:]+1)%model.decoder.head.out_features
    torch.testing.assert_close(full[:,:4],model(src,lens,changed)[:,:4])
    for own,cross in maps:
        assert not bool(own.triu(1).any())
        assert not bool(cross.masked_select(~init.source_mask[:,None].expand_as(cross)).any())

    prompt = PROMPTS[2][0]
    ids,n = encode(tokenize(prompt),corpus.vocabs[0])
    memory,allowed,source_maps = model.encode(torch.tensor([ids]),torch.tensor([n]))
    start = model.decoder.init_state(memory,allowed)
    state,word = start,torch.tensor([[2]])
    generated,own_rows,cross_rows = [],[],[]
    for _ in range(STEPS):
        out,state,weights = model.decoder.decode(word,state)
        word = next_ids(out)
        generated.append(corpus.vocabs[1].to_tokens(int(word)))
        own,cross = weights[-1]
        own_rows.append(own[0,:,0].tolist())
        cross_rows.append(cross[0,:,0,:n].tolist())
        if int(word)==3:
            break

    def timing(cached_path):
        current = start
        begins = perf_counter()
        for t in range(1,tokens.shape[1]+1):
            if cached_path:
                _,current = model.decoder(tokens[:1,t-1:t],current)
            else:
                model.decoder(tokens[:1,:t],start)
        return (perf_counter()-begins)*1000

    # 单句、同一组已知前缀；排除编码与词元选择。
    timing(True)
    timing(False)
    times = {k:sorted(timing(flag) for _ in range(7))[3] for k,flag in [('cached',True),('recompute',False)]}
    return dict(max_cache_error=float((full-cached).abs().max()), future_and_source_masks=True,
                cache_shape=list(state.cache[-1][0].shape), source=tokenize(prompt)+['<eos>'],
                generated=generated, encoder_weights=source_maps[-1][0,:,:n,:n].tolist(),
                decoder_self=own_rows, decoder_cross=cross_rows, prefix_milliseconds=times)


@torch.inference_mode()
def scope_probes():
    torch.manual_seed(10703)
    image = torch.arange(3*8*8,dtype=torch.float32).reshape(1,3,8,8)
    patches = torch.nn.functional.unfold(image,kernel_size=4,stride=4).transpose(1,2)
    q = torch.randn(8,4,24,16)
    k,v = torch.randn_like(q),torch.randn_like(q)
    add = AdditiveAttention(16,16,16)
    methods = {'additive': lambda: add(q,k,v), 'dot': lambda: scaled_dot(q,k,v)}
    times = {}
    for name,method in methods.items():
        method()
        rows = []
        for _ in range(7):
            start = perf_counter()
            for _ in range(12):
                method()
            rows.append((perf_counter()-start)*1000/12)
        times[name] = sorted(rows)[3]
    return dict(pair_count=8*4*24*24,additive_intermediates=8*4*24*24*16,
                attention_ms=times,vit_patch_shape=list(patches.shape))


def experiment(args):
    corpus,model,results = translation_runs(args,cases)
    return dict(summary=translation_summary(results),models=results,
                verification=verify(model,corpus),scope=scope_probes())


if __name__ == '__main__':
    run('10.7',experiment,'Transformer',uses_corpus=True)
