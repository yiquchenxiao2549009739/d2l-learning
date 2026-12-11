"""源序列编码、状态桥接和带固定上下文的循环解码器。"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from lessons.ch09.translation_data import PAD, BOS, EOS


@dataclass(frozen=True)
class Config:
    source_vocab: int
    target_vocab: int
    embedding: int = 48
    encoder_hidden: int = 64
    decoder_hidden: int = 64
    encoder_layers: int = 1
    decoder_layers: int = 1
    encoder_cell: str = 'gru'
    decoder_cell: str = 'gru'


class Encoded(NamedTuple):
    memory: torch.Tensor
    hidden: object


class DecoderState(NamedTuple):
    context: torch.Tensor
    hidden: object


def cell_class(name):
    return {'gru': nn.GRU, 'lstm': nn.LSTM}[name]


def hidden_h(state):
    return state[0] if isinstance(state, tuple) else state


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embedding = nn.Embedding(cfg.source_vocab, cfg.embedding, padding_idx=PAD)
        self.core = cell_class(cfg.encoder_cell)(cfg.embedding, cfg.encoder_hidden,
                                                cfg.encoder_layers, batch_first=True)

    def forward(self, source, lengths):
        vectors = self.embedding(source)
        packed = pack_padded_sequence(vectors, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, state = self.core(packed)
        memory, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=source.shape[1])
        return Encoded(memory, state)


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.target_vocab, cfg.embedding, padding_idx=PAD)
        self.core = cell_class(cfg.decoder_cell)(cfg.embedding + cfg.encoder_hidden, cfg.decoder_hidden,
                                                cfg.decoder_layers, batch_first=True)
        self.readout = nn.Linear(cfg.decoder_hidden, cfg.target_vocab)
        self.direct = (cfg.encoder_hidden == cfg.decoder_hidden and cfg.encoder_layers == cfg.decoder_layers
                       and cfg.encoder_cell == cfg.decoder_cell)
        self.bridge = None
        if not self.direct:
            blocks = 2 if cfg.decoder_cell == 'lstm' else 1
            bridge_input = cfg.encoder_hidden * (2 if cfg.encoder_cell == 'lstm' else 1)
            self.bridge = nn.Linear(bridge_input, blocks * cfg.decoder_layers * cfg.decoder_hidden)

    def init_state(self, encoded):
        top = hidden_h(encoded.hidden)[-1]
        if self.direct:
            return DecoderState(top, encoded.hidden)
        inputs = (torch.cat((top, encoded.hidden[1][-1]), dim=-1)
                  if isinstance(encoded.hidden, tuple) else top)
        cfg = self.config
        projected = self.bridge(inputs).tanh().reshape(len(top), -1, cfg.decoder_layers, cfg.decoder_hidden)
        states = tuple(block.transpose(0, 1).contiguous() for block in projected.unbind(dim=1))
        return DecoderState(top, states if cfg.decoder_cell == 'lstm' else states[0])

    def forward(self, tokens, state):
        context = state.context[:,None,:].expand(-1, tokens.shape[1], -1)
        features = torch.cat((self.embedding(tokens), context), dim=-1)
        output, hidden = self.core(features, state.hidden)
        return self.readout(output), DecoderState(state.context, hidden)


class Seq2Seq(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

    def start(self, source, lengths):
        return self.decoder.init_state(self.encoder(source, lengths))

    def forward(self, source, lengths, tokens):
        return self.decoder(tokens, self.start(source, lengths))[0]


def teacher_inputs(target):
    return torch.cat((torch.full_like(target[:, :1], BOS), target[:, :-1]), dim=1)


def sequence_loss(logits, target, lengths, mask=True):
    losses = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction='none').reshape_as(target)
    if mask:
        valid = torch.arange(target.shape[1], device=target.device)[None] < lengths[:,None]
        return (losses * valid).sum(), valid.sum()
    return losses.sum(), target.numel()


def next_ids(logits):
    scores = logits.detach().clone()
    scores[..., [PAD, BOS]] = -torch.inf
    return scores.argmax(dim=-1)


def feedback_logits(model, source, lengths, steps):
    state = model.start(source, lengths)
    tokens = source.new_full((len(source), 1), BOS)
    blocks = []
    for _ in range(steps):
        logits, state = model.decoder(tokens, state)
        blocks.append(logits)
        tokens = next_ids(logits)
    return torch.cat(blocks, dim=1)


@torch.inference_mode()
def greedy(model, source, lengths, max_steps):
    state = model.start(source, lengths)
    tokens = source.new_full((len(source), 1), BOS)
    ended = torch.zeros(len(source), dtype=torch.bool, device=source.device)
    outputs = []
    for _ in range(max_steps):
        logits, state = model.decoder(tokens, state)
        tokens = next_ids(logits)
        outputs.append(tokens[:,0])
        ended |= tokens[:,0] == EOS
        if bool(ended.all()):
            break
    return torch.stack(outputs, dim=1)


def decoded(ids, vocab):
    words = []
    for idx in ids:
        if idx == EOS:
            break
        words.append(vocab.to_tokens(int(idx)))
    return words
