"""9.6 编码器、状态接口和解码器端到端连接。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch09.chapter_cli import run
from lessons.ch09.translation_model import Config, Seq2Seq, hidden_h, sequence_loss, teacher_inputs


def experiment(args):
    torch.manual_seed(9601)
    source = torch.tensor([[4,5,6,3,1,1], [7,3,1,1,1,1], [5,4,3,1,1,1]])
    lengths = torch.tensor([4,2,3])
    target = torch.tensor([[8,9,3,1], [4,3,1,1], [9,4,5,3]])
    target_lengths = torch.tensor([3,2,4])
    rows = {}
    for key, config in {
        'direct_gru': Config(12,13,embedding=5,encoder_hidden=8,decoder_hidden=8),
        'gru_to_lstm': Config(12,13,embedding=5,encoder_hidden=8,decoder_hidden=6,
                              decoder_layers=2,decoder_cell='lstm'),
        'lstm_to_gru': Config(12,13,embedding=5,encoder_hidden=8,decoder_hidden=5,encoder_cell='lstm'),
    }.items():
        net = Seq2Seq(config).double()
        encoding = net.encoder(source, lengths)
        state = net.decoder.init_state(encoding)
        stage = state.hidden if isinstance(state.hidden, tuple) else (state.hidden,)
        at_end = encoding.memory[torch.arange(len(source)), lengths-1]
        torch.testing.assert_close(at_end, hidden_h(encoding.hidden)[-1])
        suffix = torch.ones((len(source), 2), dtype=source.dtype)
        torch.testing.assert_close(net.start(torch.cat((source,suffix),1),lengths).context,state.context)
        inputs = teacher_inputs(target)
        all_logits = net(source, lengths, inputs)
        first, carry = net.decoder(inputs[:,:2], state)
        last, _ = net.decoder(inputs[:,2:],carry)
        torch.testing.assert_close(torch.cat((first,last),1), all_logits)
        total, count = sequence_loss(all_logits,target,target_lengths)
        (total/count).backward()
        encoder_grad = float(net.encoder.embedding.weight.grad.norm())
        assert encoder_grad > 0
        rows[key] = dict(memory_shape=list(encoding.memory.shape), context_shape=list(state.context.shape),
                         initial_shapes=[list(part.shape) for part in stage],
                         logits_shape=list(all_logits.shape), valid_tokens=int(count),
                         loss=float((total/count).detach()), encoder_gradient_norm=encoder_grad,
                         extra_pad_invariant=True, segmented_decode=True)
    return dict(summary={key: row['initial_shapes'] for key,row in rows.items()}, interfaces=rows)


if __name__ == '__main__':
    run('9.6', experiment, '编码器–解码器架构')
