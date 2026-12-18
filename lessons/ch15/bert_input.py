"""加载教材提供的两层 bert.small，按预训练词表编码句子。"""
import json
from io import BytesIO
from zipfile import ZipFile
from lab import resource
import torch


def load_bert():
    from d2l import torch as d2l
    with ZipFile(resource("bert.small.torch.zip")) as z:
        words = json.loads(z.read("bert.small.torch/vocab.json"))
        state = torch.load(BytesIO(z.read("bert.small.torch/pretrained.params")),
                           weights_only=True, map_location="cpu")
    vocab = {w:i for i,w in enumerate(words)}
    assert words[:5] == ["<unk>","<pad>","<mask>","<cls>","<sep>"]
    bert = d2l.BERTModel(len(words),num_hiddens=256,norm_shape=[256],
                         ffn_num_input=256,ffn_num_hiddens=512,num_heads=4,
                         num_layers=2,dropout=.1,max_len=512,key_size=256,
                         query_size=256,value_size=256,hid_in_features=256,
                         mlm_in_features=256,nsp_in_features=256)
    bert.load_state_dict(state,strict=True)
    return bert, vocab


def pack(a, b, width):
    left = a.split()
    right = b.split() if b is not None else []
    limit = width - (3 if b is not None else 2)
    while len(left)+len(right)>limit:
        (left if len(left)>len(right) else right).pop()
    tokens = ["<cls>"] + left + ["<sep>"]
    segments = [0]*len(tokens)
    if b is not None:
        tokens += right + ["<sep>"]
        segments += [1]*(len(right)+1)
    return tokens, segments


def encode_pairs(pairs, vocab, device, width=48):
    batches = []
    for a,b in pairs:
        words, segments = pack(a,b,width)
        size = len(words)
        ids = [vocab.get(w, vocab["<unk>"]) for w in words]
        ids += [vocab["<pad>"]]*(width-size)
        segments += [0]*(width-size)
        batches.append((ids,segments,size))
    return tuple(torch.tensor(col,device=device) for col in zip(*batches))
