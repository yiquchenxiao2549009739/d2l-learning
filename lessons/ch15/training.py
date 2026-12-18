"""共用训练和评估。按实际条数汇总交叉熵，另存每一类的预测计数。"""
import torch
from torch.nn import functional as F


@torch.no_grad()
def evaluate(model, batch, classes):
    model.eval()
    y = batch[-1]
    outputs = [model(*parts) for parts in zip(*(x.split(128) for x in batch[:-1]))]
    scores = torch.cat(outputs)
    pred = scores.argmax(dim=1)
    table = torch.bincount(y*classes + pred, minlength=classes**2).view(classes,classes)
    return dict(loss=float(F.cross_entropy(scores,y)), correct=int((pred==y).sum()),
                count=len(y), confusion=table.tolist())


def fit(model, train, valid, classes, epochs, optimizer, seed, batch_size=64):
    generator = torch.Generator().manual_seed(seed)
    history = [evaluate(model, valid, classes)]
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train[-1]),generator=generator)
        for rows in order.split(batch_size):
            *x, y = [t[rows] for t in train]
            scores = model(*x)
            loss = F.cross_entropy(scores, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        history.append(evaluate(model, valid, classes))
    return history
