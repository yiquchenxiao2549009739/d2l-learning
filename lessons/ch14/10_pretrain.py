"""14.10 训练两层双向编码器。固定验证句对，分开观察 MLM 和 NSP。"""
from lab import run, panels, foot, GREEN, ORANGE
from bert import TinyBert, PAD, CLS, SEP
from wiki import paragraphs, vocabulary, dataset
import torch
from torch.nn import functional as F


def objectives(net, batch):
    ids, segments, targets, follows = batch
    selected = targets.ne(-100)
    word_scores, pair_scores = net(ids, segments, selected)
    mlm = F.cross_entropy(word_scores, targets[selected])
    nsp = F.cross_entropy(pair_scores, follows)
    return mlm, nsp, word_scores, pair_scores


@torch.no_grad()
def evaluate(net, held, step):
    net.eval()
    # 分块累加。遮词项按有效目标数平均，句对项按句对数平均。
    words = pairs = hits = correct = 0
    word_sum = pair_sum = 0.
    for batch in zip(*(x.split(64) for x in held)):
        y = batch[2][batch[2].ne(-100)]
        mlm, nsp, wp, pp = objectives(net, batch)
        words += len(y)
        pairs += len(pp)
        word_sum += float(mlm)*len(y)
        pair_sum += float(nsp)*len(pp)
        hits += int((wp.argmax(1) == y).sum())
        correct += int((pp.argmax(1) == batch[3]).sum())
    return dict(step=step, mlm=word_sum/words, nsp=pair_sum/pairs, targets=words,
                mlm_hits=hits, nsp_hits=correct, pairs=pairs)


def experiment(steps, device):
    lines = paragraphs("train")
    vocab, ids = vocabulary(lines)
    train = [x.to(device) for x in dataset(lines, ids, 4096, 1410)]
    held = [x.to(device) for x in dataset(paragraphs("valid"), ids, 512, 1411)]
    # 若始终猜训练目标里出现最多的词，在验证集会答对多少个？
    common = int(train[2][train[2].ne(-100)].bincount().argmax())
    constant_hits = int(held[2].eq(common).sum())
    net = TinyBert(len(vocab)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015)
    record = [evaluate(net, held, 0)]
    for step in range(1,steps+1):
        net.train()
        if (step-1) % 64 == 0:
            batches = iter(torch.randperm(len(train[0]), device=device).split(64))
        index = next(batches)
        mlm, nsp, _, _ = objectives(net, [x[index] for x in train])
        loss = mlm + nsp
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step % 20 == 0:
            record.append(evaluate(net, held, step))
    # 用同一段文字核对多加三个 PAD 对有效表示的影响。
    net.eval()
    with torch.no_grad():
        x = torch.tensor([[CLS, ids["i"], ids["do"], ids["not"], ids["know"], SEP]], device=device)
        padded = F.pad(x, (0,3), value=PAD)
        z = net.encode(x, torch.zeros_like(x))
        extra = net.encode(padded, torch.zeros_like(padded))[:, :x.size(1)]
        torch.testing.assert_close(z, extra, atol=2e-5, rtol=2e-5)
    last = record[-1]
    fig, (a,b) = panels("一个编码器，两项任务   /   在固定的验证句对上检查",gap=.36)
    fig.subplots_adjust(left=.09, right=.95, bottom=.235, top=.75)
    for ax, key, title, col in [(a,"mlm","遮词预测 MLM",GREEN),(b,"nsp","下一句判断 NSP",ORANGE)]:
        ax.plot([r["step"] for r in record], [r[key] for r in record], "o-", ms=5, lw=2, color=col)
        ax.set_title(title+f"    {last[key]:.3f}", fontsize=12, pad=10)
        ax.set_xlabel("更新步数")
        ax.grid(axis="y", alpha=.24)
        ax.set_xticks([0,steps//2,steps] if steps>20 else [0,20])
    a.set_ylim(0,9.4)
    b.axhline(.693147, ls="--", color="#577080", lw=1.2, label="等概率猜测")
    b.legend(loc="upper right", fontsize=10)
    b.set_ylim(.50,max(.90,max(t["nsp"] for t in record)+.09))
    foot(fig, f"验证交叉熵，越低越好    ·    两张图纵轴不同    ·    下一句判断答对 {last['nsp_hits']} / 512")
    data = dict(constant_word=vocab[common], constant_hits=constant_hits,
                vocab=len(vocab), params=sum(p.numel() for p in net.parameters()),
                train_pairs=len(train[0]), train_targets=int(train[2].ne(-100).sum()),
                trace=record, cls_shape=list(z[:,0].shape), token_shape=list(z.shape),
                pad_max_error=float((z-extra).abs().max()))
    return fig,data,(f"{steps} 步后验证 MLM {last['mlm']:.4f}，NSP {last['nsp']:.4f}。"
                     f" 遮词答对 {last['mlm_hits']}，只猜 {vocab[common]} 答对 {constant_hits}。"
                     f" [CLS] 形状 {list(z[:,0].shape)}，逐词表示 {list(z.shape)}。")


if __name__ == "__main__":
    run(10, "遮词预测变好，下一句判断也会同步变好吗？", "steps", [240,20,100], experiment, "训练更新次数")
