"""8.6 用框架循环层训练字符模型，并与同起点的手写实现核对。"""
import argparse
from importlib import import_module
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


scratch = import_module('.05_rnn_scratch', __package__) if __package__ else import_module('05_rnn_scratch')
series = import_module('.01_sequence_models', __package__) if __package__ else import_module('01_sequence_models')
REPORT = Path(__file__).resolve().parents[2] / 'reports/ch08'
EPOCHS, HIDDEN = 100, 128


class CharacterRNN(nn.Module):
    """(B,T) 字符 ID → 时间优先的 (T×B,V) 得分与最后隐状态。"""

    def __init__(self, vocab_size, hidden, layers=1):
        super().__init__()
        self.vocab_size = vocab_size
        self.rnn = nn.RNN(vocab_size, hidden, num_layers=layers)
        self.readout = nn.Linear(hidden, vocab_size)

    def begin_state(self, rows):
        return self.readout.weight.new_zeros(self.rnn.num_layers, rows, self.rnn.hidden_size)

    def forward(self, ids, state):
        inputs = F.one_hot(ids.T, self.vocab_size).to(self.readout.weight.dtype)
        sequence, state = self.rnn(inputs, state)
        logits = self.readout(sequence.reshape(-1, sequence.shape[-1]))
        return logits, state


def make_character_model(size, hidden, layers=1, dtype=torch.float32):
    """把 8.5 的单层权重复制给框架。各层只训练一组循环偏置。"""
    reference = scratch.ScratchRNN(size, scratch.Config(hidden=hidden))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8601)
        model = CharacterRNN(size, hidden, layers).to(dtype)
    with torch.no_grad():
        model.rnn.weight_ih_l0.copy_(reference.wx.T)
        model.rnn.weight_hh_l0.copy_(reference.wh.T)
        model.rnn.bias_ih_l0.copy_(reference.bh)
        generator = torch.Generator().manual_seed(8602)
        for layer in range(1, layers):
            for tag in ('weight_ih', 'weight_hh'):
                parameter = getattr(model.rnn, f'{tag}_l{layer}')
                parameter.copy_(.01*torch.randn(parameter.shape, generator=generator))
            getattr(model.rnn, f'bias_ih_l{layer}').zero_()
        for layer in range(layers):
            redundant = getattr(model.rnn, f'bias_hh_l{layer}')
            redundant.zero_()
            redundant.requires_grad_(False)
        model.readout.weight.copy_(reference.wo.T)
        model.readout.bias.copy_(reference.bo)
    return model


def manual_model(size, hidden, dtype=torch.float32, device='cpu'):
    model = scratch.ScratchRNN(size, scratch.Config(hidden=hidden))
    for name in ('wx','wh','bh','wo','bo'):
        tensor = getattr(model,name).detach().to(device=device,dtype=dtype).requires_grad_()
        setattr(model,name,tensor)
    model.params = [model.wx,model.wh,model.bh,model.wo,model.bo]
    return model


def mapped_pairs(manual, model):
    return [(manual.wx,model.rnn.weight_ih_l0,True), (manual.wh,model.rnn.weight_hh_l0,True),
            (manual.bh,model.rnn.bias_ih_l0,False), (manual.wo,model.readout.weight,True),
            (manual.bo,model.readout.bias,False)]


def equivalence(train, vocab):
    size = len(vocab)
    loader = scratch.data.SeqDataLoader(train,vocab,4,7,seed=scratch.LOADER_SEED)
    manual = manual_model(size,16,torch.float64)
    model = make_character_model(size,16,dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(),lr=.4,foreach=False)
    h1,h2 = manual.begin_state(4),model.begin_state(4)
    errors = dict(logits=0.,state=0.,loss=0.,gradient=0.,parameters=0.)
    clips = 0

    def compare(name,left,right):
        errors[name] = max(errors[name],float((left.detach()-right.detach()).abs().max()))

    for step, (x,y) in zip(range(5),loader):
        a,h1 = manual(x,h1.detach())
        b,h2 = model(x,h2.detach())
        labels = y.T.reshape(-1)
        compare('logits',a,b)
        compare('state',h1,h2[0])
        l1,l2 = F.cross_entropy(a,labels),F.cross_entropy(b,labels)
        compare('loss',l1,l2)
        l1.backward()
        l2.backward()
        for p,q,transposed in mapped_pairs(manual,model):
            compare('gradient',p.grad,q.grad.T if transposed else q.grad)
        # A shared mathematical rule avoids the framework's small stabilizer in clip_grad_norm_.
        norms = [scratch.clipped_sgd(manual.params,.4,.08),float(scratch.gradients_norm(list(model.parameters())))]
        torch.testing.assert_close(torch.tensor(norms[0]),torch.tensor(norms[1]))
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None and norms[1]>.08:
                    p.grad.mul_(.08/norms[1])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        clips += int(norms[0]>.08)
        for p,q,transposed in mapped_pairs(manual,model):
            compare('parameters',p,q.T if transposed else q)
    return dict(steps=step+1,clipped=clips,errors=errors)


def parameter_counts(model):
    return dict(stored=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))


def pass_epoch(model, loader, optimizer, random_mode):
    model.train()
    state = None
    total = peak = 0.
    tokens = updates = clips = 0
    for x,y in loader:
        state = model.begin_state(len(x)) if state is None or random_mode else state.detach()
        optimizer.zero_grad(set_to_none=True)
        scores,state = model(x,state)
        labels = y.T.reshape(-1)
        loss = F.cross_entropy(scores,labels)
        loss.backward()
        norm = float(nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        optimizer.step()
        total += float(loss.detach())*labels.numel()
        tokens += labels.numel()
        updates += 1
        clips += int(norm>1)
        peak = max(peak,norm)
    if tokens==0:
        raise ValueError('没有完整训练批')
    return dict(online_ppl=math.exp(total/tokens),tokens=tokens,updates=updates,clipped=clips,grad_max=peak)


def train_characters(train, validation, vocab, *, hidden, layers, epochs, random_mode=False, small=False):
    if small:
        # A single fixed short sequence, framework initialization, and Adam.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8604)
            model = CharacterRNN(len(vocab),hidden,layers)
        opt = torch.optim.Adam(model.parameters(),lr=.005,foreach=False)
        batch,steps = 1,len(train)-1
        loader = [(torch.tensor([train[:-1]]),torch.tensor([train[1:]]))]
    else:
        model = make_character_model(len(vocab),hidden,layers)
        opt = torch.optim.SGD(model.parameters(),lr=1.,foreach=False)
        batch,steps = 32,35
        loader = scratch.data.SeqDataLoader(train,vocab,batch,steps,random_mode,seed=scratch.LOADER_SEED)
    initial = scratch.generate(model,vocab,'time traveller',30)
    history = []
    total_tokens = updates = clips = 0
    for epoch in range(1,epochs+1):
        row = pass_epoch(model,loader,opt,random_mode)
        total_tokens += row['tokens']
        updates += row['updates']
        clips += row['clipped']
        if epoch==1 or epoch%10==0 or epoch==epochs:
            model.eval()
            row.update(epoch=epoch,train=scratch.evaluate(model,train),validation=scratch.evaluate(model,validation))
            history.append(row)
    return model,dict(hidden=hidden,layers=layers,epochs=epochs,batch=batch,steps=steps,
                      parameters=parameter_counts(model),history=history,updates=updates,tokens=total_tokens,
                      clipped_updates=clips,untrained=initial)


class ForecastRNN(nn.Module):
    """在最近四个实数上重新建立状态，输出一个下一点预测。"""

    def __init__(self, hidden=8):
        super().__init__()
        self.rnn = nn.RNN(1,hidden,batch_first=True,dtype=torch.float64)
        self.readout = nn.Linear(hidden,1,dtype=torch.float64)

    def forward(self, windows):
        outputs,_ = self.rnn(windows.unsqueeze(-1))
        return self.readout(outputs[:,-1])


def regression():
    _,clean,observed = series.make_series()
    x,y,t = series.windows(observed,4)
    use = t<=series.TRAIN_END
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8603)
        model = ForecastRNN()
    other = series.build_net(4)
    test = t>series.VAL_END
    val = (t>series.TRAIN_END) & (t<=series.VAL_END)
    origins = series.split_origins(series.VAL_END,series.TOTAL)
    result = {}
    for name, candidate in [('rnn',model),('mlp',other)]:
        history = series.fit(candidate,x[use],y[use])
        with torch.no_grad():
            prediction = candidate(x)[:,0]
            closed = series.rollout(candidate,series.gather(observed,origins,4),64)
        result[name] = dict(parameters=parameter_counts(candidate),updates=history[-1]['updates'],
                            one_step_validation=series.metrics(prediction[val],y[val,0]),
                            one_step_test=series.metrics(prediction[test],y[test,0]),
                            closed_test=series.horizon_rows(closed,observed,clean,origins))
    return dict(history=4,train_labels=int(use.sum()),val_labels=int(val.sum()),test_labels=int(test.sum()),
                common_origins=len(origins),models=result)


def example_shapes():
    x = torch.zeros(9,3,28)
    model = nn.RNN(28,16,num_layers=2)
    with torch.no_grad():
        sequence,h = model(x)
        batch_layer = nn.RNN(28,16,num_layers=2,batch_first=True)
        batch_layer.load_state_dict(model.state_dict())
        other,h_batch = batch_layer(x.transpose(0,1))
    torch.testing.assert_close(sequence,other.transpose(0,1))
    torch.testing.assert_close(h,h_batch)
    return dict(input=list(x.shape),output=list(sequence.shape),state=list(h.shape),
                batch_first_output=list(other.shape),batch_first_state=list(h_batch.shape))


def run_study(folds,vocab,epochs,hidden,random_mode,full):
    train,val,test = folds
    model,formal = train_characters(train,val,vocab,hidden=hidden,layers=1,epochs=epochs,random_mode=random_mode)
    formal.update(mode='random' if random_mode else 'sequential',
                  test=scratch.evaluate(model,test),
                  generated=scratch.generate(model,vocab,'time traveller',50))
    results=dict(splits=list(map(len,folds)),vocab_size=len(vocab),formal=formal)
    if full:
        results['equivalence']=equivalence(train,vocab)
        results['shapes']=example_shapes()
        results['overfit']=train_characters(train[:128],val[:1000],vocab,hidden=128,layers=1,epochs=150,small=True)[1]
        results['depth']={str(layers):train_characters(train,val,vocab,hidden=64,layers=layers,epochs=30)[1]
                          for layers in (1,2)}
        results['regression']=regression()
    return results


def performance(train,vocab):
    x,y = next(iter(scratch.data.SeqDataLoader(train,vocab,32,35,seed=scratch.LOADER_SEED)))
    wanted=['cpu','cuda'] if torch.cuda.is_available() else ['cpu']
    results={}
    for device in wanted:
        is_cuda=device=='cuda'
        inputs,targets=x.to(device),y.T.reshape(-1).to(device)
        a=manual_model(len(vocab),128,device=device)
        b=make_character_model(len(vocab),128).to(device)
        runs={}
        for name,model,parameters in [('manual',a,a.params),('framework',b,list(b.parameters()))]:
            def work():
                for p in parameters:
                    p.grad=None
                logits,_=model(inputs,model.begin_state(len(inputs)))
                F.cross_entropy(logits,targets).backward()
            for _ in range(4):
                work()
            times=[]
            for _ in range(5):
                if is_cuda:
                    torch.cuda.synchronize()
                start=perf_counter()
                for _ in range(8):
                    work()
                if is_cuda:
                    torch.cuda.synchronize()
                times.append((perf_counter()-start)*1000/8)
            runs[name]=dict(milliseconds=times,median_ms=median(times))
        with torch.no_grad():
            raw,_=a(inputs,a.begin_state(len(inputs)))
            native,_=b(inputs,b.begin_state(len(inputs)))
            runs['forward_max_difference']=float((raw-native).abs().max())
        results[device]=runs
    return dict(batch_shape=[32,35],hidden=128,torch=torch.__version__,
                gpu=torch.cuda.get_device_name() if 'cuda' in results else None,devices=results)


def show(result):
    row=result['formal']
    last=row['history'][-1]
    print(f"{row['mode']} 更新 {row['updates']} 次，验证 PPL {last['validation']['perplexity']:.6f}，"
          f"测试 PPL {row['test']['perplexity']:.6f}")
    print('训练前',row['untrained'])
    print('训练后',row['generated'])
    if 'equivalence' not in result:
        return
    print('五步同初值核对',result['equivalence'])
    tiny=result['overfit']['history']
    print('小语料训练/验证 PPL',[(r['epoch'],round(r['train']['perplexity'],4),
                                   round(r['validation']['perplexity'],4)) for r in (tiny[0],tiny[-1])])
    for key,item in result['depth'].items():
        print(key,'层',item['parameters'],'验证 PPL',item['history'][-1]['validation']['perplexity'])
    for name,item in result['regression']['models'].items():
        print(name,'滚动测试RMSE',item['one_step_test']['rmse'],'闭环64',item['closed_test'][-1]['rmse'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guided',action='store_true')
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--epochs',type=int,default=EPOCHS)
    parser.add_argument('--hidden',type=int,default=HIDDEN)
    parser.add_argument('--random',action='store_true',help='正式字符训练使用随机采样')
    parser.add_argument('--benchmark',action='store_true',help='单独对照前向和反向耗时')
    args=parser.parse_args()
    if min(args.epochs,args.hidden)<=0:
        parser.error('轮数与隐状态宽度须为正整数')
    full=(args.epochs,args.hidden,args.random)==(EPOCHS,HIDDEN,False)
    if args.record and not full:
        parser.error('只记录默认参数的对照')
    torch.set_num_threads(1)
    folds,vocab=scratch.fold_data(scratch.data.preprocess.checked_bytes(args.download))
    if args.benchmark:
        result=performance(folds[0],vocab)
        path=REPORT/'8_6_benchmark.json'
    else:
        result=run_study(folds,vocab,args.epochs,args.hidden,args.random,full)
        path=REPORT/'8_6_metrics.json'
    payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.record:
        scratch.save(path,payload)
    if args.guided and not args.benchmark:
        show(result)
    else:
        print(payload)


if __name__=='__main__':
    main()
