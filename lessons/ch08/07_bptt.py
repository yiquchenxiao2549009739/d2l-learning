"""8.7 通过时间反向传播。显式反传、随机估计和固定更新预算的截断对照。"""
import argparse
from importlib import import_module
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


scratch = import_module('.05_rnn_scratch', __package__) if __package__ else import_module('05_rnn_scratch')
REPORT = Path(__file__).resolve().parents[2] / 'reports/ch08/8_7_metrics.json'
SEED = 8701
DEFAULT_EPOCHS = 30


def forward(xs, initial, parameters, activation, frozen_boundaries=None):
    wx, wh, bh, wo, bo = parameters
    states = [initial]
    incoming = []
    state = initial
    for t, x in enumerate(xs):
        if frozen_boundaries and t in frozen_boundaries:
            state = frozen_boundaries[t]
        incoming.append(state)
        affine = x @ wx + state @ wh + bh
        state = np.tanh(affine) if activation == 'tanh' else affine
        states.append(state)
    return np.asarray(states), np.asarray(incoming), np.stack(states[1:]) @ wo + bo


def reverse(xs, targets, states, incoming, outputs, parameters, activation, chunk):
    """输入、输出按时间优先。每步损失为通道 SSE / 2，在 T×B 上求平均。"""
    wx, wh, bh, wo, bo = parameters
    g = [np.zeros_like(p) for p in parameters]
    dx = np.zeros_like(xs)
    carry = np.zeros_like(states[0])
    errors = (outputs - targets) / (len(xs) * xs.shape[1])
    dh_trace = np.zeros_like(states[1:])
    for t in range(len(xs)-1, -1, -1):
        dy = errors[t]
        g[3] += states[t+1].T @ dy
        g[4] += dy.sum(axis=0)
        dh = dy @ wo.T + carry
        dh_trace[t] = dh
        da = dh * (1 - states[t+1]**2) if activation == 'tanh' else dh
        g[0] += xs[t].T @ da
        g[1] += incoming[t].T @ da
        g[2] += da.sum(axis=0)
        dx[t] = da @ wx.T
        carry = da @ wh.T
        if t > 0 and t % chunk == 0:
            carry.fill(0)
    return g, dx, carry, dh_trace


def auto_reference(xs, y, start, parameters, activation, chunk):
    values = [torch.tensor(p,requires_grad=True) for p in parameters]
    wx,wh,bh,wo,bo = values
    x = torch.tensor(xs,requires_grad=True)
    first = torch.tensor(start,requires_grad=True)
    state = first
    outputs = []
    history = []
    for t in range(len(x)):
        if t and t % chunk == 0:
            state = state.detach()
        z = x[t]@wx + state@wh + bh
        state = torch.tanh(z) if activation == 'tanh' else z
        history.append(state)
        outputs.append(state@wo + bo)
    result = torch.stack(outputs)
    loss = .5*(result-torch.tensor(y)).square().sum() / (len(x)*x.shape[1])
    grads = torch.autograd.grad(loss,(*values,x,first,*history))
    tensors = [g.detach().numpy() for g in grads]
    return result.detach().numpy(),tensors[:5],tensors[5],tensors[6],np.stack(tensors[7:])


def matrix_probe():
    rng = np.random.default_rng(SEED)
    xs = rng.normal(0,.4,(6,2,2))
    start = rng.normal(0,.2,(2,3))
    target = rng.normal(0,.3,(6,2,2))
    params = [rng.normal(0,.24,shape) for shape in ((2,3),(3,3),(3,),(3,2),(2,))]
    records = {}
    for activation in ('linear','tanh'):
        state, incoming, outputs = forward(xs,start,params,activation)
        reference_grads = None
        rows = []
        for chunk in (6,3,1):
            grads,dx,dh0,dh = reverse(xs,target,state,incoming,outputs,params,activation,chunk)
            a,ag,ax,ah0,ah = auto_reference(xs,target,start,params,activation,chunk)
            errors = [np.max(np.abs(p-q)) for p,q in zip([outputs,*grads,dx,dh0,dh],[a,*ag,ax,ah0,ah])]
            frozen = {t:state[t] for t in range(chunk,len(xs),chunk)}
            finite_error = 0.
            for index,param in enumerate(params):
                for cell in np.ndindex(param.shape):
                    copies = [p.copy() for p in params]
                    sensitivities = []
                    for shift in (1e-6,-1e-6):
                        copies[index][cell] = param[cell]+shift
                        o = forward(xs,start,copies,activation,frozen)[-1]
                        sensitivities.append(.5*np.square(o-target).sum()/(len(xs)*xs.shape[1]))
                    finite = (sensitivities[0]-sensitivities[1])/2e-6
                    finite_error = max(finite_error,abs(finite-grads[index][cell]))
            if reference_grads is None:
                reference_grads = grads
            rows.append(dict(chunk=chunk, autograd_max=float(max(errors)),finite_difference_max=float(finite_error),
                             forward_abserr=float(errors[0]), recurrent_gradient_norm=float(np.linalg.norm(grads[1])),
                             recurrent_delta_from_full=float(np.linalg.norm(grads[1]-reference_grads[1])),
                             local_state_gradient_norms=np.linalg.norm(dh.reshape(len(xs),-1),axis=1).tolist()))
        records[activation] = rows
    return dict(length=6,batch=2,parameter_coordinates=sum(p.size for p in params),strategies=records)


def sensitivity(gain=.9, keep=.6, steps=8):
    """同一固定隐轨迹上，b_t=1、c_t=gain 时末状态对 w 的导数。"""
    # 解析精确枚举，及独立随机重复，用于区别期望与样本均值。
    full = sum(gain**lag for lag in range(steps))
    fixed = [dict(steps=k, derivative=sum(gain**lag for lag in range(k))) for k in range(1,steps+1)]
    exact_mean = exact_second = 0.
    for bits in product((0,1),repeat=steps-1):
        value = 1.
        for bit in bits:
            value = 1+gain*bit*value/keep
        probability = keep**sum(bits)*(1-keep)**(len(bits)-sum(bits))
        exact_mean += value*probability
        exact_second += value**2*probability
    rng = np.random.default_rng(SEED+1)
    count = 40000
    estimate = np.ones(count)
    lifetime = np.ones(count,dtype=int)
    for _ in range(steps-1):
        survives = rng.random(count)<keep
        estimate = 1+gain*survives*estimate/keep
        lifetime = 1+survives*lifetime
    stderr = estimate.std(ddof=1)/math.sqrt(count)
    return dict(gain=gain,keep=keep,steps=steps,full=full,fixed=fixed,outcomes=2**(steps-1),
                exact_mean=exact_mean,exact_std=math.sqrt(max(0.,exact_second-exact_mean**2)),
                empirical_mean=float(estimate.mean()),empirical_std=float(estimate.std(ddof=1)),
                standard_error=float(stderr),empirical_max=float(estimate.max()),
                mean_path_steps=float(lifetime.mean()),theory_path_steps=sum(keep**j for j in range(steps)),
                draws=count)


def spectrum():
    angle = .5
    q = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    vec = np.array([.7,1.1])
    cases = [('decay',.8,.45),('growth',1.15,.72),('tie',.85,-.85)]
    rows = []
    for mode,a,b in cases:
        matrix = q @ np.diag([a,b]) @ q.T
        for step in (0,1,2,4,8,16,32):
            m = np.linalg.matrix_power(matrix,step)
            transformed = m @ vec
            rows.append(dict(mode=mode,steps=step,first=a,other=b,norm=float(np.linalg.norm(transformed)),
                             abs_cos=float(abs(q[:,0]@transformed)/np.linalg.norm(transformed)),
                             eigenvector_error=float(np.max(np.abs(m@q[:,0]-a**step*q[:,0])))))
    shear = np.array([[.8,3.],[0,.8]])
    nonnormal=[dict(steps=k,operator_norm=float(np.linalg.norm(np.linalg.matrix_power(shear,k),2)))
               for k in (0,1,2,4,8,16,32,64)]
    return dict(symmetric=rows,nonnormal=nonnormal)


def delayed_signal():
    length = 20
    gain = .97
    initial = .05
    observations = torch.tensor([1.,-1.],dtype=torch.float64)
    values = []
    for chunk in (1,5,10,20):
        w = torch.tensor(initial,dtype=torch.float64,requires_grad=True)
        curve = []
        first_gradient = None
        for update in range(61):
            state = torch.zeros_like(observations)
            for t in range(length):
                if t and t%chunk==0:
                    state = state.detach()
                frame = observations if t==0 else torch.zeros_like(observations)
                state = gain*state+w*frame
            loss = .5*(state-observations).square().mean()
            if update % 5==0:
                curve.append(dict(update=update, loss=float(loss.detach())))
            if update==60:
                break
            gradient, = torch.autograd.grad(loss,w)
            if first_gradient is None:
                first_gradient = float(gradient)
            with torch.no_grad():
                w.sub_(.25*gradient)
        values.append(dict(chunk=chunk,first_gradient=first_gradient,final_weight=float(w.detach()),curve=curve))
    return dict(length=length,gain=gain,initial_weight=initial,updates=60,runs=values)


def window_update(model,x,y,span):
    """同一更新组内逐段反传并释放图，全部梯度累加完才更新。"""
    state = model.begin_state(len(x))
    loss_sum = 0.
    for start in range(0,x.size(1),span):
        logits,state = model(x[:,start:start+span],state.detach())
        labels = y[:,start:start+span].T.reshape(-1)
        loss = F.cross_entropy(logits,labels,reduction='sum')
        (loss/y.numel()).backward()
        loss_sum += float(loss.detach())
    norm = scratch.clipped_sgd(model.params,1.,1.)
    return loss_sum,norm


def character_study(train, validation, vocab, epochs):
    # 顺序分区两批拼接成一个更新组。跨度变化时输入、权重初值、步数都相同。
    values = []
    for span in (5,10,35,70):
        net = scratch.ScratchRNN(len(vocab),scratch.Config(hidden=64))
        loader = scratch.data.SeqDataLoader(train,vocab,32,35,seed=scratch.LOADER_SEED)
        counter = 0
        trend = []
        for epoch in range(1,epochs+1):
            iterator = iter(loader)
            total = 0.
            tokens = 0
            peak = 0.
            for (x0,y0),(x1,y1) in zip(iterator,iterator):
                if not torch.equal(y0[:,-1],x1[:,0]):
                    raise AssertionError('同行没有对齐到连续批')
                x = torch.cat((x0,x1),dim=1)
                y = torch.cat((y0,y1),dim=1)
                loss,grad = window_update(net,x,y,span)
                total += loss
                tokens += y.numel()
                peak = max(peak,grad)
                counter += 1
            if tokens!=8960:
                raise AssertionError('当前字符对照每轮应有四组完整组')
            if epoch==1 or epoch%5==0 or epoch==epochs:
                trend.append(dict(epoch=epoch,updates=counter,tokens=tokens,peak_grad=peak,online=math.exp(total/tokens),
                                  validation=scratch.evaluate(net,validation)))
        values.append(dict(span=span,updates=counter,history=trend))
    return dict(train_chars=len(train),validation_chars=len(validation),hidden=64,batch=32,update_group=70,runs=values)


def run(gain,keep,steps,epochs,download):
    raw = scratch.data.preprocess.checked_bytes(download)
    folds,vocab = scratch.fold_data(raw)
    return dict(matrix=matrix_probe(),random=[sensitivity(gain,p,steps) for p in sorted(set((keep,.8)))],
                spectra=spectrum(),delay=delayed_signal(),characters=character_study(folds[0],folds[1],vocab,epochs))


def show(result):
    for name,rows in result['matrix']['strategies'].items():
        print(name,'完整及截断误差',[(row['chunk'],row['autograd_max'],row['finite_difference_max']) for row in rows])
    for q in result['random']:
        print(f"保留概率 {q['keep']:g}，完整 {q['full']:.6f}，期望 {q['exact_mean']:.6f}，标准差 {q['exact_std']:.6f}")
    for row in result['delay']['runs']:
        print(f"延迟实验 K={row['chunk']}，首梯度 {row['first_gradient']:.6f}，末损失 {row['curve'][-1]['loss']:.6g}")
    for row in result['characters']['runs']:
        print(f"字符跨度 {row['span']}，更新 {row['updates']}，验证 PPL {row['history'][-1]['validation']['perplexity']:.6f}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--guided',action='store_true')
    cli.add_argument('--record',action='store_true')
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--epochs',type=int,default=DEFAULT_EPOCHS)
    cli.add_argument('--gain',type=float,default=.9)
    cli.add_argument('--keep',type=float,default=.6)
    cli.add_argument('--steps',type=int,default=8)
    args = cli.parse_args()
    if args.epochs<=0 or not 2<=args.steps<=12:
        cli.error('epochs 须为正整数，steps 须在2至12之间')
    if not .01<=args.keep<=1 or not 0<=args.gain<=2:
        cli.error('本实验 keep 须在 [0.01,1]，gain 须在 [0,2]')
    if args.record and (args.gain,args.keep,args.steps,args.epochs)!=(.9,.6,8,DEFAULT_EPOCHS):
        cli.error('只记录默认参数')
    torch.set_num_threads(1)
    result = run(args.gain,args.keep,args.steps,args.epochs,args.download)
    payload = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.record:
        scratch.save(REPORT,payload)
    if args.guided:
        show(result)
    else:
        print(payload)


if __name__=='__main__':
    main()
