"""16.3 独立进程中的 CPU 续训。只读取本课生成的张量和优化器状态。"""
import json
import sys
import torch


def initialize():
    torch.set_num_threads(1)
    model = torch.nn.Linear(1,1,bias=False,dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
    opt = torch.optim.SGD(model.parameters(),lr=.025,momentum=.8)
    return model,opt


def train(model, opt, steps):
    x = torch.arange(1,6,dtype=torch.float64).reshape(-1,1)
    trace = []
    for _ in range(steps):
        loss = ((model(x)-4*x)**2).mean()/2
        opt.zero_grad()
        loss.backward()
        opt.step()
        trace.append(model.weight.item())
    return trace


def restart(path, restore):
    bundle = torch.load(path,map_location="cpu",weights_only=True)
    model,opt = initialize()
    model.load_state_dict(bundle["model"])
    if restore:
        opt.load_state_dict(bundle["optimizer"])
    return train(model,opt,12-bundle["step"])


if __name__=="__main__":
    print(json.dumps(restart(sys.argv[1],sys.argv[2]=="1")))
