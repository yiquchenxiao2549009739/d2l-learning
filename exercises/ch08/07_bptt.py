"""8.7 综合练习：手工倒序累加共享参数梯度，并核对 detach。"""
import math

import torch


def main():
    xs=[1.0,-.4,.7,.2]
    targets=[.1,-.2,.1,.6]
    a,w,v=.8,.5,1.2
    t_count=len(xs)
    states=[0.]
    for x in xs:
        state=None  # TODO 1：计算当前输入与旧状态的线性递推。
        if state is None:
            print('先完成 TODO 1，记下四个时间步的状态。')
            return
        states.append(state)
    outputs=None  # TODO 2：使用读出权重逐步计算预测。
    dy=None  # TODO 3：写出半均方误差对每个输出的导数。
    if outputs is None or dy is None:
        print('完成 TODO 2–3，核对输出和均值损失的分母。')
        return
    assert len(outputs)==len(dy)==4 and abs(outputs[0]-.6)<1e-12
    for window in (4,2):
        dw=dv=carry=0.
        for t in range(t_count-1,-1,-1):
            local_dv=None  # TODO 4：取当前时刻对共享输出权重的贡献。
            dh=None  # TODO 5：将当前读出的梯度与下一步传回的梯度相加。
            local_dw=None  # TODO 6：当前隐状态对输入权重的局部贡献。
            prior=None  # TODO 7：把合并后的状态梯度传往前一状态。
            if any(item is None for item in (local_dv,dh,local_dw,prior)):
                print('完成 TODO 4–7，先写出完整的倒序链式法则。')
                return
            dv+=local_dv
            dw+=local_dw
            carry=None  # TODO 8：当边界阻止传播时将 prior 置零，否则接着传。
            if carry is None:
                print('完成 TODO 8，识别两段之间的状态分离点。')
                return

        wt=torch.tensor(w,dtype=torch.float64,requires_grad=True)
        vt=torch.tensor(v,dtype=torch.float64,requires_grad=True)
        h=wt.new_zeros(())
        loss=wt.new_zeros(())
        for t,(x,y) in enumerate(zip(xs,targets)):
            if t and t%window==0:
                h=h.detach()
            h=a*h+wt*x
            loss=loss+.5*(vt*h-y)**2/t_count
        reference=torch.autograd.grad(loss,(wt,vt))
        assert math.isclose(dw,float(reference[0]),rel_tol=1e-12)
        assert math.isclose(dv,float(reference[1]),rel_tol=1e-12)
        print(f'跨度{window}  dw={dw:.9f}  dv={dv:.9f}')


if __name__=='__main__':
    main()
