"""从正式 JSON 构建第 11 章的 22 幅实验图。"""
import json
from itertools import cycle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'reports/ch11'
COLORS = ['#197987','#bf6b30','#41658e','#6f537f','#456e42','#a34858','#666f78','#93843f']


def read(n):
    return json.loads((ROOT/f'11_{n}_metrics.json').read_text(encoding='utf8'))


def setup(x,y):
    fig,ax=plt.subplots(figsize=(6.15,3.65))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    return fig,ax


def save(fig,name):
    fig.tight_layout()
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=165)
    plt.close(fig)


def lines(series,name,x,y,*,log=False):
    fig,ax=setup(x,y)
    for (label,values),color in zip(series.items(),cycle(COLORS)):
        a=np.asarray(values)
        if log:
            a=np.maximum(a,1e-24)
        ax.plot(np.arange(len(a)),a,label=label,color=color,linewidth=1.65)
    if log:
        ax.set_yscale('log')
    ax.legend(frameon=False,ncol=2 if len(series)>3 else 1)
    save(fig,name)


def bars(labels,values,name,y,*,log=False):
    fig,ax=setup('',y)
    rect=ax.bar(labels,values,color=COLORS[:len(labels)],width=.6)
    if log:
        ax.set_yscale('log')
    ax.bar_label(rect,fmt='%.3g',padding=4,fontsize=9)
    ax.margins(y=.2)
    save(fig,name)


def losses(rows):
    return {key:row['loss'] for key,row in rows.items()}


def main():
    font=Path(r'C:\Windows\Fonts\msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':10,'axes.unicode_minus':False})
    (ROOT/'figures').mkdir(exist_ok=True)
    d=read(1)
    g=d['generalization']
    fig,ax=setup('输入坐标','回归值')
    ax.scatter(g['train_x'],g['train_y'],s=20,color='#78818a',label='训练样本')
    ax.plot(g['test_x'],g['truth'],color='#21292c',label='正弦真值')
    for (key,row),color in zip(g['models'].items(),COLORS):
        ax.plot(g['test_x'],row['curve'],label=key+' 次',color=color,linestyle='--')
    ax.legend(frameon=False,ncol=2)
    save(fig,'11_1_generalization')
    m={k:[abs(v[1]) for v in path] for k,path in d['landscapes']['paths'].items()}
    lines({'零初值':m['exact'],'轻微扰动':m['perturbed']},'11_1_saddle','更新','负曲率坐标绝对值')

    d=read(2)
    bars(['特征值 1','特征值 2','特征值 3'],d['properties']['eigenvalues'],'11_2_hessian','曲率')
    fig,ax=setup('x','y')
    state=d['projection']
    path=np.asarray(state['path'])
    span=np.linspace(-3.2,3.2,200)
    ax.plot(span,(1-span)/2,color=COLORS[1],label='约束直线')
    ax.plot(path[:,0],path[:,1],marker='.',color=COLORS[0],label='投影梯度')
    ax.scatter(*state['minimizer'],marker='*',s=85,color=COLORS[2],label='解析最优点')
    ax.legend(frameon=False)
    save(fig,'11_2_projection')

    d=read(3)
    names={'gd':'梯度下降','diagonal':'对角缩放','newton':'Newton'}
    series={f'{names[k]}・{label}':values['loss'] for scheme,label in [('axis','原轴'),('rotation','旋转')]
            for k,values in d['geometry'][scheme].items() if k!='newton' or scheme=='axis'}
    lines(series,'11_3_paths','更新','二次目标值',log=True)
    lines({f'步长 {k}':v for k,v in d['one_dimensional'].items()},'11_3_rates','更新','参数 x')

    d=read(4)
    names={'constant':'常数','exponential':'指数','inverse_sqrt':'逆根号'}
    lines({names[k]:v for k,v in d['distances'].items()},'11_4_schedules','更新','平均到原点距离',log=True)
    lines({'轮内重排':d['sampling']['shuffle'],'有放回':d['sampling']['replacement']},
          '11_4_sampling','更新','平均参数平方误差',log=True)

    d=read(5)
    bars(['逐格点积','逐列矩阵向量','整块矩阵乘法'],[r['milliseconds'] for r in d['timing'].values()],
         '11_5_vectorized','64 × 64 矩阵耗时（毫秒）',log=True)
    fig,axes=plt.subplots(1,2,figsize=(6.45,3.65))
    for ax,group,labels,title in [(axes[0],d['same_epochs'],list(d['same_epochs']),'固定三轮'),
                                  (axes[1],d['controlled'],['主方案','小批','低率','放回'],'固定 250 步')]:
        values=[row['trace'][-1]['validation'] for row in group.values()]
        ax.bar(labels,values,color=COLORS[:len(labels)])
        ax.set_title(title)
        ax.set_ylim(0,1.)
        ax.set_ylabel('验证 MSE')
    save(fig,'11_5_batches')

    d=read(6)
    geom=losses(d['geometry'])
    lines({'SGD':geom['sgd'],'动量 0.8':geom['momentum'],'动量 0.95':geom['large_beta']},
          '11_6_bowl','更新','二次损失',log=True)
    eig=d['spectrum']['eigenvalues']
    track=d['spectrum']['paths']['inertia']
    lines({f'λ={item:g}':[v[i] for v in track] for i,item in enumerate(eig)},'11_6_spectrum','更新','动量下的谱坐标')

    d=read(7)
    fig,ax=setup('更新步','实际增量幅度')
    centers=np.arange(len(d['sparse']))
    for index,label in enumerate(('频繁坐标','罕见坐标')):
        ax.bar(centers+(index-.5)*.34,[row['delta'][index] for row in d['sparse']],
               width=.32,label=label,color=COLORS[index])
    ax.set_xticks(centers,[str(row['step']) for row in d['sparse']])
    ax.legend(frameon=False)
    save(fig,'11_7_sparse')
    lines({'原轴':d['geometry']['axis']['loss'],'旋转':d['geometry']['rotation']['loss']},
          '11_7_rotation','更新','二次损失',log=True)

    d=read(8)
    lines({f'γ={k}':[a['square_mean'] for a in v] for k,v in d['forgetting'].items()},
          '11_8_memory','步索引','平方梯度的历史')
    lines({'原轴':d['geometry']['axis']['loss'],'旋转':d['geometry']['rotation']['loss']},
          '11_8_rotation','更新','二次损失',log=True)

    d=read(9)
    state=d['first']
    bars(['梯度历史 0','梯度历史 1','增量历史 0','增量历史 1'],state['s']+state['u'],
         '11_9_state','首次状态',log=True)
    lines(losses(d['geometry']),'11_9_bowl','更新','二次损失',log=True)

    d=read(10)
    lines({'原始一阶矩':[r['raw'] for r in d['bias']],
           '校正一阶矩':[r['corrected'] for r in d['bias']]},'11_10_bias','观测索引','梯度矩')
    fig,ax=setup('更新','参数位置')
    for (key,rows),color in zip(d['counterexample']['paths'].items(),COLORS):
        ax.plot([r['step'] for r in rows],[r['position'] for r in rows],label=key,color=color)
    ax.axhline(-1,color='#222222',linestyle=':',label='平均目标最优点')
    ax.legend(frameon=False)
    save(fig,'11_10_yogi')

    d=read(11)
    labels={'constant':'固定 0.18','constant_low':'固定 0.06','multistep':'分段',
            'poly_1':'多项式 1','poly_2':'多项式 2','cosine':'余弦','warm_2':'预热 2','warm_4':'预热 4'}
    lines({labels[k]:d['rates'][k] for k in ('constant','multistep','poly_1','poly_2','cosine','warm_2','warm_4')},
          '11_11_rates','轮索引（从 0）','学习率')
    lines({labels[k]:[r['validation_accuracy'] for r in v['epochs']] for k,v in d['models'].items()},
          '11_11_vision','轮索引（从 0）','验证准确率')


if __name__=='__main__':
    main()
