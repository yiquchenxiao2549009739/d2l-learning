"""由 8.5 默认指标重绘训练、候选、裁剪与采样四幅图。"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt

REPORT = ROOT/'reports/ch08'
FIGURES = REPORT/'figures'
BLUE, ORANGE, GREEN = '#28628d', '#b75833', '#178373'


def finish(fig, name):
    fig.savefig(FIGURES/f'8_5_{name}.png',dpi=180)
    plt.close(fig)


def formal(rows):
    fig, ax = plt.subplots(figsize=(8.9,3.55),layout='constrained')
    for (mode,label,color) in [('sequential','顺序',BLUE),('random','随机',ORANGE)]:
        hist = rows[mode]['history']
        for field,label2,line in [('frozen_train','冻结训练','--'),('validation','验证','-')]:
            ax.plot([r['epoch'] for r in hist],[r[field]['perplexity'] for r in hist],
                    line, color=color, linewidth=1.7, label=f'{label} · {label2}')
    ax.set(xlabel='轮数',ylabel='字符困惑度')
    ax.grid(alpha=.22)
    ax.legend(ncol=2)
    finish(fig,'training')


def candidates(rows):
    keys = ['baseline','hidden_128','steps_20','lr_2','epochs_40','embedding_12','relu']
    labels = ['基线','宽度128','时间步20','学习率2','40轮','12维嵌入','ReLU']
    values = [rows[key]['history'][-1]['validation']['perplexity'] for key in keys]
    fig, ax = plt.subplots(figsize=(8.9,3.5),layout='constrained')
    bars = ax.bar(labels,values,color=[BLUE,BLUE,GREEN,GREEN,GREEN,ORANGE,BLUE])
    ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.set(ylabel='末轮验证困惑度',ylim=(0,20))
    ax.grid(axis='y',alpha=.24)
    finish(fig,'candidates')


def clipping(rows):
    keys = ['baseline','no_clip','stress_tanh','stress_tanh_no_clip']
    labels = ['1 / 裁剪','1 / 未裁剪','8 / 裁剪','8 / 未裁剪']
    colors = [BLUE,ORANGE,BLUE,ORANGE]
    fig, axs = plt.subplots(1,2,figsize=(8.9,3.55),layout='constrained')
    for ax, values, ylabel in [
        (axs[0],[rows[k]['max_grad'] for k in keys],'裁剪前梯度峰值'),
        (axs[1],[rows[k]['history'][-1]['validation']['perplexity'] for k in keys],'验证困惑度'),
    ]:
        positions = list(range(len(labels)))
        ax.scatter(positions,values,c=colors,s=44)
        ax.set(xlabel='SGD 学习率和配置',ylabel=ylabel,yscale='log')
        ax.set_xticks(positions,labels)
        ax.grid(axis='y',alpha=.25)
    finish(fig,'clipping')


def decoding():
    import math
    fig,ax=plt.subplots(figsize=(8.9,3.2),layout='constrained')
    p=[.5,.3,.2]
    labels=['a','b','c']
    for i, (alpha,color) in enumerate([(1,BLUE),(2,GREEN),(4,ORANGE)]):
        powered=[x**alpha for x in p]
        ax.bar([x+(i-1)*.23 for x in range(3)], [x/math.fsum(powered) for x in powered],
               width=.22,color=color,label=f'α={alpha}')
    ax.set_xticks(range(3),labels)
    ax.set(xlabel='候选字符',ylabel='用于采样的概率',ylim=(0,1))
    ax.legend()
    finish(fig,'sampling')


if __name__ == '__main__':
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':11,'axes.unicode_minus':False})
    result = json.loads((REPORT/'8_5_metrics.json').read_text(encoding='utf-8'))
    FIGURES.mkdir(parents=True,exist_ok=True)
    formal(result['formal'])
    candidates(result['validation_runs'])
    clipping(result['validation_runs'])
    decoding()
