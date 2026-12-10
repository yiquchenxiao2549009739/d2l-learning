"""按 8.6 指标重绘形状、训练、过拟合、耗时和闭环对照。"""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt

REPORT=ROOT/'reports/ch08'
FIGURES=REPORT/'figures'
BLUE, ORANGE, GREEN='#28638b','#be5b35','#168075'


def finish(fig,name):
    fig.savefig(FIGURES/f'8_6_{name}.png',dpi=180)
    plt.close(fig)


def shape_route():
    fig,ax=plt.subplots(figsize=(9,3),layout='constrained')
    ax.set(xlim=(0,12),ylim=(0,4))
    ax.axis('off')
    parts=[(1.35,'字符 ID','(32, 35)'),(4.45,'转置后独热','(35, 32, 28)'),
           (7.6,'循环层隐状态','(35, 32, 128)'),(10.75,'展平并投影','(1120, 28)')]
    for i,(x,name,shape) in enumerate(parts):
        color=GREEN if i==2 else BLUE
        ax.text(x,2.9,name,ha='center',color=color,weight='bold')
        ax.text(x,1.95,shape,ha='center',va='center',color=color,fontsize=13,
                bbox=dict(boxstyle='round,pad=.45',fc='#edf5f7',ec=color))
        if i:
            ax.annotate('',(x-1.02,1.95),(parts[i-1][0]+1.01,1.95),
                        arrowprops=dict(arrowstyle='->',color='#75919e'))
    ax.annotate('另返回末状态 (1, 32, 128)',(7.6,1.6),(7.6,.62),ha='center',color=GREEN,
                arrowprops=dict(arrowstyle='<-',color=GREEN))
    finish(fig,'shapes')


def learning(history, name, log=False):
    fig,ax=plt.subplots(figsize=(8.75,3.45),layout='constrained')
    for key,label,color in [('train','冻结训练',BLUE),('validation','冻结验证',ORANGE)]:
        ax.plot([row['epoch'] for row in history],[row[key]['perplexity'] for row in history],
                'o-',color=color,markersize=3,label=label)
    if log:
        ax.set_yscale('log')
    ax.set(xlabel='轮数',ylabel='字符困惑度' + ('（对数刻度）' if log else ''))
    ax.legend()
    ax.grid(alpha=.23)
    finish(fig,name)


def timing(result):
    fig,ax=plt.subplots(figsize=(8.75,3.5),layout='constrained')
    names=list(result['devices'])
    for i,(name,label,color) in enumerate([('manual','手写循环',ORANGE),('framework','nn.RNN',BLUE)]):
        values=[result['devices'][d][name]['median_ms'] for d in names]
        positions=[j+(.32*i-.16) for j in range(len(names))]
        bars=ax.bar(positions,values,width=.28,color=color,label=label)
        ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.set_xticks(range(len(names)),[d.upper() for d in names])
    ax.set(ylabel='每批前向和反向毫秒数')
    ax.set_ylim(0,1.24*max(r[k]['median_ms'] for r in result['devices'].values()
                          for k in ('manual','framework')))
    ax.legend()
    ax.grid(axis='y',alpha=.22)
    finish(fig,'timing')


def forecast(rows):
    fig,ax=plt.subplots(figsize=(8.75,3.5),layout='constrained')
    for key,name,color in [('rnn','RNN 四步窗口',BLUE),('mlp','8.1 MLP 四步窗口',ORANGE)]:
        h=rows[key]['closed_test']
        ax.plot([r['horizon'] for r in h],[r['rmse'] for r in h],'o-',color=color,label=name)
    ax.set_xscale('log',base=2)
    ax.set_xticks([1,4,16,64],['1','4','16','64'])
    ax.set(xlabel='从共同起点闭环预测的步长',ylabel='测试 RMSE')
    ax.grid(alpha=.23)
    ax.legend()
    finish(fig,'forecast')


if __name__=='__main__':
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':11,'axes.unicode_minus':False})
    metrics=json.loads((REPORT/'8_6_metrics.json').read_text(encoding='utf-8'))
    bench=json.loads((REPORT/'8_6_benchmark.json').read_text(encoding='utf-8'))
    FIGURES.mkdir(parents=True,exist_ok=True)
    shape_route()
    learning(metrics['formal']['history'],'training')
    learning(metrics['overfit']['history'],'overfit',log=True)
    timing(bench)
    forecast(metrics['regression']['models'])
