"""用保存的实验指标生成第 10 章手册配图。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


REPORT = Path(__file__).resolve().parents[1] / 'reports/ch10'
BLUE, TEAL, GOLD, GREY = '#26648b', '#147e83', '#a66426', '#758894'


def record(n):
    return json.loads((REPORT/f'10_{n}_metrics.json').read_text(encoding='utf8'))


def save(fig,name):
    fig.tight_layout()
    fig.savefig(REPORT/'figures'/f'{name}.png',dpi=165)
    plt.close(fig)


def heats(series,name,*,x='键位置',y='查询位置',unit=False):
    fig,axes = plt.subplots(1,len(series),figsize=(6.1,3.4),squeeze=False)
    maximum = 1. if unit else max(np.asarray(a).max() for _,a in series)
    for ax,(title,matrix) in zip(axes[0],series):
        graphic = ax.imshow(matrix,aspect='auto',cmap='viridis',vmin=0 if not name.endswith('encoding') else -1,
                            vmax=maximum,interpolation='nearest')
        ax.set_title(title)
        ax.set_xlabel(x)
    axes[0,0].set_ylabel(y)
    fig.colorbar(graphic,ax=list(axes[0]),fraction=.042,pad=.025)
    fig.subplots_adjust(left=.13,right=.88,bottom=.16,top=.88,wspace=.31)
    fig.savefig(REPORT/'figures'/f'{name}.png',dpi=165)
    plt.close(fig)


def bars(labels,values,label,name):
    fig,ax = plt.subplots(figsize=(6.1,3.4))
    rect = ax.bar(labels,values,color=[TEAL,BLUE,GOLD,GREY][:len(values)],width=.57)
    ax.set_ylabel(label)
    ax.set_ylim(top=max(values)*1.23)
    ax.bar_label(rect,fmt='%.3g',padding=4)
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)
    save(fig,name)


def translation_chart(models,labels,name):
    fig,axes = plt.subplots(1,2,figsize=(6.4,3.6))
    rows = list(models.values())
    for ax,data,label in zip(axes,
                            [[v['history'][-1]['validation']['perplexity'] for v in rows],
                             [v['training_seconds'] for v in rows]],['验证困惑度','训练循环（秒）']):
        rect = ax.bar(labels,data,color=[TEAL,BLUE,GOLD,GREY][:len(rows)],width=.61)
        ax.set_ylabel(label)
        ax.set_ylim(top=max(data)*1.22)
        ax.bar_label(rect,fmt='%.3g',padding=3,fontsize=8)
    save(fig,name)


def main():
    path = Path(r'C:\Windows\Fonts\msyh.ttc')
    font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(path)).get_name(),
                         'font.size':10,'axes.unicode_minus':False})
    (REPORT/'figures').mkdir(exist_ok=True)
    d = record(1)
    heats([('两条查询',d['lookup_weights'])],'10_1_lookup')
    heats([('随机评分归一化',d['random_heatmap'])],'10_1_random')

    d = record(2)
    fig,ax = plt.subplots(figsize=(6.1,3.6))
    ax.scatter(d['train_x'],d['train_y'],s=10,color=GREY,alpha=.6,label='训练观测')
    ax.plot(d['test_x'],d['truth'],color='#252b32',label='无噪声函数')
    ax.plot(d['test_x'],d['fixed_prediction'],color=TEAL,label='验证选带宽')
    ax.plot(d['test_x'],d['learned']['query_dependent']['prediction'],'--',color=GOLD,label='查询依赖带宽')
    ax.axhline(d['mean'],color=BLUE,linestyle=':',label='训练均值')
    ax.set_xlabel('查询坐标')
    ax.set_ylabel('输出')
    ax.legend(frameon=False,ncol=2)
    save(fig,'10_2_curve')
    heats([('固定带宽',d['fixed_weights']),('学习带宽',d['learned']['global']['weights'])],
          '10_2_weights',x='排序后的训练键',y='验证外的查询网格索引')

    d = record(3)
    heats([('加性',d['additive']),('缩放点积',d['dot'])],'10_3_methods')
    fig,ax = plt.subplots(figsize=(6.1,3.4))
    dims = [z['width'] for z in d['variance']]
    for key,label,color in [('raw','原始点积',GOLD),('scaled','除以根号维度',TEAL)]:
        ax.plot(dims,[z[key] for z in d['variance']],'o-',label=label,color=color)
    ax.set_xscale('log',base=2)
    ax.set_yscale('log')
    ax.set_xticks(dims,list(map(str,dims)))
    ax.set_xlabel('查询与键的宽度')
    ax.set_ylabel('样本方差')
    ax.legend(frameon=False)
    save(fig,'10_3_variance')

    d = record(4)
    heats([('生成对齐',d['attention']['weights'])],'10_4_alignment',x='源词位置（含 EOS）',y='解码步索引')
    translation_chart(d['models'],['加性\nGRU','固定\nGRU','加性\nLSTM','点积\nGRU'],'10_4_training')

    d = record(5)
    heats([(f'头 {i}',m) for i,m in enumerate(d['equivalence']['attention'])],'10_5_heads')
    heats([('验证集的平均权重',d['models']['2']['weights'])],'10_5_retrieval',y='头索引',unit=True)

    d = record(6)
    heats([('正弦与余弦',d['algebra']['plot'])],'10_6_encoding',x='特征维',y='词元位置',unit=True)
    bars(['无位置','正弦','学习表'],[v['test'] for v in d['models'].values()],'测试准确率','10_6_order')

    d = record(7)
    info = d['verification']
    own = [a[0] + [0.]*(len(info['decoder_self'])-len(a[0])) for a in info['decoder_self']]
    cross = [a[0]+[0.]*(10-len(a[0])) for a in info['decoder_cross']]
    heats([('自注意力 · 头 0',own),('跨注意力 · 头 0',cross)],'10_7_masks',y='生成步索引')
    translation_chart(d['models'],['2 层','1 层','3 层'],'10_7_depth')


if __name__ == '__main__':
    main()
