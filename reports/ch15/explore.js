"use strict"

// 滑块读取存档里的实验读数，不需要网络，也不在浏览器内训练。
function explore(n, records, alt, local) {
  const byId = id => document.getElementById(id)
  const slider = byId("adjust")
  const d = records[alt ? 1 : 0]
  const pct = v => (v*100).toFixed(1)+"%"
  const controls = [
    ["移动影评长度上限", 7, alt ? 1 : 3],
    ["对照同一句的好评概率", 2, 2],
    ["在短评中移动窗口", (d.windows || []).length-1, d.top],
    ["逐题检查前提与假设", 2, 0],
    ["选择热图中的假设词", (d.right || []).length-1, 3],
    ["查看原文里每个词的起止概率", (d.passage || []).length-1, 4],
    ["按真实类别读混淆矩阵", 2, 2]
  ]
  const [title, max, start] = controls[n-1]
  byId("control").textContent = (local ? "默认存档 · " : "")+title
  Object.assign(slider, {min:0, max, step:1, value:start})
  slider.oninput = () => {
    const k = Number(slider.value)
    let amount, note
    switch(n) {
      case 1: {
        const item = d.stats[k]
        amount = item.width+" 词"
        note = d.train+" 条中，"+item.cut+" 条要截断。矩阵保留 "+item.kept+" 个原词（"+pct(item.kept/d.total)+"），填充占 "+pct(item.padding/(d.train*item.width))+"。"
        break
      }
      case 2: {
        amount = "第 "+(k+1)+" 条"
        note = d.reviews[k]+"\n双向 "+pct(records[0].prob[k])+"，单向 "+pct(records[1].prob[k])+"。这些是短评的好评概率。"
        break
      }
      case 3: {
        amount = "起点 "+(k+1)
        note = "窗口 “"+d.windows[k]+"” 的响应为 "+d.response[k].toFixed(3)+"。"+(d.top===k ? "这个值被保留下来。" : "本通道的最大值在第 "+(d.top+1)+" 个起点。")+"整条短评的好评概率为 "+pct(d.prob[2])+"。"
        break
      }
      case 4: {
        const x = d.examples[k]
        amount = "第 "+(k+1)+" 题"
        note = x.p+" → "+x.h+"\n"+d.labels[x.label]+"。"+x.why
        break
      }
      case 5: {
        amount = d.right[k]
        const row = d.attention[k]
        const order = d.left.map((word,i)=>({word, i, weight:row[i]})).sort((a,b)=>b.weight-a.weight)
        note = alt ? "每个有效位置都得到 1/8 的权重。替换只发生在评估时。" :
          "权重最高的两个前提位置为 "+order.slice(0,2).map(r=>"第 "+(r.i+1)+" 个 "+r.word+"（"+pct(r.weight)+"）").join("、")+"。"
        note += "本行权重和为 "+row.reduce((a,b)=>a+b,0).toFixed(3)+"。"
        break
      }
      case 6: {
        amount = "下标 "+k
        note = "原词 "+d.passage[k]+"。作为起点的概率 "+pct(d.prob[0][k])+"，作为终点的概率 "+pct(d.prob[1][k])+"。本次抽出的片段是 “"+d.answer+"”。"
        break
      }
      case 7: {
        amount = d.labels[k]
        const row = d.history[d.history.length-1].confusion[k]
        const hits = records.map(r=>r.history[r.history.length-1].confusion[k][k])
        note = "300 对真实"+d.labels[k]+"中，模型判为"+d.labels.map((word,i)=>word+" "+row[i]+" 对").join("、")+"。\n这一类只训练分类头答对 "+hits[1]+" 对，微调后答对 "+hits[0]+" 对。"
        break
      }
    }
    slider.setAttribute("aria-valuetext",amount)
    byId("amount").textContent = amount
    byId("result").textContent = note
  }
  slider.oninput()
}
