"use strict"

// 滑块只读归档数据，或按讲义公式演算。整张实验图仍由 Python 生成。
function explore(n, records, alt, local) {
  const d = records[alt ? 1 : 0]
  const byId = id => document.getElementById(id)
  const slider = byId("adjust")
  const three = x => x.toFixed(3)
  const pct = x => (100*x).toFixed(1)+"%"
  const controls = [
    ["改变 milk 的原始分数", -3, 4, d.scores?.[2]],
    ["试算一个负例的分数", -4, 4, 0],
    ["移动中心词", 0, 4, 2],
    ["沿曲线查看训练轮数", 0, d.option.epochs, 1],
    ["试算 ice 与 solid 的共现次数", 1, 12, d.option.count],
    ["逐条执行合并规则", 0, d.option.merges, d.option.merges],
    ["对照两个列表的名次", 1, 4, 1],
    ["查看 bank 各分量的差值", 1, 64, 4],
    ["逐列检查目标", 0, 12, alt ? 3 : 2],
    ["按更新步数读两项验证结果", 0, (d.trace || []).length-1, 1]
  ]
  const [label,min,max,start] = controls[n-1]
  byId("control").textContent = (local ? "讲义默认值 · " : "") + label
  Object.assign(slider, {min, max, value:start, step:1})
  slider.oninput = () => {
    const k = Number(slider.value)
    let amount = String(k)
    let note = ""
    switch(n) {
      case 1: {
        const scores = d.scores.slice()
        scores[2] = k
        const exp = scores.map(Math.exp)
        const sum = exp.reduce((x,y)=>x+y,0)
        const loss = -d.labels.reduce((x,i)=>x+Math.log(exp[i]/sum),0)
        note = "其他分数保持不变。milk 的概率为 "+pct(exp[2]/sum)+"，like 为 "+pct(exp[1]/sum)+"。目标总损失为 "+three(loss)+"。"
        break
      }
      case 2: {
        const p = 1/(1+Math.exp(-k))
        note = "标签为 0，判为邻居的概率为 "+pct(p)+"，正确一侧为 "+pct(1-p)+"。这一项损失为 "+three(-Math.log(1-p))+"。"
        break
      }
      case 3: {
        amount = d.words[k]
        const p = d.positive_counts[k]
        note = "真正的邻居是 "+d.positive_words[k].join("、")+"。本行有 "+p+" 个正例、"+(d.valid_counts[k]-p)+" 个负例、"+(d.shape[1]-d.valid_counts[k])+" 个填充位。"
        break
      }
      case 4:
        amount = k+" 轮"
        note = "训练损失 "+three(d.train_loss[k])+"，验证损失 "+three(d.loss[k])+"。"+(k>1 ? "对比第一轮，训练损失更低，验证损失更高。" : k===1 ? "在讲义的八轮记录中，这一轮的验证损失最低。" : "还没有执行任何参数更新。")
        break
      case 5: {
        const ratio = (k/(k+5))/(1/13)
        amount += " 次"
        note = "ln("+k+") 约为 "+three(Math.log(k))+"。solid 的条件概率比为 ("+k+"/"+(k+5)+") ÷ (1/13)，约 "+three(ratio)+"。这里直接演算，没有重新训练。"
        break
      }
      case 6: {
        amount = "第 "+k+" 步"
        const rule = d.rules[k-1]
        const changes = k ? "规则为 "+rule[0]+" + "+rule[1]+"，训练计数 "+rule[2]+"。" : "从原始字符开始。"
        note = changes+"当前切分为 "+d.states[k].join(" · ")+"。"+(k && d.states[k].length===d.states[k-1].length ? "该规则没有匹配这个词。" : "")
        break
      }
      case 7: {
        amount = "第 "+k+" 名"
        const i = k-1
        note = "直接查 "+d.country+" 得到 "+d.near[i]+"（"+three(d.near_scores[i])+"），加入首都关系后得到 "+d.analogy[i]+"（"+three(d.analogy_scores[i])+"）。"
        break
      }
      case 8:
        amount = "第 "+k+" 维"
        note = "这一维的绝对差为 "+d.absolute_delta[k-1].toFixed(4)+"。把 64 个差值平方后相加再开方，得到距离 "+d.distance.toFixed(4)+"。"
        break
      case 9:
        amount = "下标 "+k
        note = "句段 "+d.segments[k]+"，原文 "+d.original[k]+"，输入 "+d.inputs[k]+"。"+(d.positions.includes(k) ? "参与预测，正确答案为 "+d.original[k]+"。" : "该位置不计算遮词损失。")
        break
      case 10: {
        const row = d.trace[k]
        amount = row.step+" 步"
        note = "遮词损失 "+three(row.mlm)+"，答对 "+row.mlm_hits+"/"+row.targets+"。下一句损失 "+three(row.nsp)+"，答对 "+row.nsp_hits+"/"+row.pairs+"。"
        break
      }
    }
    byId("amount").textContent = amount
    slider.setAttribute("aria-valuetext", amount)
    byId("result").textContent = note
  }
  slider.oninput()
}
