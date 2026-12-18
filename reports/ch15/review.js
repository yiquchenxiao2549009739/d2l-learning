"use strict"

// 让 15.3 和 15.7 回到前文的手写例子。这里始终使用各节归档的实际输出。
function review(n) {
  const panel = document.getElementById("review")
  panel.replaceChildren()
  panel.hidden = n !== 3 && n !== 7
  if (panel.hidden) return
  const sentiment = n === 3
  const title = document.createElement("h2")
  title.textContent = sentiment ? "回到 15.2 · 同一条短评，模型怎么看？" : "回到 15.4 · 模型也会答错哪一题？"
  const choices = document.createElement("div")
  choices.className = "toolbar"
  const prompts = sentiment ? ["赞扬", "批评", "转折"] : ["删去外套细节", "换成静止站立", "补充目的地"]
  const question = document.createElement("p")
  const table = document.createElement("table")
  const note = document.createElement("p")
  note.setAttribute("aria-live","polite")
  panel.append(title, choices, question, table, note)
  const labels = sentiment ? ["差评","好评"] : chapters[3].readings[0].labels
  const from = sentiment ? [["双向 LSTM",1,0],["多种窗口的 CNN",2,0],["单词窗口的 CNN",2,1]]
                         : [["可分解注意力",4,0],["只训练分类头",6,1],["微调 BERT",6,0]]
  function show(index) {
    Array.from(choices.children).forEach((b,i)=>b.setAttribute("aria-pressed",String(index===i)))
    const example = chapters[3].readings[0].examples[index]
    question.textContent = sentiment ? chapters[1].readings[0].reviews[index] : example.p+" → "+example.h
    table.replaceChildren()
    const head = table.createTHead().insertRow()
    for (const value of ["模型",...labels]) {
      const th = document.createElement("th")
      th.textContent = value
      head.append(th)
    }
    const body = table.createTBody()
    for (const [name,i,alt] of from) {
      const data = chapters[i].readings[alt]
      const probs = sentiment ? [1-data.prob[index],data.prob[index]] : data.probs[index]
      const row = body.insertRow()
      row.insertCell().textContent = name
      for (const p of probs) {
        const cell = row.insertCell()
        cell.textContent = (p*100).toFixed(1)+"%"
        if (p===Math.max(...probs)) cell.className = "winner"
      }
    }
    note.textContent = sentiment
      ? ["只把 great 改为 terrible，再看各模型的好评概率。","模型判断一致，给出的概率却不同。","两种 CNN 验证集都答对 630 条，但对这句转折的把握不同。"][index]
      : "人工判断为"+labels[example.label]+"。"+example.why+["三个模型的首选都符合人工判断。","三个模型都选了蕴含。对照 running 与 standing still，模型漏掉了动作冲突。","只训练分类头的模型更倾向于蕴含。微调后，中立的概率更高。"][index]
  }
  prompts.forEach((text,i)=>{
    const button = document.createElement("button")
    button.type = "button"
    button.textContent = text
    button.onclick = () => show(i)
    choices.append(button)
  })
  show(sentiment ? 2 : 1)
}
