import { useState } from 'react';
import { ArrowRight, Check, ChevronLeft, ChevronRight } from 'lucide-react';
import { attention, formatNumber, formatVector, INITIAL_ORDER, inputVector, moveCat, positionCode, wordVector, WORDS, type Dimensions, type Vector, type WordId } from './math';
import { WordBoard } from './WordBoard';
import { PositionGenerator } from './PositionGenerator';
import { VectorText } from './VectorText';

const steps = ['先生成位置数字', '再搬字、做相加', '最后计算关注比例'];
const queries: Record<Dimensions, Vector[]> = {
  2: [[1,0], [0,1], [1,1]],
  4: [[1,0,0,0], [0,0,1,0], [1,1,1,1]],
};
const subscripts = ['₁','₂','₃','₄'];

function Equation({ position, dimensions }: { position: number; dimensions: Dimensions }) {
  const word = wordVector('cat',dimensions);
  const code = positionCode(position,dimensions);
  const combined = inputVector('cat',position,true,dimensions);
  const digits = dimensions===4?6:2;
  return <div className="equation" aria-live="polite" aria-atomic="true">
    <div className="equation-part content-data"><span><span className="desktop-label">“猫”的词向量</span><span className="mobile-label">词向量</span></span><strong data-testid="word-vector"><VectorText values={word} digits={dimensions===4?0:2}/></strong><small>移动位置时保持不变</small></div>
    <span className="equation-symbol" aria-hidden="true">+</span>
    <div className="equation-part position-data"><span>位置 {position} 的编码</span><strong data-testid="position-vector"><VectorText values={code} digits={digits}/></strong><small>按位置编号生成</small></div>
    <span className="equation-symbol" aria-hidden="true">=</span>
    <div className="equation-part result-data"><span><span className="desktop-label">新的输入向量</span><span className="mobile-label">输入向量</span></span><strong className="result-number" data-testid="combined-vector"><VectorText values={combined} digits={digits}/></strong><small>交给后续注意力计算</small></div>
  </div>;
}

function AttentionPanel({ order, addPosition, query, dimensions }: { order: readonly WordId[]; addPosition: boolean; query: Vector; dimensions: Dimensions }) {
  const result = attention(order,addPosition,query,dimensions);
  return <section className={`attention-panel ${addPosition?'with-position':''}`}>
    <h3>{addPosition?'词向量 + 位置编码':'只用词向量'}</h3><p>{addPosition?'先相加，再按同一种规则打分。':'不加入位置，作为对照。'}</p>
    <table className="attention-table">
      <thead><tr><th>字</th><th>输入向量 K/V</th><th>分数</th><th>e<sup>分数</sup></th><th>Softmax 后权重</th></tr></thead>
      <tbody>{result.rows.map(row=><tr key={row.id} className={row.id==='cat'?'cat-row':''}>
        <th scope="row">{WORDS[row.id].label}</th><td className="number"><VectorText values={row.input}/></td><td className="number">{formatNumber(row.score,3)}</td><td className="number">{formatNumber(row.exponential,3)}</td><td><span className="number weight-value">{formatNumber(row.weight*100,1)}%</span><div className="weight-track"><div className="weight-fill" style={{width:`${row.weight*100}%`}}/></div></td>
      </tr>)}</tbody>
    </table>
    <details className="math-details"><summary>逐项查看三份内容怎样相加</summary>
      {result.rows.map(row=><p key={row.id}><strong>{WORDS[row.id].label}</strong>：<span className="number"><VectorText values={row.input}/> × {formatNumber(row.weight,3)} ≈ <VectorText values={row.contribution} digits={3}/></span></p>)}
      <p>把三份乘好的向量逐分量相加，得到 <span className="number"><VectorText values={result.output} digits={3}/></span>。</p>
    </details>
    <div className="attention-output">本次汇总 <span className="number" data-testid={addPosition?'output-with-position':'output-without-position'}><VectorText values={result.output} digits={3}/></span></div>
  </section>;
}

export function PositionEncodingLesson() {
  const [step,setStep] = useState(0);
  const [dimensions,setDimensions] = useState<Dimensions>(2);
  const [order,setOrder] = useState<WordId[]>([...INITIAL_ORDER]);
  const [answer,setAnswer] = useState<string|null>(null);
  const [queryIndex,setQueryIndex] = useState(0);
  const position = order.indexOf('cat');
  const query = queries[dimensions][queryIndex];
  const without = attention(order,false,query,dimensions).rows.find(row=>row.id==='cat')!;
  const withPosition = attention(order,true,query,dimensions).rows.find(row=>row.id==='cat')!;
  const word = wordVector('cat',dimensions);
  const divisor = dimensions===4?'2':'√2';
  const formula = `(${query.map((coefficient,i)=>`x${subscripts[i]} × ${coefficient}`).join(' + ')}) ÷ ${divisor}`;
  const example = `(${word.map((value,i)=>`${value} × ${query[i]}`).join(' + ')}) ÷ ${divisor} ≈ ${formatNumber(without.score,3)}`;
  const move = (target:number)=>setOrder(current=>moveCat(current,target));

  return <article className={`lesson-page dimension-${dimensions}`}>
    <div className="lesson-toolbar"><a className="back-link" href="/"><ChevronLeft size={16} aria-hidden="true"/>全部互动演示</a><div className="dimension-selector" role="group" aria-label="选择向量维度">{([2,4] as const).map(d=><button key={d} type="button" aria-pressed={dimensions===d} onClick={()=>{setDimensions(d);setQueryIndex(0);}}>{d===2?'二维':'四维'}</button>)}</div></div>
    <header className="lesson-heading"><h1>位置，怎样写进数字里？</h1><p>{dimensions===2?'二维示例：词向量 [2, 1]，位置编码由一组圆上坐标生成。':'四维示例：词向量 [1, 0, 1, 0]，位置编码由快、慢两组圆上坐标生成。'}</p></header>
    <div className="lesson-steps" role="tablist" aria-label="位置编码学习步骤">{steps.map((label,index)=><button key={label} type="button" role="tab" id={`step-${index}`} aria-controls="step-content" aria-selected={step===index} tabIndex={step===index?0:-1} onClick={()=>setStep(index)} onKeyDown={event=>{
      const next=event.key==='ArrowRight'?(index+1)%steps.length:event.key==='ArrowLeft'?(index+steps.length-1)%steps.length:event.key==='Home'?0:event.key==='End'?steps.length-1:null;
      if(next!==null){event.preventDefault();setStep(next);document.getElementById(`step-${next}`)?.focus();}
    }}><span className="step-index">{index+1}</span><span>{label}</span></button>)}</div>
    <section id="step-content" role="tabpanel" aria-labelledby={`step-${step}`} className="lesson-content">
      {step===0&&<><div className="stage-intro"><h2>位置编号怎样生成{dimensions===4?'四':'二'}维编码？</h2></div><PositionGenerator position={position} onSelect={move} dimensions={dimensions}/></>}
      {step===1&&<>
        <div className="stage-intro"><h2>移动“猫”，看输入向量怎样变化</h2><p>同一模式内，词向量保持不变。将它与新位置的编码逐分量相加，得到新的输入向量。</p></div>
        <WordBoard order={order} onMove={move} dimensions={dimensions}/><Equation position={position} dimensions={dimensions}/>
        <div className="explanation"><h3>这三组向量分别表示什么？</h3><p>蓝色是“猫”的词向量，绿色是当前位置的位置编码，紫色是相加后交给注意力的输入向量。{dimensions===4?'四维编码的前两个分量来自快圆，后两个来自慢圆。':'位置编码的两个分量分别记录圆上点的竖直、水平坐标。'}</p><p>{dimensions===4?'这些词向量采用固定的教学数值。':'词向量采用教学数值，真实词向量通过训练得到。'}词向量的各个分量没有预设的文字含义。</p></div>
        <div className="quick-check"><h3>搬动“猫”后，哪句话正确？</h3><div className="answer-choices">{['猫本身的词向量保持不变','位置 0 的编码跟着猫变化','猫搬走后，位置编码也搬走'].map(option=><button type="button" key={option} onClick={()=>setAnswer(option)} aria-pressed={answer===option}>{answer===option&&option==='猫本身的词向量保持不变'&&<Check size={16} aria-hidden="true"/>}{option}</button>)}</div>{answer&&<p role="status" className={answer==='猫本身的词向量保持不变'?'correct-answer':'answer-hint'}>{answer==='猫本身的词向量保持不变'?`对。“猫”的 ${formatVector(word,0)} 不变，与位置 ${position} 的编码相加，得到新的输入向量。`:'各位置的编码按编号固定。将“猫”的词向量与新位置编码相加，得到新的输入向量。'}</p>}</div>
      </>}
      {step===2&&<>
        <div className="stage-intro"><h2>位置编码怎样改变注意力权重？</h2><p>每个字的输入向量有{dimensions===4?'四':'两'}个分量，记为 [{subscripts.slice(0,dimensions).map(s=>`x${s}`).join(', ')}]。本例把输入向量同时作为 Key（用于匹配）和 Value（用于汇总）。</p><p>Query（查询向量）用来给每个 Key 打分：两份向量对应的分量相乘，再相加，就是点积。下面可以选择三个示例 Query。</p></div>
        <div className="query-selector" role="group" aria-label="选择本次查询向量 Query">{queries[dimensions].map((value,index)=><button type="button" key={value.join(',')} aria-pressed={queryIndex===index} onClick={()=>setQueryIndex(index)}>使用查询<span className="number"><VectorText values={value} digits={0}/></span></button>)}</div>
        <div className="score-rule" aria-live="polite"><strong>当前分数公式：</strong><span className="number">{formula}</span><p>所选 Query 给出每个 Key 分量分别要乘的数。Key 有{dimensions===4?'四':'两'}维，点积按注意力的缩放规则除以{dimensions===4?' √4 = 2':' √2'}。</p><p>例如，不加位置编码时，“猫”的 Key 为 {formatVector(word,0)}，本次分数为：</p><p className="number score-example">{example}</p></div>
        <p className="attention-instruction">点击位置按钮移动“猫”。下方两组计算使用同一个 Query，对照是否加入位置编码时的注意力权重。</p>
        <WordBoard order={order} onMove={move} dimensions={dimensions}/>
        <div className="attention-comparison"><AttentionPanel order={order} addPosition={false} query={query} dimensions={dimensions}/><AttentionPanel order={order} addPosition={true} query={query} dimensions={dimensions}/></div>
        <p className="attention-takeaway" aria-live="polite">当前“猫”的权重：只用词向量为 <strong>{formatNumber(without.weight*100,1)}%</strong>，加上位置后为 <strong>{formatNumber(withPosition.weight*100,1)}%</strong>。权重与本轮所有位置的分数有关。</p>
        <p className="plain-note">显示的小数为近似值，计算保留完整精度。Query 采用按钮给出的教学数值，Key、Value 直接取输入向量。真实模型的 Q/K/V 通常由输入和训练得到的参数计算。</p>
      </>}
    </section>
    <nav className="step-footer" aria-label="学习步骤切换"><button className="quiet-button" type="button" disabled={step===0} onClick={()=>setStep(current=>current-1)}><ChevronLeft size={16} aria-hidden="true"/>上一步</button>{step<2?<button className="primary-button" type="button" onClick={()=>setStep(current=>current+1)}>{step===0?'接着看：与位置编码相加':'再看：怎样计算关注比例'}<ChevronRight size={17} aria-hidden="true"/></button>:<a className="quiet-button" href="/">回到演示目录<ArrowRight size={16} aria-hidden="true"/></a>}</nav>
    <p className="teaching-note">Day 76 · 位置编码由三角函数计算，词向量和查询向量采用列出的教学数值。</p>
  </article>;
}
