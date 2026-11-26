import { formatNumber, formatVector, inputVector, positionCode, wordVector, type Dimensions } from './math';
import { VectorText } from './VectorText';

interface Props { position: number; onSelect: (position: number) => void; dimensions: Dimensions }

function CoordinatePair({ position, divisor, label, digits = 3 }: { position: number; divisor: number; label?: string; digits?: number }) {
  const angle = position / divisor;
  const x = Math.cos(angle), y = Math.sin(angle);
  const cx = 170, cy = 135, radius = 82;
  const px = cx + radius * x, py = cy - radius * y;
  return <section className="coordinate-pair">
    {label && <h3>{label}</h3>}
    <div className="coordinate-layout">
      <figure className="coordinate-figure">
        <svg viewBox="0 0 350 280" role="img" aria-label={`${label ?? '圆'}，角度${formatNumber(angle,4)}弧度，横坐标${formatNumber(x,6)}，纵坐标${formatNumber(y,6)}`}>
          <circle cx={cx} cy={cy} r={radius} className="coordinate-circle" />
          <line x1={cx-radius-25} y1={cy} x2={cx+radius+25} y2={cy} className="coordinate-axis" />
          <line x1={cx} y1={cy-radius-20} x2={cx} y2={cy+radius+20} className="coordinate-axis" />
          <text x={cx+radius+28} y={cy+5} className="coordinate-axis-label">横</text>
          <text x={cx-7} y={cy-radius-25} textAnchor="end" className="coordinate-axis-label">纵</text>
          <text x={cx-radius} y={cy+20} textAnchor="middle" className="coordinate-tick">−1</text>
          <text x={cx+radius} y={cy+20} textAnchor="middle" className="coordinate-tick">1</text>
          <text x={cx-12} y={cy-radius+4} textAnchor="end" className="coordinate-tick">1</text>
          <text x={cx-12} y={cy+radius+4} textAnchor="end" className="coordinate-tick">−1</text>
          <line x1={px} y1={py} x2={px} y2={cy} className="coordinate-projection" />
          <line x1={px} y1={py} x2={cx} y2={py} className="coordinate-projection" />
          <line x1={cx} y1={cy} x2={px} y2={py} className="coordinate-radius" />
          {angle > 0 && <path d={`M ${cx+30} ${cy} A 30 30 0 0 0 ${cx+30*x} ${cy-30*y}`} className="coordinate-angle" />}
          <circle cx={cx} cy={cy} r="3" className="coordinate-dot" />
          <circle cx={px} cy={py} r="5" className="coordinate-dot" />
          <text x={cx} y="263" textAnchor="middle" className="coordinate-caption">角度 = {formatNumber(angle,2)} 弧度 ≈ {formatNumber(angle*180/Math.PI,1)}°</text>
        </svg>
        <figcaption>半径固定为 1，点的坐标在 −1 到 1 之间。</figcaption>
      </figure>
      <div className="coordinate-calculation" aria-live="polite">
        <div><span>竖直坐标：sin</span><strong className="number">sin({formatNumber(angle,2)}) = {formatNumber(y,digits)}</strong></div>
        <div><span>水平坐标：cos</span><strong className="number">cos({formatNumber(angle,2)}) = {formatNumber(x,digits)}</strong></div>
      </div>
    </div>
  </section>;
}

/** 一组圆生成二维编码，两组不同转速的圆生成四维编码。 */
export function PositionGenerator({ position, onSelect, dimensions }: Props) {
  const four = dimensions === 4;
  return <div className="position-generator">
    {four&&<p className="rule-definition"><strong>四维位置编码怎样使用：</strong>先把快、慢两组坐标组成一个四维位置向量，再与四维词向量逐分量相加，得到注意力使用的输入向量。</p>}
    <p className="rule-definition"><strong>位置编码的生成规则：</strong>位置编号用 p 表示。圆的半径为 1，按角度找到圆上的点，再按 <strong>[竖直坐标 sin, 水平坐标 cos]</strong> 记录两个数。{four ? '四维时，同一个位置 p 同时决定快圆的角度 p 和慢圆的角度 p/100。快圆提供前两个分量，慢圆提供后两个分量。' : '二维时，角度取位置编号 p（弧度），编码就是 [sin(p), cos(p)]。'}</p>
    <div className="generator-position-buttons" role="group" aria-label="选择要查看的位置编号">
      {[0,1,2].map(p=><button key={p} type="button" aria-pressed={position===p} onClick={()=>onSelect(p)}>查看位置 {p}</button>)}
    </div>
    <div className={four?'coordinate-pairs':''}>
      <CoordinatePair position={position} divisor={1} label={four?'快圆：角度 p':undefined} digits={four?6:3}/>
      {four&&<CoordinatePair position={position} divisor={100} label="慢圆：角度 p/100" digits={6}/>}
    </div>
    {four&&<p className="composition-order">把两组坐标按 <strong>[快圆 sin, 快圆 cos, 慢圆 sin, 慢圆 cos]</strong> 的顺序，组成同一个位置的四维编码：</p>}
    <div className="full-position-code position-data" aria-live="polite"><span>位置 {position} 的{four?'四':'二'}维编码</span><strong className="number" data-testid="generated-position-code"><VectorText values={positionCode(position,dimensions)} digits={four?6:3}/></strong></div>
    {four&&<div className="composition-use"><p>将“猫”的四维词向量 <span className="number content-value"><VectorText values={wordVector('cat',4)} digits={0}/></span> 与上面的位置编码逐分量相加，得到新的四维输入向量：</p><strong className="number" data-testid="generated-input-vector"><VectorText values={inputVector('cat',position,true,4)} digits={6}/></strong><p>这个输入向量交给注意力计算。</p></div>}
    <p className="coordinate-explanation">{four ? '位置每增加 1，快圆转 1 弧度，慢圆转 0.01 弧度。慢圆变化很小，但仍会生成不同的坐标。' : '位置 0 对应角度 0：点在圆的最右侧，竖直坐标为 0、水平坐标为 1，所以编码是 [0, 1]。'}</p>
    <div className="fixed-code-table" aria-label="三个位置始终对应同一组编码"><h3>每个位置的编码是固定的</h3>
      {[0,1,2].map(p=><div key={p} className={p===position?'selected-code':''}><span>位置 {p}</span><span className="number"><VectorText values={positionCode(p,dimensions)} digits={four?6:3}/></span></div>)}
    </div>
    <p className="plain-note">位置编号确定后，编码就确定了。移动字的位置时，各位置的编码保持不变。</p>
    <details className="math-details"><summary>为什么要用圆上的坐标？能换别的规则吗？</summary>
      <p>模型只能处理数字，所以需要把“第几个位置”变成数值。圆提供了一套方便的生成规则：数值范围固定，向后移动相同的位置数，也对应相同的转角。它是设计选择，位置编码也可以使用可训练的数字表。</p>
      <p>圆上点的横坐标是 cos(p)，纵坐标是 sin(p)。位置编码按 [sin(p), cos(p)] 的顺序记录这两个数。图中的点用于生成位置编码，不表示字在句子里的空间位置。</p>
    </details>
    <details className="math-details"><summary>绕一圈会重合吗？多组编码怎样区分位置？</summary>
      <p>圆转一圈，角度增加 2π ≈ 6.283 弧度，坐标就会重复。不过位置编号取整数，所以位置 0 和位置 6 并不完全重合。即使没有完全重合，相距很远的位置也可能落到很接近的地方。</p>
      <p>例如位置 44 接近快圆转了七圈，坐标已经很接近位置 0。四维编码再加入一个转速慢 100 倍的圆：快圆取角度 p，慢圆取 p/100，把两对坐标合在一起。</p>
      <div aria-label="位置 0 与位置 44 的快慢圆编码对照">
        {[0,44].map(p => { const code = positionCode(p,4); return <p key={p}><strong>位置 {p}</strong><br/>快圆：<span className="number">{formatVector(code.slice(0,2),6)}</span><br/>慢圆：<span className="number">{formatVector(code.slice(2,4),6)}</span></p>; })}
      </div>
      <p>两处的快圆坐标接近，但慢圆在位置 44 只转了 0.44 弧度，还没有回到起点。完整的四维向量因此多了一组区分线索。更多维的编码使用更多种转速，需要把各组数字一起看。</p>
      <p><strong>多种转速能减少混淆，但不保证任意远的位置都明显不同。</strong> 各组数字仍可能同时接近，计算机的小数精度也有限；模型在更长文本中的效果仍需要验证。</p>
    </details>
  </div>;
}
