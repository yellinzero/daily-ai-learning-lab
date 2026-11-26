import { useState } from 'react';
import { ChevronLeft } from 'lucide-react';
import { lessonVectors, matchWithRoPE } from './math';
import './rope.css';

const initialPositions = { query: 1, key: 0 };
const dimensions = { 2: '二维', 4: '四维' } as const;
type Dimension = keyof typeof dimensions;
type Match = ReturnType<typeof matchWithRoPE>;

function decimal(value: number) {
  return String(Number(value.toFixed(6))).replace('-', '−');
}

function Vector({ values }: { values: readonly number[] }) {
  return (
    <span className="number rope-vector">
      {values.map((value, index) => (
        <span key={index}>
          {index === 0 && '['}{decimal(value)}{index === values.length - 1 ? ']' : ', '}
        </span>
      ))}
    </span>
  );
}

function Dial({ group }: { group: Match['groups'][number] }) {
  const arrows = [
    { name: 'query', vector: group.queryPair, angle: group.queryAngle },
    { name: 'key', vector: group.keyPair, angle: group.keyAngle },
  ];
  const maxLength = Math.max(...arrows.map(({ vector }) => Math.hypot(...vector)));

  return (
    <div className="rope-dial" aria-hidden="true">
      <span className="rope-axis-x" />
      <span className="rope-axis-y" />
      <span className="rope-label-x">横</span>
      <span className="rope-label-y">纵</span>
      {arrows.map(({ name, vector: [x, y], angle }) => {
        const width = `${42 * Math.hypot(x, y) / maxLength}%`;
        const baseAngle = Math.atan2(y, x);
        return (
          <div className={`rope-${name}`} key={name}>
            <span className="rope-arrow rope-original" style={{ width, transform: `rotate(${-baseAngle}rad)` }} />
            <span className="rope-arrow rope-rotated" style={{ width, transform: `rotate(${-(baseAngle + angle)}rad)` }} />
          </div>
        );
      })}
    </div>
  );
}

function PairCard({ index, group }: { index: number; group: Match['groups'][number] }) {
  const { rate, queryAngle, keyAngle, rotatedQuery, rotatedKey, products, dot } = group;
  return (
    <section className="rope-pair">
      <header>
        <h3>第 {index * 2 + 1}、{index * 2 + 2} 个分量</h3>
        <p>位置每增加 1，这一组转 <span className="number">{decimal(rate)}</span> 弧度。</p>
      </header>
      <div className="rope-pair-body">
        <Dial group={group} />
        <dl className="rope-pair-values">
          <div className="rope-query">
            <dt>Query 转 {decimal(queryAngle)} 弧度</dt>
            <dd><Vector values={rotatedQuery} /></dd>
          </div>
          <div className="rope-key">
            <dt>Key 转 {decimal(keyAngle)} 弧度</dt>
            <dd><Vector values={rotatedKey} /></dd>
          </div>
        </dl>
      </div>
      <p className="rope-pair-dot">本组点积 <span className="number">{decimal(products[0])} + ({decimal(products[1])}) ≈ {decimal(dot)}</span></p>
    </section>
  );
}

function relation(query: number, key: number) {
  const gap = key - query;
  if (gap === 0) return '两份向量用了同一个位置编号';
  if (gap === -1) return '“未”在“通过”前一格';
  if (gap === 1) return '“未”在“通过”后一格';
  return `“未”在“通过”${gap < 0 ? '前' : '后'} ${Math.abs(gap)} 格`;
}

export function RopeLesson() {
  const [dimension, setDimension] = useState<Dimension>(4);
  const [positions, setPositions] = useState(initialPositions);
  const { query, key } = lessonVectors[dimension];
  const match = matchWithRoPE(query, key, positions.query, positions.key);
  const baseline = matchWithRoPE(query, key, initialPositions.query, initialPositions.key);
  const divisor = dimension === 4 ? '2' : '√2';
  const unchanged = positions.key - positions.query === -1;
  const atStart = positions.query === initialPositions.query && positions.key === initialPositions.key;

  return (
    <article className="lesson-page rope-page">
      <div className="lesson-toolbar">
        <a className="back-link" href="/"><ChevronLeft size={16} aria-hidden="true" />全部互动演示</a>
        <div className="dimension-selector" role="group" aria-label="选择向量维度">
          {([2, 4] as const).map(size => (
            <button key={size} type="button" aria-pressed={dimension === size} onClick={() => setDimension(size)}>
              {dimensions[size]}
            </button>
          ))}
        </div>
      </div>

      <header className="lesson-heading">
        <h1>RoPE 怎样把相对位置带进打分？</h1>
        <p>用“通过”的查询向量（Query）给“未”的键向量（Key）打分。RoPE 先按两者各自的位置旋转向量，再用旋转后的数计算匹配分数。</p>
      </header>

      <section className="rope-section" aria-labelledby="rope-groups">
        <h2 id="rope-groups">每份向量从左到右，每两个数分一组</h2>
        <p>每一组都在同一份向量里取数。图中第一个数是箭头的横坐标，第二个数是纵坐标。{dimension === 4 ? '四维向量有两组。' : '二维向量只有一组。'}</p>
        <div className="rope-inputs">
          {(['query', 'key'] as const).map(name => (
            <div className={`rope-input rope-${name}`} key={name}>
              <h3>{name === 'query' ? '“通过”的 Query' : '“未”的 Key'}</h3>
              <div className="rope-grouped-vector">
                <span aria-hidden="true">[</span>
                {match.groups.map((group, index) => (
                  <div className="rope-input-pair" key={index}>
                    <small>第 {index * 2 + 1}、{index * 2 + 2} 个数</small>
                    <span className="number">{(name === 'query' ? group.queryPair : group.keyPair).join(', ')}{index < match.groups.length - 1 && ','}</span>
                  </div>
                ))}
                <span aria-hidden="true">]</span>
              </div>
            </div>
          ))}
        </div>
        <p>更高维也一样。例如 128 维的 Query 和 Key 各分成 64 组，每组单独转，再按原顺序拼回去。</p>
      </section>

      <section className="rope-section" aria-labelledby="rope-move">
        <h2 id="rope-move">移动位置，比较匹配分数</h2>
        <p>上面两份向量使用固定的教学数值。试试只移动一个词，或把两个词一起后移，比较分数怎么变。</p>
        <div className="rope-board">
          <div className="rope-controls">
            <div className="rope-positions">
              <div className="rope-query"><strong>“通过”</strong><span>位置 <b className="number" data-testid="query-position">{positions.query}</b></span></div>
              <div className="rope-key"><strong>“未”</strong><span>位置 <b className="number" data-testid="key-position">{positions.key}</b></span></div>
            </div>
            <div className="rope-actions" role="group" aria-label="移动词的位置">
              <button type="button" onClick={() => setPositions(({ query, key }) => ({ query: query + 1, key: key + 1 }))}>一起后移一格</button>
              <button type="button" onClick={() => setPositions(({ query, key }) => ({ query: query + 1, key }))}>只让“通过”后移一格</button>
              <button type="button" disabled={positions.query === positions.key} onClick={() => setPositions(({ query, key }) => ({ query: key, key: query }))}>交换前后</button>
              <button type="button" disabled={atStart} onClick={() => setPositions(initialPositions)}>重置</button>
            </div>
          </div>
          <div className="rope-reading" aria-live="polite" aria-atomic="true">
            <p data-testid="position-relation">{relation(positions.query, positions.key)}</p>
            <span>当前匹配分数</span>
            <strong className="number" data-testid="rope-score">{decimal(match.score)}</strong>
            <span>初始分数 <b className="number">{decimal(baseline.score)}</b></span>
            {!atStart && <p>{unchanged ? '前后顺序和间隔都一样，这一对的分数也一样。' : '相对位置变了，各组的转角差也随之改变。'}</p>}
          </div>
        </div>
        <div className="rope-rotations">
          <h3>看每组怎么转</h3>
          <p>转角 = 位置编号 × 每格的转角。同一组的 Query 和 Key 用同一个转速。箭头转到新方向后，读出它末端的横、纵坐标，就是旋转后的两个数。</p>
          <p className="rope-legend"><span className="rope-query">蓝色 Query</span><span className="rope-key">绿色 Key</span><span>虚线为旋转前，实线为旋转后</span></p>
          <div className="rope-pairs">
            {match.groups.map((group, index) => <PairCard group={group} index={index} key={index} />)}
          </div>
          <p>两个词一起移动一格时，每组的两支箭头都多转同样的角度，彼此的夹角和各自的长度都保持原样，所以每组的点积也一样。</p>
        </div>
      </section>

      <section className="rope-section" aria-labelledby="rope-combine">
        <h2 id="rope-combine">拼回完整向量，再计算分数</h2>
        <p>把每组旋转后的数按原顺序放回。计算点积时，Query 和 Key 的第 1 个数相乘、第 2 个数相乘，依此类推，再把乘积加起来。</p>
        <div className="rope-results">
          <div className="rope-query"><strong>旋转后的 Query</strong><Vector values={match.query} /></div>
          <div className="rope-key"><strong>旋转后的 Key</strong><Vector values={match.key} /></div>
        </div>
        {dimension === 4 && <p>完整点积 <span className="number">{match.groups.map(group => `(${decimal(group.dot)})`).join(' + ')} ≈ {decimal(match.dot)}</span></p>}
        <p>点积除以维度的平方根，得到匹配分数 <b className="number">{decimal(match.dot)} ÷ {divisor} ≈ {decimal(match.score)}</b>。</p>
      </section>
    </article>
  );
}
