import { formatNumber, type Vector } from './math';

/** 四维向量可在两对分量之间换行，方括号仍表示同一个向量。 */
export function VectorText({ values, digits = 2 }: { values: Vector; digits?: number }) {
  const pairs = Array.from({ length: Math.ceil(values.length / 2) }, (_, i) => values.slice(2 * i, 2 * i + 2));
  return <span className="vector-text">{pairs.map((pair, i) => <span key={i}>{i > 0 && ' '}<span className="vector-pair">{i === 0 && '['}{pair.map(value => formatNumber(value, digits)).join(', ')}{i === pairs.length - 1 ? ']' : ','}</span></span>)}</span>;
}
