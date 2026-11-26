export type WordId = 'cat' | 'chase' | 'ball';
export type Pair = readonly [number, number];
export type Dimensions = 2 | 4;
export type Vector = readonly number[];

/** 固定的教学词向量，没有人为指定每个分量的语义。 */
export const WORDS: Record<WordId, { label: string; embedding: Pair }> = {
  cat: { label: '猫', embedding: [2, 1] },
  chase: { label: '追', embedding: [0, 2] },
  ball: { label: '球', embedding: [1, 0] },
};
/** 四维“猫”的词向量与 Day 76 一致，其他词向量仅用于补全读取演算。 */
const FOUR_DIMENSIONAL_WORDS: Record<WordId, Vector> = {
  cat: [1, 0, 1, 0],
  chase: [0, 1, 0, 1],
  ball: [1, 1, 0, 0],
};
export function wordVector(id: WordId, dimensions: Dimensions = 2): Vector {
  return dimensions === 4 ? FOUR_DIMENSIONAL_WORDS[id] : WORDS[id].embedding;
}
export function inputVector(id: WordId, position: number, addPosition: boolean, dimensions: Dimensions = 2): number[] {
  const code = positionCode(position, dimensions);
  return wordVector(id, dimensions).map((value, index) => value + (addPosition ? code[index] : 0));
}
export const INITIAL_ORDER: readonly WordId[] = ['cat', 'chase', 'ball'];
export const FIXED_QUERY: Pair = [1, 0];

/** 按原始正弦公式计算编码。前两维为 sin(p)、cos(p)。 */
export function positionCode(position: number, dimensions = 2): number[] {
  if (!Number.isInteger(position) || position < 0) throw new RangeError('位置须为非负整数');
  if (!Number.isInteger(dimensions) || dimensions < 2 || dimensions % 2 !== 0) {
    throw new RangeError('维度须为正偶数');
  }
  return Array.from({ length: dimensions }, (_, component) => {
    const pair = Math.floor(component / 2);
    const angle = position / 10000 ** (2 * pair / dimensions);
    return component % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
}

/** 将“猫”与目标位置的字交换，保留所有字且不修改传入数组。 */
export function moveCat(order: readonly WordId[], target: number): WordId[] {
  if (!Number.isInteger(target) || target < 0 || target >= order.length) {
    throw new RangeError('目标位置超出句子范围');
  }
  const result = [...order];
  const origin = result.indexOf('cat');
  if (origin < 0) throw new Error('句子中缺少“猫”');
  [result[origin], result[target]] = [result[target], result[origin]];
  return result;
}

/** 先减去本行最大值，保持与普通 Softmax 相同的结果并避免指数溢出。 */
export function softmax(scores: readonly number[]): number[] {
  if (scores.length === 0 || scores.some(score => !Number.isFinite(score))) {
    throw new RangeError('分数须为非空的有限数值数组');
  }
  const max = Math.max(...scores);
  const exps = scores.map(score => Math.exp(score - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map(value => value / total);
}

/** Key、Value 直接取输入向量，点积按实际 Key 维数缩放。 */
export function attention(order: readonly WordId[], addPosition: boolean, query: Vector = FIXED_QUERY, dimensions: Dimensions = 2) {
  if (query.length !== dimensions || query.some(value => !Number.isFinite(value))) {
    throw new RangeError('查询向量须与输入维度相同，且分量为有限数值');
  }
  const inputs = order.map((id, position) => inputVector(id, position, addPosition, dimensions));
  const scores = inputs.map(input => input.reduce((sum, value, c) => sum + value * query[c], 0) / Math.sqrt(dimensions));
  const weights = softmax(scores);
  const exponentials = scores.map(score => Math.exp(score));
  const denominator = exponentials.reduce((sum, value) => sum + value, 0);
  const output = Array.from({ length: dimensions }, (_, c) => inputs.reduce(
    (sum, input, i) => sum + weights[i] * input[c], 0,
  ));
  return {
    rows: order.map((id, position) => ({ id, position, input: inputs[position], score: scores[position], exponential: exponentials[position], weight: weights[position], contribution: inputs[position].map(value => value * weights[position]) })),
    denominator,
    output,
  };
}

/** 显示值四舍五入，计算始终使用未截断的数值。 */
export function formatNumber(value: number, digits = 2): string {
  return (Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value).toFixed(digits);
}
export function formatVector(values: readonly number[], digits = 2): string {
  return `[${values.map(value => formatNumber(value, digits)).join(', ')}]`;
}
