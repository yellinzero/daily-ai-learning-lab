type Pair = readonly [number, number];

export const lessonVectors = {
  2: { query: [1, 0], key: [1, 1] },
  4: { query: [1, 0, 1, 0], key: [1, 1, 1, 1] },
} as const;

function rotate([x, y]: Pair, angle: number): Pair {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return [x * cos - y * sin, x * sin + y * cos];
}

export function matchWithRoPE(
  query: readonly number[],
  key: readonly number[],
  queryPosition: number,
  keyPosition: number,
) {
  const dimensions = query.length;
  if (dimensions === 0 || dimensions % 2 !== 0 || key.length !== dimensions) {
    throw new RangeError('Query 和 Key 必须具有相同的正偶数维度');
  }

  const groups = [];
  for (let index = 0; index < dimensions; index += 2) {
    // 向量内部每两个数为一组，两份向量对应组使用相同的转速。
    const rate = 10000 ** (-index / dimensions);
    const queryPair: Pair = [query[index], query[index + 1]];
    const keyPair: Pair = [key[index], key[index + 1]];
    const queryAngle = queryPosition * rate;
    const keyAngle = keyPosition * rate;
    const rotatedQuery = rotate(queryPair, queryAngle);
    const rotatedKey = rotate(keyPair, keyAngle);
    const products = rotatedQuery.map((value, component) => value * rotatedKey[component]);
    groups.push({
      queryPair, keyPair, rate, queryAngle, keyAngle, rotatedQuery, rotatedKey, products,
      dot: products[0] + products[1],
    });
  }

  const dot = groups.reduce((sum, group) => sum + group.dot, 0);
  return {
    groups,
    query: groups.flatMap(group => group.rotatedQuery),
    key: groups.flatMap(group => group.rotatedKey),
    dot,
    score: dot / Math.sqrt(dimensions),
  };
}
