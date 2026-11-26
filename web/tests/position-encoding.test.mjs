import test from 'node:test';
import assert from 'node:assert/strict';
import { attention, INITIAL_ORDER, moveCat, positionCode, softmax, WORDS, wordVector, inputVector } from '../src/lessons/day-076-position-encoding/math.ts';

function close(actual, expected, tolerance = 1e-10) {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`);
}

test('位置编码与手算值一致，四维的第二对使用较慢频率', () => {
  assert.deepEqual(positionCode(0, 4), [0, 1, 0, 1]);
  const p1 = positionCode(1, 4);
  [0.8414709848, 0.5403023059, 0.0099998333, 0.9999500004].forEach((value, i) => close(p1[i], value));
  assert.throws(() => positionCode(-1), RangeError);
  assert.throws(() => positionCode(1, 3), RangeError);
});

test('移动只交换位置，字的数字保持不变且不修改原数组', () => {
  const original = [...INITIAL_ORDER];
  const moved = moveCat(original, 2);
  assert.deepEqual(moved, ['ball', 'chase', 'cat']);
  assert.deepEqual(original, INITIAL_ORDER);
  assert.deepEqual(WORDS.cat.embedding, [2, 1]);
  assert.throws(() => moveCat(original, 3), RangeError);
});

test('无位置编码时，所有排列中各词的关注权重与汇总结果保持对应', () => {
  const permutations = [
    ['cat', 'chase', 'ball'], ['cat', 'ball', 'chase'],
    ['chase', 'cat', 'ball'], ['chase', 'ball', 'cat'],
    ['ball', 'cat', 'chase'], ['ball', 'chase', 'cat'],
  ];
  const reference = attention(INITIAL_ORDER, false);
  for (const order of permutations) {
    const actual = attention(order, false);
    for (const row of actual.rows) close(row.weight, reference.rows.find(item => item.id === row.id).weight);
    actual.output.forEach((value, i) => close(value, reference.output[i]));
  }
});

test('加入位置后，搬动猫会改变输入、分数及权重，比例始终归一', () => {
  const expectedCatWeights = [0.4204048435, 0.6055521044, 0.6707123241];
  for (let p = 0; p < 3; p++) {
    const result = attention(moveCat(INITIAL_ORDER, p), true);
    const cat = result.rows.find(row => row.id === 'cat');
    close(cat.input[0], 2 + Math.sin(p));
    close(cat.input[1], 1 + Math.cos(p));
    close(cat.weight, expectedCatWeights[p]);
    close(result.rows.reduce((sum, row) => sum + row.weight, 0), 1);
  }
});

test('Softmax 对整体平移不变，并能处理很大的分数', () => {
  const original = softmax([0, Math.log(3)]);
  close(original[0], 0.25);
  close(original[1], 0.75);
  const translated = softmax([1000, 1000 + Math.log(3)]);
  translated.forEach((value, i) => close(value, original[i]));
});

 test('不同查询按选定分量打分，展示的指数与加权项能还原输出', () => {
  for (const query of [[1, 0], [0, 1], [1, 1]]) {
    const result = attention(INITIAL_ORDER, true, query);
    close(result.denominator, result.rows.reduce((sum, row) => sum + row.exponential, 0));
    for (const row of result.rows) {
      close(row.score, (row.input[0] * query[0] + row.input[1] * query[1]) / Math.sqrt(2));
      close(row.weight, row.exponential / result.denominator);
      row.contribution.forEach((value, c) => close(value, row.input[c] * row.weight));
    }
    result.output.forEach((value, c) => close(value, result.rows.reduce((sum, row) => sum + row.contribution[c], 0)));
  }
  assert.notEqual(attention(INITIAL_ORDER, true, [1, 0]).rows[0].weight,
    attention(INITIAL_ORDER, true, [0, 1]).rows[0].weight);
});


test('四维词向量及位置 0、2 的新输入与 Day 76 一致', () => {
  assert.deepEqual(wordVector('cat',4), [1,0,1,0]);
  assert.deepEqual(inputVector('cat',0,true,4), [1,1,1,1]);
  const expected = [1.909297426825682,-0.4161468365471424,1.0199986666933332,0.9998000066665778];
  inputVector('cat',2,true,4).forEach((value,i)=>close(value,expected[i]));
  assert.deepEqual(wordVector('cat',4), [1,0,1,0]);
});

test('四维注意力使用后两个查询分量、除以 2，并保留四维汇总', () => {
  const result = attention(INITIAL_ORDER,false,[0,0,1,1],4);
  assert.deepEqual(result.rows.map(row=>row.score),[0.5,0.5,0]);
  const a=Math.exp(0.5)/(2*Math.exp(0.5)+1), b=1/(2*Math.exp(0.5)+1);
  const expected=[a+b,a+b,a,a];
  result.output.forEach((value,i)=>close(value,expected[i]));
  assert.equal(result.output.length,4);
  close(result.rows.reduce((sum,row)=>sum+row.weight,0),1);
  assert.throws(()=>attention(INITIAL_ORDER,true,[1,0],4),RangeError);
  assert.throws(()=>attention(INITIAL_ORDER,true,[1,0,0,0],2),RangeError);
});
