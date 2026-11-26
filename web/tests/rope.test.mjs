import test from 'node:test';
import assert from 'node:assert/strict';
import { lessonVectors, matchWithRoPE } from '../src/lessons/day-077-rope/math.ts';

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-10, `${actual} != ${expected}`);
}

test('四维 Query 和 Key 分别取相邻分量，按课程例子旋转并重新组成向量', () => {
  const { query, key } = lessonVectors[4];
  const result = matchWithRoPE(query, key, 1, 0);
  assert.deepEqual(result.groups.map(group => group.queryPair), [[1, 0], [1, 0]]);
  assert.deepEqual(result.groups.map(group => group.keyPair), [[1, 1], [1, 1]]);
  assert.deepEqual(result.groups.map(group => group.rate), [1, 0.01]);
  assert.deepEqual(result.query, [Math.cos(1), Math.sin(1), Math.cos(0.01), Math.sin(0.01)]);
  assert.deepEqual(result.key, key);
  close(result.score, (Math.cos(1) + Math.sin(1) + Math.cos(0.01) + Math.sin(0.01)) / 2);
});

test('一起后移保持分数，改变间隔或交换前后可以改变分数', () => {
  for (const { query, key } of Object.values(lessonVectors)) {
    const baseline = matchWithRoPE(query, key, 1, 0);
    const shifted = matchWithRoPE(query, key, 9, 8);
    close(shifted.score, baseline.score);
    shifted.groups.forEach((group, index) => close(group.dot, baseline.groups[index].dot));
    assert.notDeepEqual(shifted.query, baseline.query);
    assert.ok(Math.abs(matchWithRoPE(query, key, 2, 0).score - baseline.score) > 0.01);
    assert.ok(Math.abs(matchWithRoPE(query, key, 0, 1).score - baseline.score) > 0.01);
  }
});

test('128 维向量拆成 64 组，组内点积之和等于完整向量的点积', () => {
  const query = Array.from({ length: 128 }, (_, index) => index / 128);
  const key = [...query].reverse();
  const result = matchWithRoPE(query, key, 20, 19);
  assert.equal(result.groups.length, 64);
  assert.deepEqual(result.groups[63].queryPair, query.slice(-2));
  assert.deepEqual(result.groups[63].keyPair, key.slice(-2));
  assert.equal(result.query.length, 128);
  assert.equal(result.key.length, 128);
  close(result.query.reduce((sum, value, index) => sum + value * result.key[index], 0), result.dot);
  close(result.score, matchWithRoPE(query, key, 5, 4).score);
});
