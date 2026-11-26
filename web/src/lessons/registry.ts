/** 演示目录只登记已经实现的页面。后续课程在这里添加入口。 */
export const lessons = [
  {
    day: 76,
    path: '/day-76/position-encoding/',
    title: '位置编码：同一个字，换个位置会怎样？',
    description: '搬动“猫”字，对照字的数字、位置的数字，以及一次真实的注意力演算。',
    topics: ['位置编码', '注意力'],
  },
  {
    day: 77,
    path: '/day-77/rope/',
    title: 'RoPE 怎样把相对位置带进打分？',
    description: '把 Query 和 Key 各自分组，移动“未”和“通过”，观察每组的旋转和两者的匹配分数。',
    topics: ['RoPE', '注意力'],
  },
] as const;
