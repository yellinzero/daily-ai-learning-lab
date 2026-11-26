# 每天学一点 AI 知识 · 互动演示

基于 React、TypeScript、Vite 和 Tailwind CSS 的静态互动学习网站，使用 Cloudflare Pages 部署。

## 开发与检查

需要 Node.js 22.13 及以上，在本目录执行：

```bash
npm ci
npm run dev
```

本地入口为 `http://127.0.0.1:5186`。位置编码演示为 `/day-76/position-encoding/`，RoPE 演示为 `/day-77/rope/`。

```bash
npm run check
npm test
npm run build
```

数值测试核对位置编码、输入重排、关注权重、Softmax 稳定性，以及 RoPE 旋转和相对位置对分数的影响。浏览器交互还需核对搬字、步骤切换、位置生成器、RoPE 位置调整，以及手机布局。

## 目录与新增演示

```text
web/
├── src/
│   ├── App.tsx                 # 目录、页面路由和公共外框
│   ├── styles.css              # 公共样式与演示布局
│   └── lessons/
│       ├── registry.ts         # 已实现演示的目录
│       ├── day-076-position-encoding/
│       │   ├── Lesson.tsx      # 分步说明和交互
│       │   ├── PositionGenerator.tsx # 位置编号到圆上坐标
│       │   ├── VectorText.tsx  # 四维向量按分量对换行
│       │   ├── WordBoard.tsx   # 字词移动动画
│       │   └── math.ts        # 可独立检查的计算逻辑
│       └── day-077-rope/
│           ├── Lesson.tsx      # 向量分组、旋转和打分演示
│           ├── rope.css       # RoPE 演示样式
│           └── math.ts        # 旋转与点积计算
├── tests/                      # 机制与数值测试
├── public/                     # 静态文件与 Pages 路由规则
└── wrangler.jsonc              # Pages 项目配置
```

后续动画按 `day-NNN-topic/` 新建目录，在 `registry.ts` 登记入口，并在 `App.tsx` 连接页面。先讲清用户改变了什么、哪些量保持不变，以及变化怎样传递，再增加视觉效果。计算逻辑独立放在 `math.ts` 等文件里，使用可核对的固定例子。

## Day 76 的演算约定

顶部可切换“二维”和“四维”，三个步骤共享当前维度和“猫”的位置。切换维度时查询重置为该模式的第一项。

- 二维词向量：猫 [2, 1]、追 [0, 2]、球 [1, 0]；位置编码为 [sin(p), cos(p)]。
- 四维词向量：猫 [1, 0, 1, 0]、追 [0, 1, 0, 1]、球 [1, 1, 0, 0]；位置编码为 [sin(p), cos(p), sin(p/100), cos(p/100)]。“猫”的词向量和相加结果与 Day 76 正文一致，另外两个词向量用于补全读取演算。
- 二维 Query 可选 [1, 0]、[0, 1]、[1, 1]；四维可选 [1, 0, 0, 0]、[0, 0, 1, 0]、[1, 1, 1, 1]。每个选项都给出对应分量的乘数，公式和具体算例同步变化。
- Key、Value 直接使用输入向量；点积分别除以 √2 或 √4 = 2。每个维度均参与加权汇总，输出与所选维度一致。
- 四维生成页先说明编码如何组成和使用，分别展示快、慢两组坐标，再按顺序组成完整位置向量，显示与词向量相加后的输入；相加页保留六位小数，可核对位置 0 的 [1, 1, 1, 1] 和位置 2 的 [1.909297, −0.416147, 1.019999, 0.999800]。
- 位置 0 与位置 44 的快慢圆对照说明多种转速怎样减少混淆，同时保留周期性和有限精度的边界。
- 显示时才四舍五入。教学向量不代表真实模型必然采用相同的关注方式。手机上的四维向量可在两对分量之间换行，仍使用同一组方括号表示一个完整向量。

## 发布

部署目标为 Pages 项目 `daily-ai-learning-lab`，生产分支 `main`，正式域名 `daily-ai-learning.funiqlab.com`。

```bash
npm run deploy
```

只上传 `dist/`，不部署 Python 练习、用户数据或服务端。使用机器现有的 Cloudflare 登录，不将凭据加入仓库。首次部署需要创建同名 Pages 项目并为其绑定正式域名；DNS 的 CNAME 目标为 `daily-ai-learning-lab.pages.dev`。
