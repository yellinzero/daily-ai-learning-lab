# 每天学一点 AI 知识配套实验

## Platform

web

## Stack

网页位于 `web/`，使用 React、TypeScript、Vite 和 Tailwind CSS。纯静态构建，使用 Cloudflare Pages 部署。

## Users

从零学习 AI 的中文读者。读者需要通过可以操作的具体例子理解机制，不能预设模型实现经验。

## Product Purpose

为《每天学一点 AI 知识》提供可运行代码和互动演示。第一个网页解释位置编码怎样表示位置、怎样进入后续计算。

## Capabilities and Constraints

- 正式域名为 `daily-ai-learning.funiqlab.com`。
- 动画实现统一放在本仓库的 `web/`，按课程组织，并通过演示目录提供入口。
- 讲清操作前后什么不变、什么改变，以及变化如何影响计算。
- 演算数据和参数明确标为示意；不把手工例子表述为真实模型的训练结果。
- 不需要登录、数据库或服务端。交互状态保留在当前页面，不收集学习者回答。

## Brand Commitments

使用 FuniqLab 与“每天学一点 AI 知识”系列名称，使用中文和直白的操作说明。

## Evidence on Hand

现有 `days/` 与 `gates/` 保存课程代码；Day 76 正文已讲解二维/四维正弦位置编码。网页使用可核对的三角函数、点积和 Softmax 数值计算。

## Product Principles

1. 每次操作只突出一个需要理解的变化。
2. 先展示具体字词与数字，再提供数学细节。
3. 动画必须帮助追踪对象或计算，不能只做装饰。
4. 计算逻辑与展示分离，关键结论能够自动检查。
