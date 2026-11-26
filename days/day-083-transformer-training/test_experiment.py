"""检查教学实验中移位、掩码、有效损失、学习和生成的关键关系。"""

import tempfile
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from story_data import PAD, BOS, EOS, collate, tokenize
from model import ModelConfig, StoryTransformer, generate


class StoryChecks(unittest.TestCase):
    """使用小结构验证计算关系，不下载数据、不加载正式训练权重。

    assertEqual 检查整数、列表或文字精确相同；assert_close 允许浮点计算的小误差。
    每项 test 开始前都会重新执行 setUp，彼此不会沿用上一项更新过的参数。
    """

    def setUp(self):
        """创建可快速运行的模型和两个不同长度的故事。"""
        torch.manual_seed(5)
        torch.set_num_threads(1)
        self.config = ModelConfig(8, context=8, d_model=16, n_heads=2, n_layers=1, d_ff=32)
        self.model = StoryTransformer(self.config)
        # 4/5/6 是普通词的教学 ID，不带指定语义；只需长度不同以触发 PAD。
        self.stories = [torch.tensor([BOS, 4, 5, EOS]), torch.tensor([BOS, 6, EOS])]

    def test_shift_padding_and_loss(self):
        """先移位再补齐，EOS 是目标，PAD 不参与平均及输出分数的梯度。"""
        x, y = collate(self.stories)
        self.assertEqual(x.tolist(), [[BOS, 4, 5], [BOS, 6, PAD]])
        self.assertEqual(y.tolist(), [[4, 5, EOS], [6, EOS, PAD]])
        scores = self.model(x)
        loss = F.cross_entropy(scores.reshape(-1, 8), y.reshape(-1), ignore_index=PAD)
        # gather 在每个位置取出正确 ID 的对数概率；只平均非 PAD 项，与交叉熵对照。
        # unsqueeze/squeeze 只为匹配索引所需形状，不改变对应的正确目标。
        logp = scores.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(loss, -logp[y.ne(PAD)].mean())
        gradients = torch.autograd.grad(loss, scores)[0]
        # 检查“目标为 PAD 的整行输出分数”没有损失梯度；不代表 PAD 参数行永远不更新。
        # 在其他有效位置上，PAD 仍是词表 Softmax 的候选类别。
        self.assertEqual(torch.count_nonzero(gradients[y.eq(PAD)]).item(), 0)

    def test_future_padding_and_other_story_cannot_change_valid_prefix(self):
        """未来变化、附加 PAD、同批的其他故事都不能改变有效前缀预测。"""
        self.model.eval()
        prefix = torch.tensor([[BOS, 4, 5]])
        changed = prefix.clone()
        # 只改第三个输入，前两处词表分数不能跟着变化，否则可能读到了未来。
        changed[0, 2] = 6
        torch.testing.assert_close(self.model(prefix)[:, :2], self.model(changed)[:, :2])
        padded = torch.tensor([[BOS, 4, 5, PAD, PAD]])
        # 增加右侧占位符，不应改变原来三个有效位置的预测。
        torch.testing.assert_close(self.model(prefix), self.model(padded)[:, :3])
        together = torch.tensor([[BOS, 4, 5], [BOS, 6, 7]])
        # 同批加入另一条故事，不应把两条序列混成彼此可读取的上下文。
        torch.testing.assert_close(self.model(prefix), self.model(together)[:1])
        # is 检查同一个参数对象，严格区别于“两个张量当前数值恰好相等”。
        self.assertIs(self.model.embedding.weight, self.model.head.weight)

    def test_short_story_can_be_learned(self):
        """重复训练两个小故事，确认真实参数更新能显著降低有效目标损失。"""
        x, y = collate(self.stories)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        first = F.cross_entropy(self.model(x).reshape(-1, 8), y.reshape(-1), ignore_index=PAD).item()
        # 故意重复极少量数据，验证反向传播和优化器实际生效；这不是泛化能力评估。
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.model(x).reshape(-1, 8), y.reshape(-1), ignore_index=PAD)
            loss.backward()
            optimizer.step()
        last = F.cross_entropy(self.model(x).reshape(-1, 8), y.reshape(-1), ignore_index=PAD).item()
        self.assertLess(last, first * 0.3)

    def test_reload_and_generation_stop(self):
        """保存重载结果一致，生成可复现且不修改权重；EOS 和长度限制分别停止。"""
        vocabulary = ["<pad>", "<bos>", "<eos>", "<unk>", "lily", "ran", ".", "tom"]
        # 克隆数值保留生成前的状态；同一对象的引用无法用于检查它是否被原地改动。
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        first = generate(self.model, "lily", vocabulary, count=4, seed=7)
        self.assertEqual(first, generate(self.model, "lily", vocabulary, count=4, seed=7))
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as folder:
            # 使用临时文件测试“新建相同结构 + 载入数值”，退出后删除，不污染实验目录。
            path = Path(folder) / "test.pt"
            torch.save(state, path)
            restored = StoryTransformer(self.config)
            restored.load_state_dict(torch.load(path, weights_only=True))
            self.assertEqual(first, generate(restored, "lily", vocabulary, count=4, seed=7))
        # 用受控分数单独检查停止规则，不将这个人为模型当作训练结果。
        def forced_eos(ids):
            """返回 EOS 唯一最高的受控词表分数。"""
            scores = torch.zeros((*ids.shape, 8))
            scores[..., EOS] = 100
            return scores
        self.model.forward = forced_eos
        # 将前向替换成受控分数，仅用于单独检查生成循环的停止逻辑，不是训练技巧。
        sample = generate(self.model, "lily", vocabulary, count=4, temperature=0)
        self.assertEqual(sample["stop_reason"], "eos")
        self.assertEqual(sample["generated_ids"], [EOS])
        self.assertEqual(sample["continuation"], "")
        def forced_word(ids):
            """返回普通词唯一最高的分数，用于检查两种长度停止条件。"""
            scores = torch.zeros((*ids.shape, 8))
            scores[..., 4] = 100
            return scores
        self.model.forward = forced_word
        sample = generate(self.model, "lily", vocabulary, count=2, temperature=0)
        self.assertEqual(sample["stop_reason"], "max_new_tokens")
        self.assertEqual(sample["generated_tokens"], 2)
        # 7 个提示词加 BOS 刚好占满 8 个输入位置，还能预测一次；追加后下一轮必须停止。
        sample = generate(self.model, "lily " * 7, vocabulary, count=4, temperature=0)
        self.assertEqual(sample["stop_reason"], "context_limit")
        self.assertEqual(sample["generated_tokens"], 1)
        with self.assertRaises(ValueError):
            generate(self.model, "你好", vocabulary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
