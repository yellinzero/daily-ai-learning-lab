"""核对参考答案的计算、梯度诊断和生成过程。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reference_solution as ref


class CoreChecks:
    """使用小模型检查数值行为，不依赖完整训练得到的成绩。"""

    def setUp(self):
        """固定初始化，准备包含未知字符的最小词表。"""
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.core = self.implementation
        self.stoi = {"<UNK>": 0, "a": 1, "b": 2, "c": 3}
        self.itos = ["�", "a", "b", "c"]

    def test_encoding_and_window_boundaries(self):
        """检查字符往返、未知字符及窗口最后一位目标不会越界。"""
        self.assertEqual(self.core.encode("ab?", self.stoi), [1, 2, 0])
        self.assertEqual(self.core.decode([1, 2, 0], self.itos), "ab�")
        ids = torch.arange(5)
        X, Y = self.core.get_batch(ids, 3, 4, generator=torch.Generator().manual_seed(1), device="cpu")
        self.assertTrue(torch.equal(X, torch.tensor([[0, 1, 2, 3]]).repeat(3, 1)))
        self.assertTrue(torch.equal(Y, X + 1))
        with self.assertRaises(ValueError):
            self.core.get_batch(ids, 2, 5, generator=torch.Generator(), device="cpu")

    def test_forward_matches_pytorch_with_same_weights(self):
        """仅在测试中用内置模型核对手写时间循环及门的计算是否一致。"""
        X = torch.tensor([[1, 2, 3, 1], [3, 2, 1, 2]])
        for cls, builtin_cls in ((self.core.RNNLM, nn.RNN), (self.core.LSTMLM, nn.LSTM)):
            with self.subTest(model=cls.__name__):
                model = cls(4, 3, 5)
                builtin = builtin_cls(3, 5, batch_first=True)
                with torch.no_grad():
                    if cls is self.core.RNNLM:
                        builtin.weight_ih_l0.copy_(model.x_to_h.weight)
                        builtin.weight_hh_l0.copy_(model.h_to_h.weight)
                        builtin.bias_ih_l0.copy_(model.x_to_h.bias)
                    else:
                        # PyTorch 内置 LSTM 的门排列为 i、f、g、o。
                        order = ("i", "f", "g", "o")
                        builtin.weight_ih_l0.copy_(torch.cat([model.x_gates[k].weight for k in order]))
                        builtin.weight_hh_l0.copy_(torch.cat([model.h_gates[k].weight for k in order]))
                        builtin.bias_ih_l0.copy_(torch.cat([model.x_gates[k].bias for k in order]))
                    builtin.bias_hh_l0.zero_()
                hidden, expected_state = builtin(model.embedding(X))
                logits, state, _ = model(X)
                torch.testing.assert_close(logits, model.output(hidden), atol=1e-6, rtol=1e-5)
                expected_state = (expected_state,) if cls is self.core.RNNLM else expected_state
                for actual, expected in zip(state, expected_state):
                    torch.testing.assert_close(actual, expected.squeeze(0), atol=1e-6, rtol=1e-5)
                # 沿用状态分两段读，结果应与一次读完整段相同。
                first, carried, _ = model(X[:, :2])
                second, _, _ = model(X[:, 2:], state=carried)
                torch.testing.assert_close(torch.cat([first, second], dim=1), logits)

    def test_generation_matches_recomputing_whole_prefix(self):
        """增量生成应与每次从头读全部历史得到相同文本，并恢复原模式。"""
        for cls in (self.core.RNNLM, self.core.LSTMLM):
            with self.subTest(model=cls.__name__):
                model = cls(4, 3, 5)
                expected = "ab"
                generator = torch.Generator().manual_seed(3)
                with torch.no_grad():
                    for _ in range(8):
                        X = torch.tensor([self.core.encode(expected, self.stoi)])
                        logits, _, _ = model(X)
                        index = torch.multinomial(logits[:, -1].softmax(-1), 1, generator=generator).item()
                        expected += self.itos[index]
                # 避免生成 UNK 后将显示符号重新编码造成歧义：它仍会映射回编号 0。
                before_rng = torch.get_rng_state().clone()
                actual = self.core.generate(model, "ab", 8, self.stoi, self.itos, seed=3)
                self.assertEqual(actual, expected)
                self.assertTrue(model.training)
                self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
                self.assertEqual(self.core.generate(model, "ab", 0, self.stoi, self.itos, 3), "ab")

    def test_temperature_scales_probabilities_and_rejects_invalid_values(self):
        """用手工计算的概率核对温度确实参与采样，而不只是写入配置。"""
        model = self.core.LSTMLM(4, 3, 5)
        X = torch.tensor([[1, 2]])
        with torch.no_grad():
            logits, _, _ = model(X)
        expected = (logits[:, -1, :] / 0.6).softmax(-1)
        original = torch.multinomial
        with patch.object(torch, "multinomial", wraps=original) as sample:
            self.core.generate(model, "ab", 1, self.stoi, self.itos, 3, temperature=0.6)
        torch.testing.assert_close(sample.call_args.args[0], expected)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                self.core.generate(model, "ab", 1, self.stoi, self.itos, 3, temperature=invalid)

    def test_training_uses_requested_gradient_limit(self):
        """裁剪阈值必须限制实际梯度，同时返回裁剪前的总范数。"""
        model = self.core.RNNLM(4, 3, 5)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        X, Y = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 1]])
        _, before = self.core.train_step(model, X, Y, optimizer, clip=0.01)
        after = torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()
        self.assertGreater(before, 0.01)
        self.assertLessEqual(after, 0.010001)

    def test_diagnostic_uses_only_last_loss_and_preserves_weights(self):
        """切断 RNN 的跨步联系后，早期梯度应为零，最后状态梯度仍应正确。"""
        X = torch.tensor([[1, 2, 3, 1], [3, 2, 1, 2]])
        Y = torch.tensor([[2, 3, 1, 2], [2, 1, 2, 3]])
        model = self.core.RNNLM(4, 3, 5)
        with torch.no_grad():
            model.h_to_h.weight.zero_()
            logits, _, _ = model(X)
            derivative = logits[:, -1].softmax(-1)
            derivative[torch.arange(2), Y[:, -1]] -= 1
            expected = ((derivative / 2) @ model.output.weight).norm(dim=1).mean().item()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        values = self.core.state_gradients(model, X, Y)
        self.assertEqual(values["distance"], [3, 2, 1, 0])
        self.assertEqual(values["h"][:-1], [0., 0., 0.])
        self.assertAlmostEqual(values["h"][-1], expected, places=6)
        self.assertTrue(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_lstm_cell_gradient_follows_memory_path(self):
        """旧 h 不参与门计算时，早期 c 仍可通过记忆路径影响最后的预测。"""
        model = self.core.LSTMLM(4, 3, 5)
        with torch.no_grad():
            for layer in model.h_gates.values():
                layer.weight.zero_()
        model.eval()
        X = torch.tensor([[1, 2, 3, 1]])
        Y = torch.tensor([[2, 3, 1, 2]])
        values = self.core.state_gradients(model, X, Y)
        self.assertEqual(values["h"][:-1], [0., 0., 0.])
        self.assertTrue(all(value > 0 for value in values["c"]))
        self.assertFalse(model.training)


class ReferenceTests(CoreChecks, unittest.TestCase):
    """将公共计算检查用于参考答案。"""

    implementation = ref


if __name__ == "__main__":
    unittest.main()
