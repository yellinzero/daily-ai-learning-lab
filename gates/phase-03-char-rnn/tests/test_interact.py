"""交互入口检查，使用临时参数文件，不提供 Challenge 核心函数的答案。"""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import challenge
import interact


class InteractTests(unittest.TestCase):
    """只检查加载与交互流程，生成内容使用测试替身，避免代做模型练习。"""

    def setUp(self):
        """每个测试单独准备临时词表、配置和随机参数文件，结束后自动清理。"""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.stoi = {"<UNK>": 0, "a": 1, "b": 2, "c": 3}
        self.itos = ["�", "a", "b", "c"]
        (self.run / "data.json").write_text(json.dumps({"stoi": self.stoi, "itos": self.itos}))
        for group, kind, cls in (("A", "rnn", challenge.RNNLM), ("D", "lstm", challenge.LSTMLM)):
            directory = self.run / group
            directory.mkdir()
            config = {"model": kind, "D": 3, "H": 5, "T": 32 if group == "A" else 128}
            (directory / "config.json").write_text(json.dumps(config))
            model = cls(4, 3, 5)
            torch.save(model.state_dict(), directory / "best.pt")

    def test_restore_both_model_types_without_original_corpus(self):
        """确认两类模型能从保存记录恢复相同参数与词表，无需再读取训练文本。"""
        for group, cls in (("A", challenge.RNNLM), ("D", challenge.LSTMLM)):
            with self.subTest(group=group):
                model, stoi, itos, config = interact.load_model(self.run, group, "cpu")
                self.assertIsInstance(model, cls)
                self.assertFalse(model.training)
                self.assertEqual(stoi, self.stoi)
                self.assertEqual(itos, self.itos)
                self.assertEqual(model.hidden_dim, config["H"])
                expected = torch.load(self.run / group / "best.pt", weights_only=True)
                for name, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, expected[name]))

    def test_cli_accepts_repeated_requests_and_recovers_from_bad_length(self):
        """模拟连续输入，确认输错长度后能重试，并能正常发起下一次续写。"""
        def generate(model, prefix, count, stoi, itos, seed, temperature=1.0):
            """测试替身：检查推理模式与参数传递，返回便于核对的固定字符。"""
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.training)
            self.assertEqual((stoi, itos, seed), (self.stoi, self.itos, 1))
            self.assertEqual(temperature, 1.0)
            return prefix + "a" * count

        answers = ["", "abc", "oops", "0", "3", "ab", "5", "/quit"]
        output = io.StringIO()
        # patch 临时替换启动参数、键盘输入和生成函数；退出 with 后会还原。
        with patch.object(sys, "argv", ["interact.py", "--run", str(self.run)]), \
                patch("builtins.input", side_effect=answers), \
                patch.object(challenge, "generate", side_effect=generate) as generator, \
                contextlib.redirect_stdout(output):
            interact.main()
        self.assertEqual(generator.call_count, 2)
        self.assertIn("abcaaa", output.getvalue())
        self.assertIn("abaaaaa", output.getvalue())

    def test_single_generation_and_missing_checkpoint(self):
        """确认 --prefix 走单次生成，并在模型文件缺失时给出明确错误。"""
        output = io.StringIO()
        args = ["interact.py", "--run", str(self.run), "--group", "A", "--prefix", "abc", "--new-chars", "2"]
        with patch.object(sys, "argv", args), \
                patch.object(challenge, "generate", return_value="abcaa") as generator, \
                contextlib.redirect_stdout(output):
            interact.main()
        self.assertEqual(generator.call_args.args[1:3], ("abc", 2))
        self.assertIn("abcaa", output.getvalue())
        with self.assertRaisesRegex(ValueError, "找不到"):
            interact.load_model(self.run, "B", "cpu")

    def test_saved_generation_settings_and_temperature_override(self):
        """沿用模型保存时的长度、种子、温度；命令行可只覆盖温度。"""
        path = self.run / "D" / "config.json"
        config = json.loads(path.read_text())
        config.update(new_chars=7, generation_seeds=[9], temperature=0.6)
        path.write_text(json.dumps(config))
        for override, expected in (([], 0.6), (["--temperature", "0.8"], 0.8)):
            args = ["interact.py", "--run", str(self.run), "--prefix", "abc", *override]
            with patch.object(sys, "argv", args), \
                    patch.object(challenge, "generate", return_value="abc") as generator, \
                    contextlib.redirect_stdout(io.StringIO()):
                interact.main()
            self.assertEqual(generator.call_args.args[2], 7)
            self.assertEqual(generator.call_args.args[5], 9)
            self.assertEqual(generator.call_args.kwargs["temperature"], expected)

    def test_invalid_temperature_is_rejected(self):
        """拒绝会产生无效采样概率的温度。"""
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                interact.positive_temperature(value)

    def test_incomplete_challenge_has_clear_message(self):
        """模拟尚未完成 generate 的情况，确认提示学习者补全相应函数。"""
        error = io.StringIO()
        args = ["interact.py", "--run", str(self.run), "--prefix", "abc"]
        with patch.object(sys, "argv", args), \
                patch.object(challenge, "generate", side_effect=NotImplementedError("Task 5: generate")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(error), \
                self.assertRaises(SystemExit) as stopped:
            interact.main()
        self.assertEqual(stopped.exception.code, 1)
        self.assertIn("请先补全 challenge.py", error.getvalue())

    def test_eof_and_interrupt_exit_cleanly(self):
        """模拟输入结束和 Ctrl+C，确认交互循环正常结束而非抛出错误。"""
        model, stoi, itos, _ = interact.load_model(self.run, "D", "cpu")
        for signal in (EOFError, KeyboardInterrupt):
            with self.subTest(signal=signal), patch("builtins.input", side_effect=signal), \
                    contextlib.redirect_stdout(io.StringIO()):
                interact.interact(model, stoi, itos)


if __name__ == "__main__":
    unittest.main()
