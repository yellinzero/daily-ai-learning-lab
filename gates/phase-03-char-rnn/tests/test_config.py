"""检查非默认配置实际控制计算和保存记录，不依赖正式语料或长时间训练。"""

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
import config_example as config
import reference_solution as ref
import experiment
import interact


class ConfigurationTests(unittest.TestCase):
    """用两步小实验核对配置在训练、评估、生成和恢复之间完整传递。"""

    def test_invalid_values_and_independent_copies(self):
        """读出的配置互不影响；无效的训练量、比例、温度和诊断数量会被拒绝。"""
        first = config.get_config()
        first["groups"][0]["steps"] = 1
        self.assertNotEqual(first, config.get_config())
        for changes in ({"H": 0}, {"temperature": float("nan")},
                        {"train_fraction": 0.95}, {"diagnostic_count": 100}):
            with self.subTest(changes=changes), patch.dict(config.CONFIG, changes), \
                    self.assertRaises(ValueError):
                config.get_config()

    def test_nondefault_configuration_reaches_all_stages(self):
        """小尺寸、批量、步数、裁剪和温度必须进入真实计算，记录可用于恢复模型。"""
        settings = config.get_config()
        settings.update(B=2, D=3, H=5, lr=0.003, clip=0.07, seed=8,
                        eval_T=5, eval_count=3, eval_batch_size=2,
                        eval_every_targets=9, diagnostic_count=2,
                        generation_prefix="ab", new_chars=2,
                        generation_seeds=[6], temperature=0.7)
        for group in settings["groups"]:
            group.update(T=4, steps=2)
        # 测试只处理临时的重复文本，并执行两次参数更新，不使用正式训练结果。
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "input.txt", root / "run"
            data.write_text("abc abc\n" * 40)
            argv = ["challenge.py", "--stage", "run", "--groups", "C",
                    "--data", str(data), "--output", str(output)]
            # 仅在设施测试中使用参考实现；正式入口始终调用 challenge.py。
            with patch.dict(config.CONFIG, settings), \
                    patch.object(experiment, "get_config", config.get_config), \
                    patch.object(experiment, "core", ref), patch.object(sys, "argv", argv), \
                    patch.object(experiment.core, "train_step", wraps=experiment.core.train_step) as train, \
                    patch.object(experiment.core, "generate", wraps=experiment.core.generate) as generate, \
                    contextlib.redirect_stdout(io.StringIO()):
                experiment.main()
            self.assertEqual(train.call_count, 2)
            self.assertEqual(train.call_args.args[1].shape, (2, 4))
            self.assertEqual(train.call_args.kwargs["clip"], 0.07)
            self.assertEqual(train.call_args.args[3].param_groups[0]["lr"], 0.003)
            self.assertEqual(generate.call_args.kwargs["temperature"], 0.7)
            saved = json.loads((output / "C" / "config.json").read_text())
            for key in ("B", "D", "H", "lr", "clip", "temperature", "eval_T"):
                self.assertEqual(saved[key], settings[key])
            rows = [json.loads(line) for line in (output / "C" / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["targets"] for r in rows], [8, 16])
            self.assertNotIn("val_loss", rows[0])
            self.assertIn("val_loss", rows[1])
            windows = json.loads((output / "eval_windows.json").read_text())
            self.assertEqual(windows["T"], 5)
            self.assertEqual(len(windows["val_starts"]), 3)
            sample = json.loads((output / "C" / "generated_after.json").read_text())[0]
            self.assertEqual((sample["prefix"], sample["new_chars"], sample["seed"], sample["temperature"]),
                             ("ab", 2, 6, 0.7))
            model, _, _, restored = interact.load_model(output, "C", "cpu")
            self.assertEqual((model.embedding.embedding_dim, model.hidden_dim), (3, 5))
            self.assertEqual(restored, saved)
            self.assertEqual(len(json.loads((output / "summary.json").read_text())), 1)
            snapshot = json.loads((output / "experiment_config.json").read_text())
            self.assertEqual([g["group"] for g in snapshot["groups"]], ["C"])
            for name in ("loss.png", "parameter-gradients.png", "state-gradients.png"):
                self.assertTrue((output / name).is_file())

    def test_divisor_cannot_silently_produce_zero_steps(self):
        """缩减过头时，在创建实验目录前报错，避免缺少 best.pt 才失败。"""
        from argparse import Namespace

        settings = config.get_config()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            args = Namespace(config=settings, data=Path("unused"), output=output,
                             groups=["C"], divisor=100000, device="cpu")
            ids = torch.arange(1000)
            with patch.object(experiment, "load_data", return_value=({"val": ids, "test": ids}, {}, [], {})), \
                    self.assertRaisesRegex(ValueError, "不足 1"):
                experiment.run(args)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
