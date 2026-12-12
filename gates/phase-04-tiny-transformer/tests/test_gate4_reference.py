"""无须下载语料，检查参考实现的公开接口和边界。"""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import benchmark_cache
from framework import BOS, PAD, cache_bytes
from reference_checks import run_checks, small_config
from reference_solution import TinyTransformer


class GateReferenceTests(unittest.TestCase):
    """检查多头实现、缓存和计时入口。"""

    @classmethod
    def setUpClass(cls):
        """固定 CPU 线程数，避免小测试的并行开销。"""
        torch.set_num_threads(1)

    def test_reference_checks(self):
        """运行参考检查，覆盖注意力梯度、隔离、缓存和三种停止条件。"""
        checks = run_checks(TinyTransformer)
        self.assertEqual(checks["cache"]["cache_lengths"], [3, 4, 5, 6, 7, 8])
        self.assertEqual(checks["cache"]["forced_stop_counts"],
                         {"eos": 1, "max_new_tokens": 2, "context_limit": 1})
        self.assertGreater(checks["training"]["attention_parameter_change"], 0)

    @torch.no_grad()
    def test_cached_input_constraints(self):
        """缓存路径接受单 Token prefill，明确拒绝 PAD、越界和错误的层数。"""
        model = TinyTransformer(small_config()).eval()
        _, cache = model.forward_cached(torch.tensor([[BOS]]))
        self.assertEqual(cache[0][0].shape, (1, 3, 1, 4))
        with self.assertRaises(ValueError):
            model.forward_cached(torch.tensor([[BOS, PAD]]))
        with self.assertRaises(ValueError):
            model.forward_cached(torch.tensor([[4, 5]]), cache)
        with self.assertRaises(ValueError):
            model.forward_cached(torch.tensor([[4]]), cache[:1])
        with self.assertRaises(ValueError):
            model.forward_cached(torch.tensor([[4]]), (cache[0], (cache[0][0][:, :, :0], cache[0][1])))
        _, full = model.forward_cached(torch.tensor([[BOS, 4, 4, 4, 4, 4, 4, 4]]))
        with self.assertRaises(ValueError):
            model.forward_cached(torch.tensor([[4]]), full)

    def test_benchmark_same_inputs(self):
        """计时用同一串 ID，缓存字节数和模型结构、实际输入长度相符。"""
        config = small_config()
        model = TinyTransformer(config)
        vocabulary = ["<pad>", "<bos>", "<eos>", "<unk>", "lily", "ran", "tom", "said", "hi", ".", ","]
        result = benchmark_cache(model, vocabulary, "lily ran .", decode_tokens=3, repeats=2)
        length = result["prompt_tokens_including_bos"] + result["decode_rounds"]
        expected = 2 * config.n_layers * config.d_model * length * model.embedding.weight.element_size()
        self.assertEqual(result["k_v_bytes"], expected)
        self.assertEqual(result["continuation_ids"], [4, 5, 9])
        self.assertLess(result["max_logit_error"], 1e-4)
        self.assertEqual(cache_bytes(()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
