"""对学习者完成的 challenge.py 执行计算检查。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import challenge
from test_reference_solution import CoreChecks


class ChallengeTests(CoreChecks, unittest.TestCase):
    """核对窗口、模型计算、状态传递、生成和梯度诊断。"""

    implementation = challenge


if __name__ == "__main__":
    unittest.main()
