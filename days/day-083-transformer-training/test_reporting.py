"""检查报告可只靠公开记录重建，不依赖模型、外部 API 或在线图表服务。"""

import base64
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import warnings


ROOT = Path(__file__).resolve().parent


class Images(HTMLParser):
    """读取 HTML 中的图片地址与元素 ID，用于检查离线图片和导航。"""

    def __init__(self):
        """记录图片地址、实际 ID 与锚点跳转，不启动浏览器或联网。"""
        super().__init__()
        self.sources, self.ids, self.anchors = [], [], []

    def handle_starttag(self, tag, attrs):
        """只收集检查所需属性，忽略报告里的故事和其他文字。"""
        values = dict(attrs)
        if tag == "img":
            self.sources.append(values["src"])
        if "id" in values:
            self.ids.append(values["id"])
        if tag == "a" and values.get("href", "").startswith("#"):
            self.anchors.append(values["href"][1:])


class ReportingChecks(unittest.TestCase):
    """把公开 JSON 复制到临时目录；不携带 best.pt 或任何训练语料。"""

    @classmethod
    def setUpClass(cls):
        """阻止模型 SDK 导入和网络连接，实际生成一份完整报告。"""
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name)
        source = ROOT / "results/tinystories-reference"
        for name in ["metrics.json", "samples.json", "generation_analysis.json", "review_notes.json"]:
            shutil.copyfile(source / name, cls.directory / name)
        original_import = __import__

        def checked_import(name, *args, **kwargs):
            """拦截不应使用的模型 SDK，其他模块正常导入并保留缓存。"""
            if name.split(".")[0] in {"torch", "openai", "transformers"}:
                raise ImportError("纯记录报告不应依赖模型 SDK")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=checked_import), \
                patch("socket.socket.connect", side_effect=AssertionError("报告不应联网")):
            import reporting
            cls.reporting = reporting
            cls.records = reporting.read_records(cls.directory)
            reporting.build_report(cls.directory, *cls.records)
        cls.page = (cls.directory / "REPORT.html").read_text()
        cls.markdown = (cls.directory / "REPORT.md").read_text()

    @classmethod
    def tearDownClass(cls):
        """清理生成的临时图表和报告，不修改参考实验记录。"""
        cls.temp.cleanup()

    def test_report_is_self_contained_without_model(self):
        """五张图均为嵌入的真实 PNG，导航 ID 唯一且可到达，没有远程图片或脚本。"""
        self.assertFalse((self.directory / "best.pt").exists())
        self.assertEqual(len(list((self.directory / "figures").glob("*.png"))), 5)
        parsed = Images()
        parsed.feed(self.page)
        self.assertEqual(len(parsed.sources), 5)
        self.assertEqual(len(parsed.ids), len(set(parsed.ids)))
        self.assertTrue(set(parsed.anchors).issubset(parsed.ids))
        for src in parsed.sources:
            self.assertTrue(src.startswith("data:image/png;base64,"))
            self.assertTrue(base64.b64decode(src.split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertNotIn("<script", self.page)

    def test_all_samples_and_actual_numbers_are_preserved(self):
        """报告保留全部原始续写、真实成绩和明确的方法名，不筛掉失败输出。"""
        metrics, samples, _ = self.records
        self.assertEqual(self.page.count('<article class="story">'), len(samples))
        for sample in samples:
            self.assertIn(escape(sample["continuation"]), self.page)
            self.assertIn(sample["continuation"], self.markdown)
        for item in metrics["test"].values():
            self.assertIn(f"{item['loss']:.4f}", self.page)
            self.assertIn(f"{item['accuracy']:.2%}", self.page)
        self.assertIn("贪心解码", self.page)
        self.assertIn("不会自动套用", self.page)

    def test_stale_review_cannot_describe_another_output(self):
        """参考样例阅读说明不能套在更换了正文的另一份续写上。"""
        samples = [dict(s) for s in self.records[1]]
        samples[0]["continuation"] += " a different ending."
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.reporting.load_reviews(self.directory, samples)

    def test_missing_records_fail_explicitly(self):
        """缺少记录时不自动训练、下载或生成替代数据。"""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "metrics.json"):
                self.reporting.read_records(Path(folder))

    def test_no_chinese_system_font_uses_english_charts(self):
        """没有系统中文字体时仍能出图，不联网找字体，也不产生缺字方框的警告。"""
        with patch.object(self.reporting.font_manager.fontManager, "ttflist", []):
            self.assertFalse(self.reporting.setup_font())
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(self.reporting, "setup_font", return_value=False), \
                warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            paths = self.reporting.plot_results(Path(folder), *self.records)
            self.assertEqual(len(paths), 5)
            self.assertTrue(all(path.exists() for path in paths.values()))
            self.assertFalse(any("Glyph" in str(item.message) for item in captured))


if __name__ == "__main__":
    unittest.main(verbosity=2)
