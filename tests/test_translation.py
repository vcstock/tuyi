import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from translation import english_residue, merge_candidates, parse_web_translation, repaint, translate


def box(x, y, w, h):
    return np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32)


class TranslationTests(unittest.TestCase):
    def test_retry_requests_only_missing_ids_and_restores_original_order(self):
        prompts = []
        def service(prompt, *args):
            prompts.append(json.loads(prompt.split(". Input JSON: ")[1]))
            if len(prompts) == 1:
                return '{"lines":[{"id":3,"text":"第三"},{"id":1,"text":"标\\n题"}]}'
            return '模型回复\n' + json.dumps({"lines": [{"id": 2, "text": "第二"}]})
        with patch("translation.request_translation", side_effect=service):
            out = translate(["title", "two", "three"], "简体中文", "DeepSeek API", "", "直接连接", "")
        self.assertEqual(out, ["标题", "第二", "第三"])
        self.assertEqual([e["id"] for e in prompts[1]], [2])

    def test_ambiguous_missing_and_duplicate_entries_do_not_shift_boxes(self):
        with self.assertRaisesRegex(ValueError, "2"):
            parse_web_translation('{"lines":["甲"]}', 2)
        duplicate = '{"lines":[{"id":2,"text":"AB"},{"id":2,"text":"CD"},{"id":1,"text":"OK"}]}'
        with self.assertRaisesRegex(ValueError, "已匹配 1/2"):
            parse_web_translation(duplicate, 2)
        with patch("translation.request_translation", return_value="{}") as request:
            with self.assertRaisesRegex(ValueError, "原文编号 1、2"):
                translate(["A", "B"], "English", "DeepSeek API", "", "直接连接", "")
        self.assertEqual(request.call_count, 4)

    def test_chinese_residue_retries_only_suspect_lines(self):
        originals = ["and ownership options", "services for customers", "Explain the choice", "Model X7"]
        replies = [["and 拥有方案", "servi适应客户需求", "Exp解释为何该方案", "X7 型号"],
                   ["以及用车方案", "满足客户需求的服务", "解释选择原因"]]
        requested = []
        def service(prompt, *args):
            ids = [row["id"] for row in json.loads(prompt.split(". Input JSON: ")[1])]
            requested.append(ids)
            return json.dumps({"lines": replies[len(requested)-1]})
        with patch("translation.request_translation", side_effect=service):
            result = translate(originals, "简体中文", "DeepSeek API", "", "直接连接", "")
        self.assertEqual(requested, [[1, 2, 3, 4], [1, 2, 3]])
        self.assertEqual(result, replies[1] + ["X7 型号"])

    def test_web_flags_suspect_line_and_honors_terminology(self):
        with self.assertRaisesRegex(ValueError, "第 2 条.*servi"):
            parse_web_translation("车辆方案\nservi服务", 2, sources=["vehicles", "service"],
                                  language="繁體中文", instructions="service → 服務")
        proper = "OEM 与 OpenAI X7 型号 https://example.com/services"
        self.assertFalse(english_residue(proper, proper, "简体中文", ""))
        self.assertFalse(english_residue("Growth", "Growth 数据", "简体中文", "保留 Growth"))
        self.assertFalse(english_residue("Explain", "Exp", "English", ""))
        self.assertTrue(english_residue("and", "and", "简体中文", "and → 与"))

    def test_full_ocr_line_supersedes_overlapping_suffix(self):
        candidates = [(box(42, 10, 160, 30), "ownership options", .99),
                      (box(4, 10, 198, 30), "and ownership options", .9)]
        regions = merge_candidates(candidates)
        self.assertEqual([text for _, text in regions], ["and ownership options"])
        self.assertEqual(regions[0][0][0, 0], 4)

    def test_clipped_glyph_is_erased_and_adjacent_ink_is_preserved(self):
        im = Image.new("RGB", (180, 72), "white")
        draw = ImageDraw.Draw(im)
        draw.rectangle((29, 25, 42, 43), fill="black")
        draw.rectangle((20, 24, 22, 42), fill="green")
        draw.line((0, 54, 179, 54), fill="green", width=2)
        result = repaint(im, [(box(36, 21, 90, 27), "Title")], ["标题"], "zh-CN")
        self.assertGreater(min(result.getpixel((30, 32))[:3]), 240)
        self.assertEqual(result.getpixel((21, 32))[:3], im.getpixel((21, 32)))
        self.assertEqual(result.getpixel((75, 54))[:3], im.getpixel((75, 54)))

    def test_web_supports_legacy_and_numbered_replies(self):
        self.assertEqual(parse_web_translation('{"lines":[" 甲 ","乙"]}', 2), ["甲", "乙"])
        self.assertEqual(parse_web_translation("译文：\n2. 乙\n1. 甲", 2), ["甲", "乙"])

    def test_interleaved_title_and_duplicate_detail_box(self):
        rows = [(box(10, 12, 90, 25), "Market", .99), (box(100, 65, 50, 12), "other", .95),
                (box(118, 12, 100, 25), "Report", .98), (box(11, 13, 89, 23), "Market", .95),
                (box(320, 12, 80, 25), "Index", .97)]
        self.assertEqual([text for _, text in merge_candidates(rows)], ["Market Report", "Index", "other"])


if __name__ == "__main__":
    unittest.main()
