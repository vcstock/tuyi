import json
import unittest
from unittest.mock import patch

import numpy as np

from translation import merge_candidates, parse_web_translation, translate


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
