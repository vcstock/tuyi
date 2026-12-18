import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from translation import english_residue, font_file, merge_candidates, parse_web_translation, recover_horizontal_lines, repaint, translate, uniform_font_sizes
from translation import chart_value, collect_regions, detail_windows, glyph_mask, review_windows


def box(x, y, w, h):
    return np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32)


class TranslationTests(unittest.TestCase):
    def test_numeric_locks_do_not_apply_to_descriptions(self):
        for s in ("$40", "$34.9", "40$344", "$O", "−4.2%", "Q4–26*", "Q1-25", "2026 Q3", "€1,200"):
            self.assertTrue(chart_value(s), s)
        for s in ("Deal value ($bn)", "Q1 growth", "Top 40", "2008–2012 vintages", "36.4% weighted average"):
            self.assertFalse(chart_value(s), s)

    def test_axis_and_two_values_do_not_generate_an_extra_line(self):
        from unittest.mock import Mock
        rows = [(box(37,220,23,142), "Deal value ($bn)"),
                (box(89,353,35,21), "$40"), (box(171,359,51,22), "$34.9")]
        engine = Mock()
        candidate = (41, 322, 219, 379, np.ones(178, dtype=bool))
        with patch("translation.horizontal_ink_lines", return_value=[candidate]):
            for items in (rows, rows[1:]):
                result = recover_horizontal_lines(Image.new("RGB", (242, 400), "white"), items.copy(), engine)
                self.assertEqual([s for _,s in result], [s for _,s in items])
        engine.text_rec.assert_not_called()

    def test_locked_numbers_never_enter_api_and_survive_web_replies(self):
        sources = ["$40", "Revenue", "$34.9", "Q4–26*"]
        expected = ["$40", "营收", "$34.9", "Q4–26*"]
        with patch("translation.request_translation", return_value='{"lines":[{"id":2,"text":"营收"}]}') as call:
            self.assertEqual(translate(sources, "简体中文", "DeepSeek API", "", "直接连接", ""), expected)
            sent = json.loads(call.call_args.args[0].split(". Input JSON: ")[1])
            self.assertEqual(sent, [{"id": 2, "source": "Revenue"}])
        self.assertEqual(parse_web_translation('["40美元","营收","349美元","第四季度"]', 4,
                                               sources=sources), expected)

    def test_locked_pixels_survive_nearby_redraw_and_text_scaling(self):
        im = Image.new("RGB", (220, 64), "white")
        ImageDraw.Draw(im).rectangle((96, 22, 125, 39), fill="black")
        rows = [(box(5, 16, 97, 28), "Caption"), (box(94, 16, 35, 28), "$40")]
        for percent in (50, 100, 200):
            result = repaint(im, rows, ["说明", "40美元"], "zh-CN", percent)
            self.assertTrue(np.array_equal(np.asarray(im)[16:45,94:130], np.asarray(result)[16:45,94:130,:3]))

    def test_recovered_legend_leaves_the_colour_swatch_outside_the_label(self):
        from unittest.mock import Mock
        im = Image.new("RGB", (180, 48), "white")
        draw = ImageDraw.Draw(im)
        draw.rectangle((6, 19, 30, 27), fill="#ff5400")
        for x in range(39, 146, 10):
            draw.rectangle((x, 15, x+6, 31), fill="black")
        engine = Mock()
        engine.text_rec.return_value = ([("Deal value", .99)], None)
        rows = recover_horizontal_lines(im, [(box(25, 13, 124, 20), "1Deal value")], engine)
        self.assertEqual([s for _, s in rows], ["Deal value"])
        self.assertGreater(rows[0][0][:, 0].min(), 30)
        result = repaint(im, rows, ["交易金额"], "zh-CN")
        self.assertTrue(np.array_equal(np.asarray(im)[:, :32], np.asarray(result)[:, :32, :3]))

    def test_chart_values_remain_separate_in_web_ocr(self):
        items = [(box(0, 10, 79, 64), "40", .8), (box(120, 20, 148, 74), "35.7", .9)]
        rows = merge_candidates(items)
        self.assertEqual([text for _, text in rows], ["40", "35.7"])

    def test_only_covered_tiles_are_skipped(self):
        size = (2160, 1440)
        gray = np.full(size[::-1], 255, np.uint8)
        rows = [(box(20, y, 90, 24), "Label") for y in (20, 50, 80, 110)]
        for y in (20, 50, 80, 110):
            gray[y+2:y+20,24:34] = 0
        self.assertEqual(review_windows(size, gray, glyph_mask(gray), rows, 1), [])
        # A small unrecognised glyph near the lower right requires a second look.
        gray[-30:-23, -30:-25] = 0
        self.assertEqual(review_windows(size, gray, glyph_mask(gray), rows, 1), [detail_windows(size)[-1]])
        # A recognised vertical label still needs the rotated pass.
        rows.append((box(2120, 1360, 24, 70), "AB"))
        self.assertTrue(review_windows(size, gray, glyph_mask(gray), rows, 1))
        self.assertEqual(review_windows(size, gray, glyph_mask(gray), [], 1), detail_windows(size))

    def test_web_ocr_keeps_both_orientations_on_ambiguous_images(self):
        from unittest.mock import Mock
        im = Image.new("RGB", (128, 96), "white")
        ImageDraw.Draw(im).rectangle((20, 20, 40, 42), fill="black")
        engine = Mock(return_value=([], None))
        self.assertEqual(collect_regions(im, engine, None, adaptive=True), [])
        self.assertEqual(engine.call_count, 3)
        self.assertEqual(engine.call_args_list[1].args[0].shape[:2],
                         engine.call_args_list[2].args[0].shape[1::-1])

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

    def test_review_keeps_terms_and_web_accepts_completed_replies(self):
        with patch("translation.request_translation", return_value='{"lines":["Growth 基金"]}') as service:
            self.assertEqual(translate(["Growth fund"], "简体中文", "DeepSeek API", "", "直接连接", ""), ["Growth 基金"])
            self.assertEqual(service.call_count, 2)
        with patch("translation.request_translation", side_effect=['{"lines":["Growth 基金"]}', '{}', '{}']):
            self.assertEqual(translate(["Growth fund"], "简体中文", "DeepSeek API", "", "直接连接", ""), ["Growth 基金"])
        with patch("translation.request_translation", return_value='{"lines":[]}'):
            self.assertEqual(translate(["Preqin"], "简体中文", "DeepSeek API", "", "直接连接", ""), ["Preqin"])
        self.assertEqual(parse_web_translation("车辆方案\nGrowth 服务", 2), ["车辆方案", "Growth 服务"])
        proper = "OEM 与 OpenAI X7 型号 https://example.com/services"
        self.assertFalse(english_residue(proper, proper, "简体中文", ""))
        self.assertFalse(english_residue("Growth", "Growth 数据", "简体中文", "保留 Growth"))
        self.assertFalse(english_residue("Explain", "Exp", "English", ""))
        self.assertTrue(english_residue("and", "and", "简体中文", "and → 与"))

    def test_chart_labels_match_and_wrapped_credit_is_not_repeated(self):
        sources = ["Deal volume", "Dealvolume", "Deal value ($bn)", "Deal value ($mn)",
                   "Source: Example (and affiliates, as", "applicable)*, data through November 15, 2026."]
        reply = ["交易数量", "交易量", "交易金额（十亿美元）", "交易金额（百万美元）",
                 "来源：Example 及关联公司，如适用）*，数据截至2026年11月15日。",
                 "如适用）*，数据截至2026年11月15日。"]
        expected = ["交易数量", "交易数量", "交易金额（十亿美元）", "交易金额（百万美元）",
                    "来源：Example 及关联公司，", "如适用*，数据截至2026年11月15日。"]
        self.assertEqual(parse_web_translation(json.dumps(reply), len(sources), sources=sources), expected)
        with patch("translation.request_translation", return_value=json.dumps(reply)):
            self.assertEqual(translate(sources, "简体中文", "DeepSeek API", "", "直接连接", ""), expected)

    def test_footnote_retains_parenthesis_spanning_lines_and_independent_labels(self):
        sources = ["Source: Example (with its affiliates,", "as applicable), November 2026.",
                   "Revenue", "Revenue by region"]
        reply = ["来源：Example（及其关联公司，", "如适用），2026年11月。",
                 "营收", "各地区营收"]
        self.assertEqual(parse_web_translation(json.dumps(reply), len(sources), sources=sources), reply)

    def test_default_chart_terms_and_surplus_nested_footnote_pair(self):
        sources = ["Travel deal value and volume", "Deal volume", "Dealvolume",
                   "Source: Example (and affiliates, as", "applicable), November 2026."]
        reply = ["旅游交易金额和交易量", "交易量", "成交量", "来源：Example（及关联公司（如",
                 "适用）），2026年11月。"]
        expected = ["旅游交易金额和交易数量", "交易数量", "交易数量",
                    "来源：Example（及关联公司如", "适用），2026年11月。"]
        self.assertEqual(parse_web_translation(json.dumps(reply), len(sources), sources=sources,
                                               language="简体中文"), expected)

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

    def test_ink_recovery_joins_only_the_printed_line_in_each_column(self):
        from unittest.mock import Mock
        im = Image.new("RGB", (510, 88), "white")
        draw = ImageDraw.Draw(im)
        # Simulate an OCR tile containing the first word only.
        for start in (10, 310):
            for x in range(start, start+120, 12):
                draw.rectangle((x, 30, x+6, 48), fill="black")
        engine = Mock()
        engine.text_rec.side_effect = lambda crops: ([("whole line", .95)]*len(crops), 0)
        rows = recover_horizontal_lines(im, [(box(8,28,28,23), "wh")], engine)
        self.assertEqual([v for _,v in rows], ["whole line","whole line"])
        self.assertLess(rows[0][0][:,0].max(), rows[1][0][:,0].min())

    def test_common_size_with_different_detector_padding(self):
        layers = [(None,None,300,h,"基金业绩",None,0,False) for h in (24,32,60)]
        sizes = uniform_font_sizes(layers, [26,27,56], font_file("zh-CN"), 100)
        self.assertEqual(sizes[0], sizes[1])
        self.assertGreater(sizes[2], sizes[0])

    def test_interleaved_title_and_duplicate_detail_box(self):
        rows = [(box(10, 12, 90, 25), "Market", .99), (box(100, 65, 50, 12), "other", .95),
                (box(118, 12, 100, 25), "Report", .98), (box(11, 13, 89, 23), "Market", .95),
                (box(320, 12, 80, 25), "Index", .97)]
        self.assertEqual([text for _, text in merge_candidates(rows)], ["Market Report", "Index", "other"])


if __name__ == "__main__":
    unittest.main()
