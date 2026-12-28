from __future__ import annotations

import unittest

from app.services.law_corpus import (
    LawArticle,
    LawCorpusError,
    article_number_to_int,
    make_excerpt,
    parse_law_file,
    parse_law_markdown,
)


class LawCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.articles = parse_law_file()
        cls.by_id = {article.article_id: article for article in cls.articles}

    def test_expected_article_set(self):
        self.assertEqual(len(self.articles), 528)
        self.assertEqual(len({a.article_id for a in self.articles}), 528)
        self.assertEqual(self.articles[0].article_no, "第四百六十三条")
        self.assertEqual(self.articles[-1].article_no, "第一千二百六十条")
        for number in range(463, 989):
            self.assertIn(number, self.by_id)
        for number in (546, 548, 549, 1259, 1260):
            self.assertIn(number, self.by_id)
        self.assertNotIn(142, self.by_id)
        self.assertNotIn(137, self.by_id)

    def test_clean_article_texts(self):
        self.assertEqual(self.by_id[463].text, "本编调整因合同产生的民事关系。")
        self.assertIn("民事主体之间设立、变更、终止民事法律关系的协议", self.by_id[464].text)
        self.assertTrue(self.by_id[546].text.startswith("债权人转让债权，未通知债务人的"))
        self.assertIn("过分高于造成的损失", self.by_id[585].text)
        self.assertTrue(self.by_id[1260].text.endswith("同时废止。"))
        for article in self.articles:
            self.assertNotIn("\n", article.text)
            self.assertNotIn("<!--", article.text)
            self.assertNotIn("<br", article.text)
            self.assertFalse(article.text.startswith("#"))
            self.assertNotRegex(article.text, r"[－—]\s*\d+\s*[－—]")
        self.assertNotIn("第五百四十六条", self.by_id[545].text)

    def test_article_number_conversion(self):
        self.assertEqual(article_number_to_int("第四百六十三条"), 463)
        self.assertEqual(article_number_to_int("第五百四十八条"), 548)
        self.assertEqual(article_number_to_int("第一千二百六十条"), 1260)
        with self.assertRaises(LawCorpusError):
            article_number_to_int("第四百六十三条之一")

    def test_layout_cleanup_and_inline_headings(self):
        raw = (
            "# 第三编 合同\n\n<!-- Start of picture text -->\n"
            "第一章 一般规定<br>\n\n－99－\n\n"
            "- 第一条 甲方应当履行义务。 第二条 乙方应当支付价款。 \n\n"
            "# 推定为未变更。\n\n"
            "第三条 合同自双方签字时成立。\n"
        )
        articles = parse_law_markdown(raw)
        self.assertEqual([article.article_no for article in articles], ["第一条", "第二条", "第三条"])
        self.assertEqual(articles[0].text, "甲方应当履行义务。")
        self.assertEqual(articles[1].text, "乙方应当支付价款。推定为未变更。")
        self.assertEqual(articles[2].text, "合同自双方签字时成立。")

    def test_duplicate_article_ids_are_rejected(self):
        with self.assertRaises(LawCorpusError):
            parse_law_markdown("第一条 甲方履行义务。 第一条 甲方再次履行义务。")

    def test_excerpt_is_an_original_prefix(self):
        article = self.by_id[585]
        excerpt = make_excerpt(article.text, 60)
        self.assertLessEqual(len(excerpt), 61)
        self.assertTrue(excerpt.endswith("…"))
        self.assertTrue(article.text.startswith(excerpt[:-1]))
        self.assertEqual(make_excerpt("短文本。", 60), "短文本。")


if __name__ == "__main__":
    unittest.main()

