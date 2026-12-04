"""test_preprocess.py - unit tests for clean().
Run: python -m unittest test_preprocess
"""
import unittest
from preprocess import clean


class TestClean(unittest.TestCase):

    def test_lowercase(self):
        self.assertEqual(clean("FREE"), "free")

    def test_link_removed(self):
        self.assertNotIn("http", clean("click http://x.com now"))

    def test_punctuation_removed(self):
        self.assertEqual(clean("win!!!"), "win")

    def test_stop_words_removed(self):
        self.assertEqual(clean("the and is"), "")

    def test_digits_removed(self):
        self.assertNotIn("1", clean("call 12345 now"))

    def test_empty_text(self):
        self.assertEqual(clean(""), "")

    def test_non_string(self):
        self.assertEqual(clean(None), "none")


if __name__ == "__main__":
    unittest.main()
