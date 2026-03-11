import unittest
from pipeline import create_policy_to_searching_areas_meta


class TestCreatePolicyToSearchingAreasMeta(unittest.TestCase):
    def test_single_area(self):
        idx_info = {
            "area1": [("key1", 10), (("key2", "key3"), 20)]
        }
        expected_output = {
            "key1": {"area1"},
            ("key2", "key3"): {"area1"}
        }
        self.assertEqual(create_policy_to_searching_areas_meta(idx_info), expected_output)

    def test_multiple_areas(self):
        idx_info = {
            "area1": [(("key1"), 10), (("key2", "key3"), 20)],
            "area2": [(("key4"), 5), (("key1", "key5"), 15)]
        }
        expected_output = {
            "key1": {"area1", "area2"},
            ("key2", "key3"): {"area1"},
            "key4": {"area2"},
            ("key1", "key5"): {"area1", "area2"}
        }
        self.assertEqual(create_policy_to_searching_areas_meta(idx_info), expected_output)

    #
    def test_overlapping_keys(self):
        idx_info = {
            "area1": [("key1", 10), (("key2", "key3"), 20)],
            "area2": [(("key2", "key3"), 30), ("key4", 40)]
        }
        expected_output = {
            "key1": {"area1"},
            ("key2", "key3"): {"area1"},
            "key4": {"area2"}
        }
        self.assertEqual(create_policy_to_searching_areas_meta(idx_info), expected_output)

    #
    def test_empty_input(self):
        idx_info = {}
        expected_output = {}
        self.assertEqual(create_policy_to_searching_areas_meta(idx_info), expected_output)


if __name__ == "__main__":
    unittest.main()
