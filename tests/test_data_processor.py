import unittest
import pandas as pd
from data_operators.data_processor import ACDataProcessor


class TestPartitionDataFrame(unittest.TestCase):
    def setUp(self):
        """Set up a sample DataFrame for testing"""
        self.df = pd.DataFrame({
            'categories': [f'Category_{i}' for i in range(1, 21)],
            'book_id': [[i] for i in range(1, 21)],
            'num': [1] * 20
        })

    def test_partition_data_frame_according_to_chunk_size(self):
        """Test if the function correctly partitions the DataFrame"""
        chunk_size = 5
        result_df = ACDataProcessor.partition_data_frame_according_to_chunk_size(chunk_size, self.df)

        # Check the number of partitions
        expected_num_rows = len(self.df) // chunk_size
        self.assertEqual(len(result_df), expected_num_rows)

        # Check category naming
        self.assertEqual(result_df.iloc[0]['categories'], 'Category_1')
        self.assertEqual(result_df.iloc[1]['categories'], 'Category_2')

        # Check book_id aggregation
        expected_first_book_ids = [1, 2, 3, 4, 5]
        expected_second_book_ids = [6, 7, 8, 9, 10]
        self.assertEqual(result_df.iloc[0]['book_id'], expected_first_book_ids)
        self.assertEqual(result_df.iloc[1]['book_id'], expected_second_book_ids)

        # Check num column sum
        self.assertEqual(result_df.iloc[0]['num'], 5)
        self.assertEqual(result_df.iloc[1]['num'], 5)

    def test_compute_abs_areas(self):
        input_areas = {('Action',): {1, 2, 3, 4, 5, 6}, ('Comedy',): {2, 7, 8, 9, 10}, ('Drama',): {1, 2, 3},
                       ('Action', 'Drama'): {1, 2, 3}, ('Action', 'Comedy'): {2}, ('Comedy', 'Drama'): {2}}

        expected_output = {('Action',): {4, 5, 6}, ('Comedy',): {8, 9, 10, 7}, ('Action', 'Drama'): {1, 2, 3},
                           ('Action', 'Comedy'): {2}, ('Comedy', 'Drama'): {2}}

        result = ACDataProcessor.compute_exclusive_lattice(input_areas)
        self.assertEqual(result, expected_output)


class TestGetCategoryIdsMapping(unittest.TestCase):

    def test_sample_input(self):
        category_groups = pd.DataFrame({
            'genres': ['Action', 'Drama', 'Fantasy'],
            'movieId': [
                [1, 2, 3, 4, 5],
                [1, 2],
                [1, 2, 4, 5],
            ],
            'num': [5, 2, 4]
        })
        result = ACDataProcessor.get_area_name_and_data_ids(category_groups, 'genres', 'movieId')
        expected = {
            ('Action',): {1, 2, 3, 4, 5},
            ('Drama',): {1, 2},
            ('Fantasy',): {1, 2, 4, 5},
            ('Action', 'Drama'): {1, 2},
            ('Action', 'Fantasy'): {1, 2, 4, 5},
            ('Drama', 'Fantasy'): {1, 2},
            ('Action', 'Drama', 'Fantasy'): {1, 2}
        }
        self.assertEqual(result, expected)


class TestGetAndSavePolicyDataIdsDict(unittest.TestCase):

    def test_basic_functionality(self):
        """Test basic functionality with a simple input."""
        category_groups = pd.DataFrame({
            'genres': ['Action', 'Drama', 'Fantasy'],
            'movieId': [
                [1, 2, 3, 4, 5],
                [1, 6],
                [1, 2, 4, 5],
            ],
            'num': [5, 2, 4]
        })
        abs_areas = {('Action', 'Drama'): None, ('Action', 'Fantasy'): None, ('Drama', 'Fantasy'): None,
                     ('Action',): None, ('Drama',): None, ('Fantasy',): None}
        result = ACDataProcessor.get_policy_data_ids_dict(category_groups, abs_areas, 'genres', 'movieId')
        expected = {
            ('Action', 'Drama'): {1, 2, 3, 4, 5, 6}, ('Action', 'Fantasy'): {1, 2, 3, 4, 5},
            ('Drama', 'Fantasy'): {1, 2, 4, 5, 6},
            ('Action',): {1, 2, 3, 4, 5}, ('Drama',): {1, 6}, ('Fantasy',): {1, 2, 4, 5}
        }
        self.assertEqual(result, expected)

    def test_policy_as_string(self):
        """Test when the policy is a single string."""
        category_groups = pd.DataFrame({
            'genres': ['Action', 'Drama', 'Fantasy'],
            'movieId': [
                [1, 2, 3, 4, 5],
                [1, 6],
                [1, 2, 4, 5],
            ],
            'num': [5, 2, 4]
        })
        abs_areas = {'Fantasy': None}
        result = ACDataProcessor.get_policy_data_ids_dict(category_groups, abs_areas, 'genres', 'movieId')
        expected = {
            ('Action',): {1, 2, 3, 4, 5}, ('Drama',): {1, 6}, ('Fantasy',): {1, 2, 4, 5}
        }
        self.assertEqual(result, expected)

    def test_policy_with_three_categories(self):
        """Test a policy with three categories."""
        category_groups = pd.DataFrame({
            'genres': ['Action', 'Drama', 'Fantasy'],
            'movieId': [
                [1, 2, 3, 4, 5],
                [1, 6],
                [1, 2, 4, 5],
            ],
            'num': [5, 2, 4]
        })
        abs_areas = {('Action', 'Drama', 'Fantasy'): None}
        result = ACDataProcessor.get_policy_data_ids_dict(category_groups, abs_areas, 'genres', 'movieId')
        expected = {
            ('Action',): {1, 2, 3, 4, 5}, ('Drama',): {1, 6}, ('Fantasy',): {1, 2, 4, 5},
            ('Action', 'Drama', 'Fantasy'): {1, 2, 3, 4, 5, 6}
        }
        self.assertEqual(result, expected)

    def test_empty_abs_areas(self):
        """Test when `abs_areas` is empty."""
        category_groups = pd.DataFrame({
            'genres': ['Action', 'Drama', 'Fantasy'],
            'movieId': [
                [1, 2, 3, 4, 5],
                [1, 2],
                [1, 2, 4, 5],
            ],
            'num': [5, 2, 4]
        })
        abs_areas = {}
        result = ACDataProcessor.get_policy_data_ids_dict(category_groups, abs_areas, 'genres', 'movieId')
        expected = {
            ('Action',): {1, 2, 3, 4, 5},
            ('Drama',): {1, 2},
            ('Fantasy',): {1, 2, 4, 5}
        }
        self.assertEqual(result, expected)

    def test_overlapping_ids(self):
        """Test with overlapping IDs across categories."""
        category_groups = pd.DataFrame({
            'genres': ['Action', 'Drama', 'Fantasy', 'Comedy'],
            'movieId': [
                [1, 2, 3, 4, 5],
                [1, 6],
                [1, 2, 4, 5],
                [2, 3]
            ],
            'num': [5, 2, 4, 2]
        })
        abs_areas = {('Action', 'Comedy'): None}
        result = ACDataProcessor.get_policy_data_ids_dict(category_groups, abs_areas, 'genres', 'movieId')
        expected = {
            ('Action',): {1, 2, 3, 4, 5}, ('Drama',): {1, 6}, ('Fantasy',): {1, 2, 4, 5}, ('Comedy', ): {2, 3},
            ('Action', 'Comedy'): {1, 2, 3, 4, 5}
        }
        self.assertEqual(result, expected)

    def test_single_element_tuple_policy(self):
        """Test a policy that is a single-element tuple."""
        category_groups = pd.DataFrame({
            'genres': ['Action', 'Drama', 'Fantasy'],
            'movieId': [
                [1, 2, 3, 4, 5],
                [1, 6],
                [1, 2, 4, 5],
            ],
            'num': [5, 2, 4]
        })
        abs_areas = {('Action',): None}
        result = ACDataProcessor.get_policy_data_ids_dict(category_groups, abs_areas, 'genres', 'movieId')
        expected = {
            ('Action',): {1, 2, 3, 4, 5}, ('Drama',): {1, 6}, ('Fantasy',): {1, 2, 4, 5},
        }
        self.assertEqual(result, expected)


if __name__ == '__main__':
    unittest.main()
