import unittest
from strategies.strategy_utils import get_parents_with_bfs


class TestGetParentsInBFS(unittest.TestCase):
    def setUp(self):
        self.abs_areas = {
            ('a',): {1, 2, 3},
            ('b',): {4, 5, 6},
            ('c',): {7, 8, 9},
            ('a', 'b'): {1, 2, 4, 5},
            ('a', 'c'): {1, 2, 7, 8},
            ('b', 'c'): {4, 5, 7, 8},
            ('a', 'b', 'c'): {1, 2, 4, 5, 7, 8},
            ('x', 'y'): {10, 11, 12},
            ('x', 'y', 'z'): {10, 11, 12, 13},
            ('d',): {1, 2, 3, 4, 5},
            ('e',): {3, 4},
            ('f', 'g'): {5, 6, 7},
        }

    def test_direct_parent_found(self):
        """Test when direct parent exists in abs_areas"""
        result = get_parents_with_bfs(('a', 'b'), self.abs_areas)
        self.assertEqual(result, [('b',), ('a',)])

    def test_indirect_parent_found(self):
        """Test when parent is found through BFS"""
        result = get_parents_with_bfs(('a', 'b', 'c'), self.abs_areas)
        # Should return all possible parents by removing one element
        self.assertEqual(len(result), 3)
        self.assertIn(('a', 'b'), result)
        self.assertIn(('a', 'c'), result)
        self.assertIn(('b', 'c'), result)

    def test_no_parent_found(self):
        """Test when no parent exists"""
        result = get_parents_with_bfs(('x', 'y', 'z'), self.abs_areas)
        # Only ('x','y') exists as parent, ('x','z') and ('y','z') don't exist
        self.assertEqual(result, [('x', 'y')])

    def test_single_element_input(self):
        """Test when input has only one element"""
        result = get_parents_with_bfs(('a',), self.abs_areas)
        self.assertEqual(result, [])

    def test_dominant_parent_selection(self):
        """Test selection of dominant parent (largest set)"""
        result = get_parents_with_bfs(('a', 'b', 'c'), self.abs_areas)
        # All parents have same size in this case
        self.assertEqual(len(result), 3)

    def test_non_dominant_parent_selection(self):
        """Test selection of non-dominant parent with dominant_size parameter"""
        # In this case, ('x','y') has size 3, which is less than dominant_size 4
        result = get_parents_with_bfs(('x', 'y', 'z'), self.abs_areas,
                                      prefer_non_dom=True, dominant_size=4)
        # Should select ('x','y') as parent when available
        self.assertEqual(result, [('x', 'y')])

    def test_non_dominant_parent_selection_with_larger_dominant(self):
        """Test non-dominant selection when dominant_size is larger than any parent"""
        # dominant_size is larger than any parent size
        result = get_parents_with_bfs(('a', 'b', 'c'), self.abs_areas,
                                      prefer_non_dom=True, dominant_size=10)
        # Should select the smallest parent
        # All parents have same size in this case, so first one is selected
        self.assertEqual(len(result), 3)

    def test_(self):
        """Test non-dominant selection when dominant_size is larger than any parent"""
        # dominant_size is larger than any parent size
        result = get_parents_with_bfs(('d', 'e', 'f', 'g'), self.abs_areas,
                                      prefer_non_dom=True, dominant_size=10)
        # Should select the smallest parent
        # All parents have same size in this case, so first one is selected
        self.assertEqual(result, [('f', 'g'), ('d',)])


if __name__ == '__main__':
    unittest.main()
