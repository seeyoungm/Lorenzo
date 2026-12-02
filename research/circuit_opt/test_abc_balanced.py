import unittest

from .abc_balanced import cec_result


class ABCStatusTests(unittest.TestCase):
    def test_only_explicit_success_is_equivalence(self):
        self.assertEqual(cec_result('Networks are equivalent. Time = 0.34 sec\n', 0),
                         'equivalent')
        self.assertEqual(cec_result('Networks are equivalent.\n', 1), 'inconclusive')
        self.assertEqual(cec_result('ABC command line: "cec input.aig abc.aig".\n', 0),
                         'inconclusive')

    def test_different_and_undecided_are_not_equivalence(self):
        self.assertEqual(cec_result('Networks are NOT EQUIVALENT.\n', 0), 'different')
        self.assertEqual(cec_result('Networks are undecided.\n', 0), 'inconclusive')
        self.assertEqual(cec_result('Networks are equivalent.\nNetworks are NOT EQUIVALENT.\n', 0),
                         'different')
