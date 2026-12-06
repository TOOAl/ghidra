import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.restricted_python_vm import run_numeric_example

SOURCE = ('def calculate_total(price, quantity):\n'
          '    total = price * quantity\n'
          '    return total\n'
          'result = calculate_total(1200, 3)\nprint(result)\n')


class VMTests(unittest.TestCase):
    def test_interpreter_performs_the_approved_product(self):
        out = run_numeric_example(SOURCE)
        self.assertEqual((out['status'], out['captured_print']), ('interpreted_subset', '3600'))
        self.assertTrue(out['interpreter_operations_executed'])
        self.assertFalse(out['python_source_executed'])
        self.assertTrue(out['matches_static_expectation'])

    def test_uncertified_programs_refused_without_running(self):
        for code in (SOURCE + 'open("private.txt").read()\n',
                     SOURCE.replace('total = price * quantity', 'total = dangerous()'),
                     SOURCE.replace('price, quantity', "price: __import__('os').system('echo unsafe'), quantity"),
                     SOURCE.replace('print(result)', 'print(open("private.txt").read())')):
            with self.subTest(code=code):
                r = run_numeric_example(code)
                self.assertEqual(r['status'], 'refused')
                self.assertFalse(r['python_source_executed'])

    def test_budgets(self):
        with self.assertRaises(ValueError):
            run_numeric_example(SOURCE + ' ' * 5000)
        large = SOURCE.replace('1200, 3', '999999999, 999999999')
        # result is under 10^18; supported but still not arbitrary Python.
        self.assertEqual(run_numeric_example(large)['status'], 'interpreted_subset')


if __name__ == '__main__':
    unittest.main()
