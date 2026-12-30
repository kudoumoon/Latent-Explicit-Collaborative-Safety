"""Check that experimental modules called via python -m have an executable guard."""
import ast
from pathlib import Path
import unittest


class Entrypoints(unittest.TestCase):
    def test_guards(self):
        package = Path(__file__).resolve().parents[1]/'experiments'/'E4_68M_relations'
        checked = set()
        for path in package.glob('*.py'):
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, ast.If) and '__name__' in ast.unparse(node.test):
                    with self.subTest(path=path.name):
                        self.assertEqual(ast.unparse(node.test), "__name__ == '__main__'")
                        checked.add(path.stem)
        self.assertTrue({'material_exchange', 'material_fit', 'material_score',
                         'material_audit', 'ray_score', 'capture'} <= checked)
