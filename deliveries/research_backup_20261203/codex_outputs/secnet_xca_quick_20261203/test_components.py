import unittest,runpy
from pathlib import Path
class IntegrationTests(unittest.TestCase):
 def test_three_variants(self):
  runpy.run_path(str(Path(__file__).with_name("verify_integration.py")),run_name="__main__")
