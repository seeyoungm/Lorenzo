import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from lorenzo_circuit.__main__ import export
from lorenzo_circuit.compiler import model_from_json_bytes
from lorenzo_circuit.pinned import load_mdai


class ReceiptTest(unittest.TestCase):
    def test_unpinned_bytes_not_executed(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'reader.py'
            touched=Path(d)/'executed'
            p.write_text(f"open({str(touched)!r},'w').close()")
            with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):
                load_mdai(p)
            self.assertFalse(touched.exists())

    def test_duplicate_model_keys(self):
        with self.assertRaisesRegex(ValueError,'duplicate JSON key: schema'):
            model_from_json_bytes(b'{"schema":"lorenzo-aig/v0","schema":"other"}')

    @unittest.skipUnless(os.environ.get('MDAI_AIG'),'MDAI_AIG required for external parser integration')
    def test_cli_receipt_and_counterexample(self):
        with TemporaryDirectory() as d:
            d=Path(d)
            source=Path('examples/threshold-lut.json')
            manifest=export(source,d)
            good=d/'reference.aag'
            def run(circuit,name):
                receipt=d/name
                p=subprocess.run([sys.executable,'-m','lorenzo_circuit','verify-small',str(source),str(circuit),
                                  '--mdai-aig',os.environ['MDAI_AIG'],'--receipt',str(receipt)],
                                 text=True,capture_output=True)
                return p.returncode,json.loads(receipt.read_text())
            rc,checked=run(good,'good.json')
            self.assertEqual(rc,0)
            self.assertEqual(checked['status'],'exhaustive_equivalent')
            self.assertEqual(checked['model_sha256'],manifest['model_sha256'])
            self.assertEqual(checked['aag_sha256'],manifest['aag_sha256'])
            lines=good.read_text().splitlines()
            lines[5]=str(int(lines[5])^1)
            bad=d/'bad.aag'
            bad.write_text('\n'.join(lines)+'\n')
            rc,wrong=run(bad,'bad.json')
            self.assertEqual(rc,1)
            self.assertEqual(wrong['status'],'sat')
            self.assertNotEqual(wrong['aag_sha256'],manifest['aag_sha256'])
