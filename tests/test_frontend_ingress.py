"""Retired operator syntax is rejected before executing or saving user code."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from factorpool.runner import load_factor
from factorpool.script import ScriptError, parse_source


def source(expression):
    return ('from factorpool import PythonIndicator\n'
            'config={"settings":{"start_date":"2024-01-02","end_date":"2024-01-03","universe":"fixture"},'
            '"data":{"provider":"fixture"},"factor":{}}\n'
            'class Factor(PythonIndicator):\n'
            '    def update(self,input):\n'
            f'        self.value={expression}\n'
            '        return True\n'
            'if __name__ == "__main__":\n'
            '    Factor.run(config)\n')


class FrontendIngressTests(unittest.TestCase):
    def test_cli_rejects_retired_request_fields_and_invalid_workspace(self):
        for extra in ({'frontend_only': True}, {'factor_class': 'Factor'},
                      {'source_mode': 'script'}, {'workspace_config': None}):
            with self.subTest(extra=extra):
                child = subprocess.run([sys.executable, '-m', 'factorpool.script'],
                    input=json.dumps({'source_code':source('input.close'), **extra}),
                    text=True, capture_output=True)
                self.assertEqual(child.returncode, 2)
                self.assertEqual(child.stdout, '')
                self.assertNotIn('Traceback', child.stderr)

    def test_script_preview_and_class_preflight_reject_nonpublic_calls(self):
        for expression in (
            'self.cs.group_mean(input.close,input.volume,input.open)',
            'self.cs.vec_sum((input.open,input.close))',
            'self.cs.trade_when(input.open,input.close,-1)',
            'self.cs.log(input.close)',
        ):
            with self.subTest(expression=expression):
                text = source(expression)
                with self.assertRaises(ScriptError) as caught:
                    parse_source(text)
                self.assertIn('not a public operator', str(caught.exception))
                self.assertIn('line', str(caught.exception))
                child = subprocess.run([sys.executable, '-m', 'factorpool.script'],
                    input=json.dumps({'source_code':text}),
                    text=True, capture_output=True)
                self.assertEqual(child.returncode, 2)
                self.assertIn('not a public operator', child.stderr)
                self.assertNotIn('Traceback', child.stderr)
                self.assertEqual(child.stdout, '')

    def test_script_preflight_without_config_does_not_execute_code(self):
        text = ('from factorpool import PythonIndicator\n'
                'raise RuntimeError("user module must not execute")\n'
                'class Factor(PythonIndicator):\n'
                '    def update(self,input):\n'
                '        self.value=self.log(self.max(input.close,input.open))\n'
                '        return True\n'
                'if __name__ == "__main__":\n    Factor.run()\n')
        child = subprocess.run([sys.executable, '-m', 'factorpool.script'],
            input=json.dumps({'source_code':text, 'workspace_config':{
                'settings':{'start_date':'2024-01-02','end_date':'2024-01-03','universe':'fixture'},
                'data':{'provider':'fixture'},'factor':{}}}),
            text=True, capture_output=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(json.loads(child.stdout)['factor_class'], 'Factor')
        self.assertEqual(json.loads(child.stdout)['source_config'], {})

    def test_retired_class_is_rejected_before_any_module_side_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            path, marker = Path(directory)/'factor.py', Path(directory)/'executed'
            text = ('from pathlib import Path\n'
                    f'Path({str(marker)!r}).write_text("executed")\n'
                    + source('self.cs.sqrt(input.close)'))
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, 'not a public operator'):
                load_factor(path, 'Factor', {})
            self.assertFalse(marker.exists())

    def test_foreign_base_class_cannot_bypass_the_pool_operator_frontend(self):
        text = ('from factortrader import PythonIndicator\n'
                'class OldFactor(PythonIndicator):\n'
                '    def update(self, input):\n'
                '        self.value = input.close\n'
                '        return True\n'
                'if __name__ == "__main__":\n'
                '    OldFactor.run()\n')
        with self.assertRaisesRegex(ScriptError, 'factorpool'):
            parse_source(text)


if __name__ == '__main__':
    unittest.main()
