"""CPU-only checks for migration integrity and archive/path handling."""
import ast
import hashlib
import io
import json
import sys
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mssf_pp.baseline import verify_archive, write_entry
from mssf_pp.paths import absolute_path, artifact_path


class Normalize(ast.NodeTransformer):
    def visit_Import(self,node): return None
    def visit_ImportFrom(self,node): return None
    def visit_Constant(self,node):
        if isinstance(node.value,str) and node.value.startswith('Course'):
            node.value = node.value[6:]
        return node
    def visit_Call(self,node):
        node = self.generic_visit(node)
        if isinstance(node.func,ast.Attribute) and node.func.attr=='register_module':
            node.keywords = []
        return node


class ProjectTests(unittest.TestCase):
    def test_runtime_hash(self):
        lock = json.loads((ROOT/'environment/runtime-lock.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'environment/mssf-runtime.zip').read_bytes()).hexdigest(),lock['archive_sha256'])

    def test_computation_matches_original_ast(self):
        # Compare actual baseline classes inside the sealed dependency. Imports,
        # registry aliases and registry type strings are the permitted changes.
        records = json.loads((ROOT/'environment/extraction.json').read_text())['files']
        with zipfile.ZipFile(ROOT/'environment/mssf-runtime.zip') as archive:
            for record in records:
                with self.subTest(file=record['target']):
                    original = archive.read(record['source']).decode('utf-8')
                    extracted = (ROOT/record['target']).read_text(encoding='utf-8')
                    self.assertEqual(ast.dump(Normalize().visit(ast.parse(original))),
                                     ast.dump(Normalize().visit(ast.parse(extracted))))

    def test_all_code_parses_as_python39(self):
        for directory in ['mssf_pp','scripts','environment']:
            for path in (ROOT/directory).rglob('*.py'):
                ast.parse(path.read_text(encoding='utf-8'),filename=str(path),feature_version=(3,9))

    def test_server_output_restriction(self):
        allowed = ROOT/'runs'/'allowed'
        with patch('mssf_pp.paths.SERVER_ROOT',allowed):
            self.assertEqual(artifact_path(str(allowed/'run'),server=True),allowed/'run')
            with self.assertRaises(ValueError): artifact_path(str(ROOT/'outside'),server=True)
        with self.assertRaises(ValueError): absolute_path('relative/output')

    def test_archive_hash_and_traversal(self):
        archive = io.BytesIO()
        entries = {}
        with zipfile.ZipFile(archive,'w') as z:
            write_entry(z,entries,'source/model.py',b'pass\n')
            z.writestr('manifest.json',json.dumps({'schema_version':1,'files':entries}))
        self.assertEqual(len(verify_archive(archive)['files']),1)
        bad = io.BytesIO()
        with zipfile.ZipFile(bad,'w') as z:
            z.writestr('../escape.py',b'pass')
            z.writestr('manifest.json',json.dumps({'schema_version':1,'files':{}}))
        with self.assertRaises(ValueError): verify_archive(bad)
        entries['source/model.py']['sha256']='0'*64
        corrupt = io.BytesIO()
        with zipfile.ZipFile(corrupt,'w') as z:
            z.writestr('source/model.py',b'pass\n')
            z.writestr('manifest.json',json.dumps({'schema_version':1,'files':entries}))
        with self.assertRaises(ValueError): verify_archive(corrupt)


if __name__=='__main__': unittest.main()
