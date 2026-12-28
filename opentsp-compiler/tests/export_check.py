"""Source-export controls; run from the sdist with --tool tools/stage_opentsp.py."""
import argparse
import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

TOOL=None


class ExportControls(unittest.TestCase):
    def archive(self, root, members):
        path=root/'source.tar'
        with tarfile.open(path,'w') as tar:
            for name,kind in members:
                item=tarfile.TarInfo(name)
                if kind=='file':
                    item.size=4;item.mode=0o755;tar.addfile(item,io.BytesIO(b'text'))
                else:item.type=tarfile.SYMTYPE;item.linkname='/outside';tar.addfile(item)
        return path

    def test_archive_validation_precedes_every_write(self):
        for members in ([('root/okay','file'),('../outside','file')],
                        [('root/okay','file'),('root/link','link')],
                        [('root/a','file'),('root/a','file')],
                        [('one/a','file'),('two/a','file')],[('root/.git/config','file')],[]):
            with self.subTest(members=members),tempfile.TemporaryDirectory() as work:
                root=Path(work);target=root/'target';target.mkdir()
                with self.assertRaises(ValueError):TOOL.extract(self.archive(root,members),target,strip_root=True)
                self.assertEqual(list(target.iterdir()),[])

    def test_source_files_preserve_content_and_executable_mode(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work);target=root/'target';target.mkdir()
            TOOL.extract(self.archive(root,[('root/tools/build.sh','file')]),target,strip_root=True)
            self.assertEqual((target/'tools/build.sh').read_bytes(),b'text')
            self.assertTrue((target/'tools/build.sh').stat().st_mode & 0o111)

    def test_output_cannot_modify_upstream_or_existing_directory(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work);upstream=root/'upstream';upstream.mkdir()
            for output in (upstream,upstream/'new',root):
                with self.subTest(output=output),self.assertRaises(ValueError):
                    TOOL.stage(root/'absent.tar',upstream,output)
            self.assertEqual(list(upstream.iterdir()),[])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--tool',type=Path,required=True)
    args,rest=parser.parse_known_args()
    spec=importlib.util.spec_from_file_location('stage_opentsp',args.tool);TOOL=importlib.util.module_from_spec(spec);spec.loader.exec_module(TOOL)
    unittest.main(argv=['export_check',*rest])
