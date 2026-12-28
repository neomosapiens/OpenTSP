"""Bounded atomic cache publication and validation, independent of native tools."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def build(directory):
    (directory/'payload').write_bytes(b'compiled artifact')
    (directory/'index.json').write_text(json.dumps({'sha256':sha256(b'compiled artifact').hexdigest()}))


def validate(index):
    data=json.loads(index.read_text())
    if sha256((index.parent/'payload').read_bytes()).hexdigest()!=data['sha256']:
        raise ValueError('corrupt artifact')


class ArtifactCache(unittest.TestCase):
    def test_interrupted_build_is_reclaimed_under_the_root_lock(self):
        from tspc.artifact_cache import ArtifactCache, artifact_key
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'cache'
            key = artifact_key({'interrupted': True})
            child = subprocess.run([sys.executable, '-c', '''
import os, sys
from tspc.artifact_cache import ArtifactCache
def interrupted(directory):
    (directory/'partial').write_bytes(b'large unfinished output')
    os._exit(85)
ArtifactCache(sys.argv[1]).get_or_build(sys.argv[2], 'index.json', interrupted, lambda _: None)
''', str(root), key], env=dict(os.environ))
            self.assertEqual(child.returncode, 85)
            self.assertTrue(list(root.glob('.building-*')))
            outside = Path(temp)/'unrelated'
            outside.mkdir()
            (outside/'keep').write_text('keep')
            (root/'.building-symlink').symlink_to(outside, target_is_directory=True)
            ArtifactCache(root).get_or_build(key, 'index.json', build, validate)
            self.assertEqual(list(root.glob('.building-*')), [])
            self.assertEqual((outside/'keep').read_text(), 'keep')

    def test_keys_bind_canonical_descriptors(self):
        from tspc.artifact_cache import artifact_key
        self.assertEqual(artifact_key({'profile':'mini','shape':[1,4]}),
                         artifact_key({'shape':[1,4],'profile':'mini'}))
        self.assertNotEqual(artifact_key({'profile':'mini'}),artifact_key({'profile':'ref'}))
        with self.assertRaises(ValueError):artifact_key({'invalid':float('nan')})

    def test_invalid_bounds_and_paths_reject_before_building(self):
        from tspc.artifact_cache import ArtifactCache, artifact_key
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'cache'
            for bound in (0,-1,True,1.5):
                with self.subTest(bound=bound),self.assertRaises(ValueError):ArtifactCache(root,max_entries=bound)
            self.assertFalse(root.exists())
            cache=ArtifactCache(root,max_entries=2)
            for key,index in (('../escape','index.json'),(artifact_key({}),'../escape.json'),('g'*64,'index.json')):
                with self.subTest(key=key,index=index),self.assertRaises(ValueError):
                    cache.get_or_build(key,index,lambda _:self.fail('builder called'),validate)

    def test_publish_then_revalidate_each_hit(self):
        from tspc.artifact_cache import ArtifactCache, artifact_key
        with tempfile.TemporaryDirectory() as temp:
            cache=ArtifactCache(temp,max_entries=2); key=artifact_key({'shape':[1,4]}); calls=[]
            def builder(directory):calls.append(directory);build(directory)
            def first_validate(index):
                self.assertFalse((Path(temp)/key).exists());validate(index)
            result=cache.get_or_build(key,'index.json',builder,first_validate)
            self.assertEqual(result,Path(temp)/key/'index.json')
            self.assertEqual(cache.get_or_build(key,'index.json',builder,validate),result)
            self.assertEqual(len(calls),1)
            (result.parent/'payload').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'corrupt'):
                cache.get_or_build(key,'index.json',builder,validate)
            self.assertEqual(len(calls),1)

    def test_failed_build_or_validation_never_publishes_or_removes_good_entries(self):
        from tspc.artifact_cache import ArtifactCache, artifact_key
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cache=ArtifactCache(root,max_entries=3)
            good=cache.get_or_build(artifact_key({'good':1}),'index.json',build,validate)
            for failure in ('builder','validation'):
                key=artifact_key({'failure':failure})
                def builder(directory):
                    build(directory)
                    if failure=='builder':raise RuntimeError('compile failed')
                def validator(index):
                    validate(index)
                    raise RuntimeError('admission failed')
                with self.assertRaises(RuntimeError):cache.get_or_build(key,'index.json',builder,validator)
                self.assertFalse((root/key).exists())
                self.assertEqual(list(root.glob('.building-*')),[])
                validate(good)

    def test_cache_capacity_refuses_new_entries_but_allows_valid_hits(self):
        from tspc.artifact_cache import ArtifactCache, CacheCapacityError, artifact_key
        with tempfile.TemporaryDirectory() as temp:
            cache=ArtifactCache(temp,max_entries=1);key=artifact_key({'shape':[1,4]})
            first=cache.get_or_build(key,'index.json',build,validate)
            with self.assertRaises(CacheCapacityError):
                cache.get_or_build(artifact_key({'shape':[1,5]}),'index.json',lambda _:self.fail('builder called'),validate)
            self.assertEqual(cache.get_or_build(key,'index.json',build,validate),first)

    def test_concurrent_callers_share_one_complete_build(self):
        from tspc.artifact_cache import ArtifactCache, artifact_key
        with tempfile.TemporaryDirectory() as temp:
            key=artifact_key({'profile':'mini'});calls=[]
            def builder(directory):calls.append(directory);build(directory)
            def load(_):return ArtifactCache(temp,max_entries=1).get_or_build(key,'index.json',builder,validate)
            with ThreadPoolExecutor(max_workers=4) as pool:paths=list(pool.map(load,range(8)))
            self.assertEqual(len(set(paths)),1)
            self.assertEqual(len(calls),1)
            validate(paths[0])


if __name__=='__main__':unittest.main()
