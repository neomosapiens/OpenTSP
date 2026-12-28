"""Stale independent-oracle helpers must fail before consuming device results."""
import copy
import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, 'requires optional Torch reference environment')
class ReferenceIdentity(unittest.TestCase):
    def test_current_identity_is_accepted(self):
        from qwen35_reference_identity import reference_identity, validate_reference_identity
        validate_reference_identity({'reference_identity': reference_identity()})

    def test_stale_helper_missing_library_and_changed_version_are_rejected(self):
        from qwen35_reference_identity import reference_identity, validate_reference_identity
        current = reference_identity()
        for kind in ('helper', 'library', 'version', 'missing'):
            value = copy.deepcopy(current)
            if kind == 'helper': value['modules']['reference_numerics'] = '0'*64
            if kind == 'library': value['native'].pop(next(iter(value['native'])))
            if kind == 'version': value['versions']['numpy'] = 'unqualified'
            report = {} if kind == 'missing' else {'reference_identity': value}
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'reference identity'):
                validate_reference_identity(report)


if __name__ == '__main__': unittest.main()
