"""Public static collective construction boundary; native semantics run separately."""
import unittest

from tspc import collectives


class StaticCollectiveConstruction(unittest.TestCase):
    def test_constructs_all_four_modules(self):
        for name, vectors, inputs, outputs in (("all_reduce", 3, 9, 9),
                                               ("reduce_scatter", 3, 9, 3),
                                               ("all_gather", 3, 3, 9),
                                               ("all_to_all", 1, 9, 9)):
            with self.subTest(name=name):
                text = getattr(collectives, name)([2, 0, 1], vectors, lanes=16)
                self.assertIn(f"tsp_part.{name}", text)
                self.assertIn("chips [2, 0, 1]", text)
                signature = next(line for line in text.splitlines() if "func.func @tile(" in line)
                arguments, returns = signature.split(" -> ")
                self.assertEqual(arguments.count("vector<16xf32>"), inputs)
                self.assertEqual(returns.count("vector<16xf32>"), outputs)

    def test_zero_owner_and_uneven_counts_are_preserved(self):
        for emit in (collectives.reduce_scatter, collectives.all_gather):
            text = emit([2, 0, 1], 3, lanes=16, dtype="f16", counts=[0, 2, 1], algorithm="tree")
            self.assertIn("counts [0, 2, 1]", text)
            self.assertIn('algo "tree"', text)

    def test_invalid_chips_and_sizes_reject(self):
        for emit in (collectives.all_reduce, collectives.reduce_scatter, collectives.all_gather, collectives.all_to_all):
            for chips in ([], [0, 0], [-1], [True], [1.0]):
                with self.subTest(emit=emit.__name__, chips=chips), self.assertRaises(ValueError):
                    emit(chips, 1, lanes=16)
            for options in ({"lanes": 0}, {"lanes": True}, {"lanes": 16, "dtype": "bf16"},
                            {"lanes": 16, "algorithm": 'auto"; injected'}):
                with self.subTest(emit=emit.__name__, options=options), self.assertRaises(ValueError):
                    emit([0], 1, **options)
            for vectors in (0, -1, True, 1.5):
                with self.subTest(emit=emit.__name__, vectors=vectors), self.assertRaises(ValueError):
                    emit([0], vectors, lanes=16)

    def test_counts_match_the_vector_ownership_contract(self):
        for emit in (collectives.reduce_scatter, collectives.all_gather):
            for counts in ([1], [1, 1, 0], [-1, 2, 2], [True, 1, 1]):
                with self.subTest(emit=emit.__name__, counts=counts), self.assertRaises(ValueError):
                    emit([2, 0, 1], 3, lanes=16, counts=counts)

    def test_reduction_kind_tree_and_algorithm_are_checked(self):
        for emit in (collectives.all_reduce, collectives.reduce_scatter):
            for options in ({"kind": "mul"}, {"tree": "random"}, {"algorithm": "direct" if emit == collectives.all_reduce else "one_shot"}):
                with self.subTest(emit=emit.__name__, options=options), self.assertRaises(ValueError):
                    emit([0], 1, lanes=16, **options)


if __name__ == "__main__":
    unittest.main()
