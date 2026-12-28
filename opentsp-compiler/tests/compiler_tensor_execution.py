"""Keep the complete semantic tensor suite and its independent expectations unchanged."""
from compiler_ir1_replay import qualify

if __name__ == "__main__":
    qualify([
        ("historicalir", "compiler_operator_execution.py", 219),
        ("dynamicir", "compiler_dynamic_check.py", 17),
        ("precision", "compiler_precision_check.py", 22),
        ("containers", "compiler_container_check.py", 17),
        ("regions", "compiler_region_check.py", 24),
        ("ranking", "compiler_ranking_check.py", 28),
        ("gatherir", "compiler_index_execution.py", 38),
    ])
