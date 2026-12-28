"""Exercise live framework, state, collective and composite steps with independent histories."""
from compiler_ir1_replay import qualify

if __name__ == "__main__":
    qualify([
        ("stateir", "compiler_state_check.py", 15),
        ("aliasir", "compiler_alias_execution.py", 12),
        ("projectionir", "compiler_projection_execution.py", 16),
        ("controlir", "compiler_dialect_execution.py", 11),
        ("collectiveir", "compiler_collective_execution.py", 200),
        ("servingir", "compiler_serving_semantics.py", 91),
    ])
