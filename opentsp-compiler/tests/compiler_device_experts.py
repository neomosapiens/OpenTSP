"""Both activation choices, weight orders and half-rounding decisions of the expert mixture."""
from compiler_device_attention import run


if __name__ == "__main__":
    run({"moe_ffn"}, 7)
