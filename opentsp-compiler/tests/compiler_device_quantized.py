"""All original fixed, per-row and per-group serving quantization histories against eager execution."""
from compiler_device_serving import run, selected


if __name__ == "__main__":
    run(selected({"quantized_linear", "quantized_linear_dynamic", "quantized_linear_groupwise"}), 21)
