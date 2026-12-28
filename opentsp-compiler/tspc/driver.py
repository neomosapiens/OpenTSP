"""Synchronous device boundary shared by the ISS and physical driver adapters."""
from typing import Mapping, Protocol


DEVICE_PROTOCOL = {
    "version": 1,
    "addressing": "local_chip_indices",
    "synchronous": True,
    "timing_domain": "device_cycles",
    "methods": ["load_object", "write_words", "read_words", "restart", "run", "cycles"],
}


class DeviceSystem(Protocol):
    """All calls complete before returning; restart preserves every SRAM word.

    Chip arguments index the factory's ordered physical-chip allocation. Writes
    consume their buffers synchronously, and reads return owned bytes. A successful
    run returns reason='done'; cycles reports that run's device cycles per chip.
    Optional close releases resources after all calls finish.
    """

    def load_object(self, chip: int, elf: bytes) -> None: ...
    def write_words(self, chip: int, slice: int, address: int, data: bytes) -> None: ...
    def read_words(self, chip: int, slice: int, address: int, count: int) -> bytes: ...
    def restart(self) -> None: ...
    def run(self, *, max_cycles: int) -> Mapping: ...
    def cycles(self, chip: int) -> int: ...


def validate_device(device):
    """Reject an incomplete adapter before loading text or writing resident data."""
    missing = [name for name in DEVICE_PROTOCOL["methods"] if not callable(getattr(device, name, None))]
    if missing:
        raise TypeError("device driver lacks callable methods: " + ", ".join(missing))
    close = getattr(device, "close", None)
    if close is not None and not callable(close):
        raise TypeError("device driver close must be callable when provided")
    return device


def supported_capabilities(execution_kind):
    common = {"static_schedule", "host_stage_forwarding", "quantized_w4a8_v1", "quantized_w4a8_v2", "quantized_w4a8_v3"}
    tensor = {"named_tensor_io", "integer_tensor_results", "f16_tensor_io"}
    if execution_kind == 'tensor_graph':
        return common | tensor | {'native_program_replacement', 'typed_graph_transport_v1'}
    return common | (tensor if execution_kind == "tensor" else {"decoder_batch", "resident_state", "synchronous_decoder_pipeline_v2"})


def validate_cycle_limit(value):
    """SDK cycle domain: exact unsigned integers through u64::MAX-1."""
    if type(value) is not int or not 0 <= value <= 2**64-2:
        raise ValueError('cycle limit must be an integer in [0, 2**64-2]')
    return value


def run_cycles(device, chips):
    """Validate each rank before taking the maximum; bool/negative may hide in max."""
    values=[]
    for chip in range(chips):
        value=device.cycles(chip)
        if type(value) is not int or not 0 <= value <= 2**64-2:
            raise ValueError(f'driver returned invalid cycle count for chip {chip}: {value!r}')
        values.append(value)
    if not values:raise ValueError('cycle reporting requires at least one chip')
    return max(values)
