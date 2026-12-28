"""Engine-neutral device errors."""


class DeviceFault(RuntimeError):
    def __init__(self, code, message, *, scope, recoverable, pre_side_effect, failing_chips=()):
        super().__init__(message)
        self.code = code
        self.message = message
        self.scope = scope
        self.recoverable = recoverable
        self.pre_side_effect = pre_side_effect
        self.failing_chips = tuple(failing_chips)

    def after_side_effects(self, *, scope=None):
        """Propagate a fault through a call that already committed device writes."""
        if not self.pre_side_effect and (scope is None or scope == self.scope):
            return self
        return DeviceFault(self.code, self.message, scope=scope or self.scope, recoverable=False,
                           pre_side_effect=False, failing_chips=self.failing_chips)


def request_fault(error):
    """Whether an error belongs to one request and left the device and its state ready for the next one."""
    return isinstance(error, DeviceFault) and error.scope == "request" and error.recoverable


class AdmissionError(DeviceFault):
    def __init__(self, message):
        super().__init__("ADMISSION_REJECTED", message, scope="cluster",
                         recoverable=True, pre_side_effect=True)


class TimingMismatchFault(DeviceFault):
    def __init__(self, stage_id, expected, actual, chips):
        super().__init__("TIMING_MISMATCH", f"stage {stage_id}: expected {expected} cycles, got {actual}",
                         scope="replica", recoverable=False, pre_side_effect=False, failing_chips=chips)
