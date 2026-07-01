"""
usb3101.py

Small convenience wrapper for the Digilent / Measurement Computing USB-3101
analog-output DAQ using MCC Universal Library for Python on Windows (`mcculw`).

Install on Windows:
    1) Install MCC/Digilent Universal Library + InstaCal.
    2) pip install mcculw

Basic use:
    from usb3101 import USB3101

    with USB3101() as daq:
        daq.set_voltage(0, 2.5)                  # AO0 = +2.5 V
        daq.set_voltages({0: 1.0, 1: 2.0})       # AO0/AO1 sequential update
        daq.set_voltages({0: 0.0, 1: 5.0}, simultaneous=True)
        daq.digital_write_port(0x0F)
        print(daq.digital_read_port())

Notes:
    - This module targets the USB-3101, not USB-3101FS. The USB-3101 has four
      analog voltage output channels, selectable +/-10 V or 0..10 V ranges,
      8 AUXPORT digital I/O lines, and counter I/O.
    - `mcculw` is Windows-only. On Linux, Digilent/MCC uses `uldaq`; the API is
      different, so this module intentionally does not try to hide both APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:  # Import lazily enough that this file can still be inspected on non-Windows hosts.
    from mcculw import ul
    from mcculw.device_info import DaqDeviceInfo
    from mcculw.enums import (
        BoardInfo,
        DigitalIODirection,
        DigitalPortType,
        InfoType,
        InterfaceType,
        ScanOptions,
        ULRange,
    )
    from mcculw.ul import ULError
except Exception as exc:  # pragma: no cover - requires Windows + MCC UL runtime
    ul = None
    DaqDeviceInfo = None
    BoardInfo = None
    DigitalIODirection = None
    DigitalPortType = None
    InfoType = None
    InterfaceType = None
    ScanOptions = None
    ULRange = None
    ULError = Exception
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass(frozen=True)
class DeviceSummary:
    """Minimal information returned by `list_usb3101_devices()`."""

    product_name: str
    unique_id: str
    product_id: Optional[int] = None


RangeName = Union[str, Any]
VoltageMap = Union[Mapping[int, float], Sequence[float]]


class USB3101Error(RuntimeError):
    """Raised for wrapper-level errors."""


class USB3101:
    """
    Convenience API for one USB-3101 board.

    Parameters
    ----------
    board_num:
        Universal Library board number to assign/use.
    ao_range:
        "bip10" for +/-10 V or "uni10" for 0..10 V. You may also pass
        `mcculw.enums.ULRange.BIP10VOLTS` or `ULRange.UNI10VOLTS`.
    serial:
        Optional unique_id / serial filter when multiple DAQs are attached.
    use_device_detection:
        True: call `ignore_instacal()`, discover the device, then
        `create_daq_device()`.
        False: use an already configured InstaCal board number.
    strict_model:
        When True, automatic detection only accepts product names containing
        "USB-3101". Disable for quick testing with related USB-3100-series boards.
    """

    CHANNELS = (0, 1, 2, 3)
    DIO_BITS = tuple(range(8))

    def __init__(
        self,
        board_num: int = 0,
        ao_range: RangeName = "bip10",
        serial: Optional[str] = None,
        use_device_detection: bool = True,
        strict_model: bool = True,
    ) -> None:
        _require_mcculw()
        self.board_num = int(board_num)
        self.ao_range = _coerce_range(ao_range)
        self.serial = serial
        self.use_device_detection = bool(use_device_detection)
        self.strict_model = bool(strict_model)
        self._created_by_this_instance = False
        self._connected = False
        self.device_info: Optional[Any] = None
        self.product_name: Optional[str] = None
        self.unique_id: Optional[str] = None

    def __enter__(self) -> "USB3101":
        return self.connect()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(reset_outputs=False)

    # ------------------------------------------------------------------
    # Connection and configuration
    # ------------------------------------------------------------------
    def connect(self) -> "USB3101":
        """Open/connect the device and return `self`."""
        if self._connected:
            return self

        if self.use_device_detection:
            # Per MCC documentation, ignore_instacal() must be the first UL call
            # in a process when used.
            ul.ignore_instacal()
            descriptor = self._find_descriptor()
            ul.create_daq_device(self.board_num, descriptor)
            self._created_by_this_instance = True
            self.product_name = getattr(descriptor, "product_name", None)
            self.unique_id = getattr(descriptor, "unique_id", None)
        else:
            # Board must already be configured in InstaCal as `board_num`.
            self.product_name = ul.get_board_name(self.board_num)
            self.unique_id = None

        self.device_info = DaqDeviceInfo(self.board_num)
        if hasattr(self.device_info, "supports_analog_output"):
            if not self.device_info.supports_analog_output:
                raise USB3101Error("Connected board does not report analog-output support.")

        self._connected = True
        return self

    def close(self, reset_outputs: bool = False) -> None:
        """
        Release the device if this instance created it.

        Parameters
        ----------
        reset_outputs:
            If True, write 0 V to AO0..AO3 before releasing.
        """
        if not self._connected:
            return
        try:
            if reset_outputs:
                self.zero_all()
        finally:
            if self.use_device_detection and self._created_by_this_instance:
                ul.release_daq_device(self.board_num)
            self._created_by_this_instance = False
            self._connected = False

    def flash_led(self) -> None:
        """Flash the DAQ LED to identify the hardware."""
        self._ensure_connected()
        ul.flash_led(self.board_num)

    def set_ao_range(self, ao_range: RangeName, channels: Iterable[int] = CHANNELS) -> None:
        """
        Configure the D/A voltage range for one or more channels.

        The USB-3101 supports +/-10 V and 0..10 V voltage ranges. This updates the
        runtime UL configuration. You can also configure ranges in InstaCal.
        """
        self._ensure_connected()
        rng = _coerce_range(ao_range)
        for ch in channels:
            _validate_channel(ch)
            ul.set_config(InfoType.BOARDINFO, self.board_num, int(ch), BoardInfo.DACRANGE, int(rng))
        self.ao_range = rng

    def get_ao_range(self, channel: int = 0) -> int:
        """Return the current UL D/A range code for a channel."""
        self._ensure_connected()
        _validate_channel(channel)
        return int(ul.get_config(InfoType.BOARDINFO, self.board_num, channel, BoardInfo.DACRANGE))

    # ------------------------------------------------------------------
    # Analog output
    # ------------------------------------------------------------------
    def set_voltage(self, channel: int, voltage: float) -> None:
        """Write a voltage to one analog-output channel using `v_out()`."""
        self._ensure_connected()
        _validate_channel(channel)
        self._validate_voltage(voltage)
        ul.v_out(self.board_num, int(channel), self.ao_range, float(voltage))

    def set_raw(self, channel: int, value: int) -> None:
        """
        Write a raw 16-bit DAC count to one AO channel using `a_out()`.

        Normally `set_voltage()` is preferred.
        """
        self._ensure_connected()
        _validate_channel(channel)
        value = int(value)
        if not 0 <= value <= 65535:
            raise ValueError("Raw DAC value must be in 0..65535 for USB-3101.")
        ul.a_out(self.board_num, int(channel), self.ao_range, value)

    def set_voltages(self, values: VoltageMap, simultaneous: bool = False) -> None:
        """
        Write multiple analog-output channels.

        Parameters
        ----------
        values:
            Either {channel: voltage, ...} or a sequence for channels starting at 0.
            For simultaneous=True, channels must be contiguous, e.g. {0: 1, 1: 2}
            or {1: 1, 2: 2, 3: 3}.
        simultaneous:
            False writes each channel with `v_out()`.
            True uses `a_out_scan(..., ScanOptions.SIMULTANEOUS)` with raw DAC counts.
        """
        self._ensure_connected()
        channel_values = _normalize_voltage_map(values)
        if not channel_values:
            return

        for ch, volts in channel_values.items():
            _validate_channel(ch)
            self._validate_voltage(volts)

        if not simultaneous:
            for ch, volts in channel_values.items():
                ul.v_out(self.board_num, ch, self.ao_range, float(volts))
            return

        low = min(channel_values)
        high = max(channel_values)
        expected = set(range(low, high + 1))
        if set(channel_values) != expected:
            raise ValueError("simultaneous=True requires contiguous channels.")

        counts = [self.voltage_to_counts(channel_values[ch]) for ch in range(low, high + 1)]
        self._a_out_scan_raw(low, high, counts, simultaneous=True)

    def zero_all(self) -> None:
        """Set all four AO channels to 0 V."""
        self.set_voltages({ch: 0.0 for ch in self.CHANNELS})

    def voltage_to_counts(self, voltage: float) -> int:
        """Convert volts to the USB-3101 16-bit DAC count using UL calibration."""
        self._ensure_connected()
        self._validate_voltage(voltage)
        return int(ul.from_eng_units(self.board_num, self.ao_range, float(voltage)))

    def counts_to_voltage(self, counts: int) -> float:
        """Convert a 16-bit DAC/ADC count to engineering units using UL calibration."""
        self._ensure_connected()
        if not 0 <= int(counts) <= 65535:
            raise ValueError("Counts must be in 0..65535.")
        return float(ul.to_eng_units(self.board_num, self.ao_range, int(counts)))

    # ------------------------------------------------------------------
    # Digital I/O: AUXPORT, bits 0..7
    # ------------------------------------------------------------------
    def configure_digital_port(self, direction: str = "out") -> None:
        """Configure AUXPORT as input or output."""
        self._ensure_connected()
        direction_enum = _coerce_dio_direction(direction)
        ul.d_config_port(self.board_num, DigitalPortType.AUXPORT, direction_enum)

    def configure_digital_bit(self, bit: int, direction: str = "out") -> None:
        """Configure one AUXPORT bit as input or output."""
        self._ensure_connected()
        _validate_bit(bit)
        direction_enum = _coerce_dio_direction(direction)
        ul.d_config_bit(self.board_num, DigitalPortType.AUXPORT, int(bit), direction_enum)

    def digital_write_port(self, value: int, configure: bool = True) -> None:
        """Write an 8-bit value to AUXPORT."""
        self._ensure_connected()
        value = int(value)
        if not 0 <= value <= 0xFF:
            raise ValueError("Digital port value must be in 0..255.")
        if configure:
            self.configure_digital_port("out")
        ul.d_out(self.board_num, DigitalPortType.AUXPORT, value)

    def digital_read_port(self, configure: bool = False) -> int:
        """Read the 8-bit AUXPORT value."""
        self._ensure_connected()
        if configure:
            self.configure_digital_port("in")
        return int(ul.d_in(self.board_num, DigitalPortType.AUXPORT))

    def digital_write_bit(self, bit: int, value: Union[bool, int], configure: bool = True) -> None:
        """Set one AUXPORT bit."""
        self._ensure_connected()
        _validate_bit(bit)
        bit_value = 1 if bool(value) else 0
        if configure:
            self.configure_digital_bit(bit, "out")
        ul.d_bit_out(self.board_num, DigitalPortType.AUXPORT, int(bit), bit_value)

    def digital_read_bit(self, bit: int, configure: bool = False) -> int:
        """Read one AUXPORT bit. Returns 0 or 1."""
        self._ensure_connected()
        _validate_bit(bit)
        if configure:
            self.configure_digital_bit(bit, "in")
        return int(ul.d_bit_in(self.board_num, DigitalPortType.AUXPORT, int(bit)))

    # ------------------------------------------------------------------
    # Counter I/O
    # ------------------------------------------------------------------
    def read_counter(self, counter_num: int = 1) -> int:
        """Read a 32-bit counter value. Default counter number follows UL docs for USB-3101."""
        self._ensure_connected()
        return int(ul.c_in_32(self.board_num, int(counter_num)))

    def clear_counter(self, counter_num: int = 1) -> None:
        """Clear/reset a counter value to zero."""
        self._ensure_connected()
        ul.c_clear(self.board_num, int(counter_num))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _find_descriptor(self) -> Any:
        descriptors = ul.get_daq_device_inventory(InterfaceType.USB)
        matches = []
        for desc in descriptors:
            name = str(getattr(desc, "product_name", ""))
            uid = str(getattr(desc, "unique_id", ""))
            if self.strict_model and "USB-3101" not in name.upper():
                continue
            if self.serial and self.serial not in (uid, name):
                continue
            matches.append(desc)

        if not matches:
            available = [
                f"{getattr(d, 'product_name', '<unknown>')} ({getattr(d, 'unique_id', 'no-id')})"
                for d in descriptors
            ]
            raise USB3101Error(
                "No USB-3101 device found. Available USB DAQ devices: "
                + (", ".join(available) if available else "none")
            )
        return matches[0]

    def _a_out_scan_raw(self, low_chan: int, high_chan: int, counts: Sequence[int], simultaneous: bool) -> None:
        count = len(counts)
        memhandle = ul.win_buf_alloc(count)
        if not memhandle:
            raise USB3101Error("Could not allocate UL output buffer.")
        try:
            import ctypes

            data = ctypes.cast(memhandle, ctypes.POINTER(ctypes.c_ushort))
            for i, value in enumerate(counts):
                data[i] = int(value)
            options = ScanOptions.SIMULTANEOUS if simultaneous else ScanOptions.FOREGROUND
            ul.a_out_scan(self.board_num, low_chan, high_chan, count, 0, self.ao_range, memhandle, options)
        finally:
            ul.win_buf_free(memhandle)

    def _validate_voltage(self, voltage: float) -> None:
        voltage = float(voltage)
        name = getattr(self.ao_range, "name", str(self.ao_range)).upper()
        if "UNI10" in name or "UNI" in name:
            if not 0.0 <= voltage <= 10.0:
                raise ValueError("Voltage must be between 0 and 10 V for UNI10VOLTS range.")
        else:
            if not -10.0 <= voltage <= 10.0:
                raise ValueError("Voltage must be between -10 and +10 V for BIP10VOLTS range.")

    def _ensure_connected(self) -> None:
        if not self._connected:
            self.connect()


# ----------------------------------------------------------------------
# Module-level helpers
# ----------------------------------------------------------------------
def list_usb3101_devices(strict_model: bool = True) -> List[DeviceSummary]:
    """Return USB DAQ devices found by MCC UL device discovery."""
    _require_mcculw()
    ul.ignore_instacal()
    devices = []
    for desc in ul.get_daq_device_inventory(InterfaceType.USB):
        name = str(getattr(desc, "product_name", ""))
        if strict_model and "USB-3101" not in name.upper():
            continue
        devices.append(
            DeviceSummary(
                product_name=name,
                unique_id=str(getattr(desc, "unique_id", "")),
                product_id=getattr(desc, "product_id", None),
            )
        )
    return devices


def _require_mcculw() -> None:
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "This module requires MCC Universal Library for Python (`mcculw`) and "
            "the MCC/Digilent Universal Library runtime on Windows. Install InstaCal/UL, "
            "then run: pip install mcculw"
        ) from _IMPORT_ERROR


def _coerce_range(value: RangeName) -> Any:
    _require_mcculw()
    if isinstance(value, str):
        key = value.strip().lower().replace("-", "").replace("_", "")
        if key in {"bip10", "bip10volts", "+/10", "+/-10", "pm10"}:
            return ULRange.BIP10VOLTS
        if key in {"uni10", "uni10volts", "010", "0to10"}:
            return ULRange.UNI10VOLTS
        raise ValueError("ao_range must be 'bip10', 'uni10', or a ULRange value.")
    return value


def _coerce_dio_direction(direction: str) -> Any:
    key = direction.strip().lower()
    if key in {"out", "output", "1"}:
        return DigitalIODirection.OUT
    if key in {"in", "input", "0"}:
        return DigitalIODirection.IN
    raise ValueError("direction must be 'in' or 'out'.")


def _normalize_voltage_map(values: VoltageMap) -> Dict[int, float]:
    if isinstance(values, Mapping):
        return {int(ch): float(v) for ch, v in values.items()}
    return {i: float(v) for i, v in enumerate(values)}


def _validate_channel(channel: int) -> None:
    if int(channel) not in USB3101.CHANNELS:
        raise ValueError("USB-3101 analog output channel must be 0, 1, 2, or 3.")


def _validate_bit(bit: int) -> None:
    if int(bit) not in USB3101.DIO_BITS:
        raise ValueError("USB-3101 AUXPORT bit must be 0..7.")


if __name__ == "__main__":  # Small smoke-test CLI.
    print("Detected USB-3101 devices:")
    for dev in list_usb3101_devices():
        print(f"  {dev.product_name}  unique_id={dev.unique_id}  product_id={dev.product_id}")
