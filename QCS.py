"""
QCS.py

4-channel current-source (QCS) library for Python using a USB-3101 DAQ.

Hardware model
--------------
Each current-source channel uses:
    - one USB-3101 analog-output channel for the control voltage
    - two USB-3101 AUXPORT digital bits for range selection


Channel numbering:
-----------------
    current channel 1 -> USB AO0, AUX bits 0..1
    current channel 2 -> USB AO1, AUX bits 2..3
    current channel 3 -> USB AO2, AUX bits 4..5
    current channel 4 -> USB AO3, AUX bits 6..7


Set channel_base=0 if you prefer Python/DAQ-style channel numbers 0..3.
    
There are three current ranges for each channel: 50 uA, 5 mA, and 100 mA:
-----------------
    Range	    Range bits	    Resistor	Max current
    50 µA	    b00	            200 kΩ	    50 µA	
    5 mA	    b01	            2 kΩ	    5000 µA	
    100 mA	    b10	            100 Ω	    100000 µA	

The DIO line that is in low state for each range is reused as an error input:
-----------------
    5 mA range, b01:   selected bit = low bit,  error input = high bit
    100 mA range, b10: selected bit = high bit, error input = low bit
    50 µA range, b00:  no reused error input

set reuse_unused_dio_for_errors=False in FourChannelCurrentSource constructor to disable error input.
 
Dependencies
------------
    - usb3101.py in the same folder or on PYTHONPATH
    - mcculw + MCC/Digilent Universal Library runtime on Windows
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

from usb3101 import USB3101


Number = Union[int, float]
Channel = int
CurrentInput = Union[Mapping[Channel, Number], Sequence[Number]]


class CurrentSourceError(RuntimeError):
    """Raised for current-source level errors."""


class CurrentUnit(str, Enum):
    """Accepted input current units."""

    UA = "uA"
    MA = "mA"
    A = "A"


@dataclass(frozen=True)
class CurrentRange:
    """One current-source range from the LabVIEW range table."""

    name: str
    range_bits: int
    resistor_ohm: float
    max_current_uA: float
    enabled: bool = True

    def voltage_for_current_uA(self, current_uA: float) -> float:
        """Return the analog-output voltage required for this current."""
        return float(current_uA) * float(self.resistor_ohm) * 1e-6

    def contains_current_uA(self, current_uA: float) -> bool:
        """True if this range can generate current_uA."""
        return self.enabled and 0.0 <= float(current_uA) <= float(self.max_current_uA)


@dataclass(frozen=True)
class CurrentCommand:
    """Calculated command values for one channel."""

    user_channel: int
    daq_channel: int
    current_uA: float
    voltage: float
    range: CurrentRange
    range_port_value: int


@dataclass(frozen=True)
class ErrorStatus:
    """Readback result from a reused unused range-select DIO bit."""

    user_channel: int
    daq_channel: int
    range_name: str
    range_bits: int
    error_bit: Optional[int]
    raw_value: Optional[int]
    error: bool


# Matches the LabVIEW screenshot.
DEFAULT_RANGES: Tuple[CurrentRange, ...] = (
    CurrentRange(name="50uA", range_bits=0b00, resistor_ohm=200_000.0, max_current_uA=50.0),
    CurrentRange(name="5mA", range_bits=0b01, resistor_ohm=2_000.0, max_current_uA=5_000.0),
    CurrentRange(name="100mA", range_bits=0b10, resistor_ohm=100.0, max_current_uA=100_000.0),
    # The LabVIEW table includes this extra disabled row: max current = 0.
    CurrentRange(name="disabled", range_bits=0b00, resistor_ohm=200_000.0, max_current_uA=0.0, enabled=False),
)

# Relative bit index inside each two-bit channel selector that becomes the error input.
# b01 / 5 mA: bit 1 is unused -> error input
# b10 / 100 mA: bit 0 is unused -> error input
DEFAULT_ERROR_INPUT_BY_RANGE_BITS: Mapping[int, int] = {
    0b01: 1,
    0b10: 0,
}


class QCSv1:
    """
    Control a 4-channel current source using a USB-3101.

    Parameters
    ----------
    daq:
        Optional pre-created USB3101 instance. If omitted, one is created.
    channel_base:
        1 for LabVIEW-style channels 1..4, or 0 for Python-style channels 0..3.
    ranges:
        Current range table. Defaults to the values shown in the LabVIEW screenshot.
    range_bit_offsets:
        AUXPORT bit offset for the 2-bit range selector of each DAQ channel.
        Default (0, 2, 4, 6) means channel n uses bits 2*n and 2*n+1.
    ao_range:
        USB-3101 analog-output voltage range used when this class creates the DAQ.
        Use "uni10" for a 0..10 V current-source control voltage.
    safe_switching:
        If True, range changes are done as: set AO to 0 V, switch range bits,
        then write the requested voltage. This reduces current spikes.
    reuse_unused_dio_for_errors:
        If True, b01 and b10 range selections configure the unused selector bit as
        a digital error input. If False, all range bits remain outputs and error
        methods return no active error input.
    error_active_high:
        True means a readback of 1 indicates an error. False means a readback of 0
        indicates an error.
    error_input_by_range_bits:
        Mapping from range-bit pattern to relative error bit index, normally
        {0b01: 1, 0b10: 0}.
    usb_kwargs:
        Extra keyword arguments passed to USB3101(...) if daq is not supplied.
    """

    DAQ_CHANNELS = (0, 1, 2, 3)

    def __init__(
        self,
        daq: Optional[USB3101] = None,
        *,
        channel_base: int = 1,
        ranges: Sequence[CurrentRange] = DEFAULT_RANGES,
        range_bit_offsets: Sequence[int] = (0, 2, 4, 6),
        ao_range: str = "uni10",
        safe_switching: bool = True,
        reuse_unused_dio_for_errors: bool = True,
        error_active_high: bool = True,
        error_input_by_range_bits: Mapping[int, int] = DEFAULT_ERROR_INPUT_BY_RANGE_BITS,
        **usb_kwargs,
    ) -> None:
        if channel_base not in (0, 1):
            raise ValueError("channel_base must be 0 or 1.")
        if len(range_bit_offsets) != 4:
            raise ValueError("range_bit_offsets must contain exactly 4 bit offsets.")
        for offset in range_bit_offsets:
            if int(offset) < 0 or int(offset) > 6:
                raise ValueError("Each range bit offset must be in 0..6.")

        error_map = {int(bits) & 0b11: int(rel_bit) for bits, rel_bit in error_input_by_range_bits.items()}
        for bits, rel_bit in error_map.items():
            if rel_bit not in (0, 1):
                raise ValueError("Error input relative bit must be 0 or 1.")
            if (bits >> rel_bit) & 1:
                raise ValueError(
                    "error_input_by_range_bits must point to the inactive/unused range bit, "
                    f"but range bits 0b{bits:02b} have relative bit {rel_bit} active."
                )
            if bits in (0b00, 0b11):
                raise ValueError("Default error reuse is intended only for b01 and b10 ranges.")

        self.channel_base = int(channel_base)
        self.ranges = tuple(ranges)
        self.range_bit_offsets = tuple(int(x) for x in range_bit_offsets)
        self.safe_switching = bool(safe_switching)
        self.reuse_unused_dio_for_errors = bool(reuse_unused_dio_for_errors)
        self.error_active_high = bool(error_active_high)
        self.error_input_by_range_bits = error_map
        self.daq = daq if daq is not None else USB3101(ao_range=ao_range, **usb_kwargs)
        self._owns_daq = daq is None
        self._connected = False
        self._range_port_shadow = 0
        self._last_range_bits_by_daq_channel: Dict[int, int] = {ch: 0 for ch in self.DAQ_CHANNELS}
        self._last_current_uA_by_daq_channel: Dict[int, float] = {ch: 0.0 for ch in self.DAQ_CHANNELS}
        self._last_voltage_by_daq_channel: Dict[int, float] = {ch: 0.0 for ch in self.DAQ_CHANNELS}
        self._dio_direction_by_bit: Dict[int, str] = {bit: "out" for bit in self._all_range_bits()}

    def __enter__(self) -> "QCSv1":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.close(reset_outputs=False)

    # ------------------------------------------------------------------
    # Connection and startup/shutdown
    # ------------------------------------------------------------------
    def connect(self) -> "QCSv1":
        """Connect the USB-3101 and configure AUXPORT range/error pins."""
        if self._connected:
            return self
        self.daq.connect()
        if self.reuse_unused_dio_for_errors:
            self._configure_all_range_bits_output_low()
        else:
            self.daq.configure_digital_port("out")
        self._connected = True
        return self

    def close(self, reset_outputs: bool = False) -> None:
        """Close the DAQ. Optionally zero current outputs first."""
        if not self._connected:
            return
        try:
            if reset_outputs:
                self.zero_all()
        finally:
            self.daq.close(reset_outputs=False)
            self._connected = False

    def initialize_outputs(self, zero_analog: bool = True, range_port_value: int = 0) -> None:
        """
        Put the current-source board into a known startup state.

        By default this writes 0 V to all AO channels and clears the AUXPORT range bits.
        With error-DIO reuse enabled, each channel's inactive selector bit is configured
        as an input only after its range output has been set safely.
        """
        self._ensure_connected()
        if zero_analog:
            self.daq.zero_all()
            for ch in self.DAQ_CHANNELS:
                self._last_voltage_by_daq_channel[ch] = 0.0
                self._last_current_uA_by_daq_channel[ch] = 0.0

        requested_value = int(range_port_value) & 0xFF
        if self.reuse_unused_dio_for_errors:
            self._range_port_shadow = 0
            self._configure_all_range_bits_output_low()
            for ch in self.DAQ_CHANNELS:
                bits = self._extract_channel_bits(ch, requested_value)
                self._write_channel_range_bits(ch, bits)
        else:
            self._range_port_shadow = requested_value
            self.daq.digital_write_port(self._range_port_shadow)
            for ch in self.DAQ_CHANNELS:
                self._last_range_bits_by_daq_channel[ch] = self._extract_channel_bits(ch, self._range_port_shadow)

    # ------------------------------------------------------------------
    # Current-source commands
    # ------------------------------------------------------------------
    def set_current(
        self,
        channel: int,
        current: Number,
        *,
        unit: Union[str, CurrentUnit] = CurrentUnit.UA,
        safe_switching: Optional[bool] = None,
    ) -> CurrentCommand:
        """
        Set one current-source channel.

        The smallest range that can generate the requested current is selected.
        Current must be between 0 and 100000 uA by default.
        """
        self._ensure_connected()
        command = self.calculate_command(channel, current, unit=unit)
        use_safe_switch = self.safe_switching if safe_switching is None else bool(safe_switching)
        range_changed = command.range.range_bits != self._last_range_bits_by_daq_channel[command.daq_channel]

        if use_safe_switch and range_changed:
            self.daq.set_voltage(command.daq_channel, 0.0)
            self._last_voltage_by_daq_channel[command.daq_channel] = 0.0

        self._write_channel_range_bits(command.daq_channel, command.range.range_bits)
        self.daq.set_voltage(command.daq_channel, command.voltage)
        self._remember_command(command)
        return command

    def set_currents(
        self,
        currents: CurrentInput,
        *,
        unit: Union[str, CurrentUnit] = CurrentUnit.UA,
        simultaneous: bool = True,
        safe_switching: Optional[bool] = None,
    ) -> Dict[int, CurrentCommand]:
        """
        Set multiple channels.

        currents can be either:
            - a mapping: {channel: current, ...}
            - a sequence: [ch1, ch2, ch3, ch4] when channel_base=1
                         [ch0, ch1, ch2, ch3] when channel_base=0

        Returns a mapping {user_channel: CurrentCommand}.
        """
        self._ensure_connected()
        normalized = self._normalize_current_input(currents)
        if not normalized:
            return {}

        commands = {
            user_ch: self.calculate_command(user_ch, current, unit=unit)
            for user_ch, current in normalized.items()
        }

        use_safe_switch = self.safe_switching if safe_switching is None else bool(safe_switching)
        changed_daq_channels = [
            cmd.daq_channel
            for cmd in commands.values()
            if cmd.range.range_bits != self._last_range_bits_by_daq_channel[cmd.daq_channel]
        ]

        if use_safe_switch and changed_daq_channels:
            self.daq.set_voltages({ch: 0.0 for ch in changed_daq_channels}, simultaneous=False)
            for ch in changed_daq_channels:
                self._last_voltage_by_daq_channel[ch] = 0.0

        if self.reuse_unused_dio_for_errors:
            # Mixed direction mode: write each channel pair as individual bits so the
            # inactive selector pin can become an input.
            for cmd in commands.values():
                self._write_channel_range_bits(cmd.daq_channel, cmd.range.range_bits)
        else:
            # Pure output mode: one fast AUXPORT byte write.
            port_value = self._range_port_shadow
            for cmd in commands.values():
                port_value = self._with_channel_bits(port_value, cmd.daq_channel, cmd.range.range_bits)
            self._range_port_shadow = port_value & 0xFF
            self.daq.digital_write_port(self._range_port_shadow)
            for cmd in commands.values():
                self._last_range_bits_by_daq_channel[cmd.daq_channel] = cmd.range.range_bits & 0b11

        voltages = {cmd.daq_channel: cmd.voltage for cmd in commands.values()}
        self.daq.set_voltages(voltages, simultaneous=simultaneous)

        for cmd in commands.values():
            self._remember_command(cmd)
        return commands

    def set_current_from_array(
        self,
        output_channel: int,
        currents: Sequence[Number],
        *,
        unit: Union[str, CurrentUnit] = CurrentUnit.UA,
        safe_switching: Optional[bool] = None,
    ) -> CurrentCommand:
        """
        LabVIEW screenshot equivalent: select one current from a Currents[] array.

        With the default channel_base=1, output_channel=1 selects currents[0].
        """
        daq_channel = self._to_daq_channel(output_channel)
        try:
            current = currents[daq_channel]
        except IndexError as exc:
            raise ValueError("currents must contain at least 4 entries for channels 1..4 / 0..3.") from exc
        return self.set_current(output_channel, current, unit=unit, safe_switching=safe_switching)

    def zero_channel(self, channel: int) -> CurrentCommand:
        """Set one channel to 0 current using the first active range."""
        return self.set_current(channel, 0.0, unit=CurrentUnit.UA)

    def zero_all(self) -> None:
        """Set all four current outputs to 0 and clear all range bits."""
        self._ensure_connected()
        self.daq.zero_all()
        self._range_port_shadow = 0
        if self.reuse_unused_dio_for_errors:
            self._configure_all_range_bits_output_low()
        else:
            self.daq.digital_write_port(0)
        for ch in self.DAQ_CHANNELS:
            self._last_current_uA_by_daq_channel[ch] = 0.0
            self._last_voltage_by_daq_channel[ch] = 0.0
            self._last_range_bits_by_daq_channel[ch] = 0

    def disable_channel(self, channel: int) -> None:
        """
        Put one channel at 0 V and range bits b00.

        This does not electrically disconnect the external current-source circuit;
        it only writes the LabVIEW table's disabled/off bit pattern.
        """
        self._ensure_connected()
        daq_channel = self._to_daq_channel(channel)
        self.daq.set_voltage(daq_channel, 0.0)
        self._write_channel_range_bits(daq_channel, 0b00)
        self._last_current_uA_by_daq_channel[daq_channel] = 0.0
        self._last_voltage_by_daq_channel[daq_channel] = 0.0
        self._last_range_bits_by_daq_channel[daq_channel] = 0b00

    def disable_all(self) -> None:
        """Set all AO channels to 0 V and all range bits to b00."""
        self.zero_all()

    # ------------------------------------------------------------------
    # Error input readback
    # ------------------------------------------------------------------
    def get_error_bit(self, channel: int) -> Optional[int]:
        """
        Return the AUXPORT bit currently used as this channel's error input.

        Returns None when the channel is in a range that has no reused error input
        configured, such as the 50 uA / b00 range, or when reuse is disabled.
        """
        if not self.reuse_unused_dio_for_errors:
            return None
        daq_channel = self._to_daq_channel(channel)
        range_bits = self._last_range_bits_by_daq_channel[daq_channel] & 0b11
        rel_bit = self.error_input_by_range_bits.get(range_bits)
        if rel_bit is None:
            return None
        return self.range_bit_offsets[daq_channel] + rel_bit

    def read_error(self, channel: int, *, active_high: Optional[bool] = None) -> ErrorStatus:
        """
        Read one channel's error condition from the reused unused DIO bit.

        For the default mapping:
            - 5 mA range, b01: error is read from the high bit of the channel pair.
            - 100 mA range, b10: error is read from the low bit of the channel pair.
            - 50 uA range, b00: there is no error input, so error=False.
        """
        self._ensure_connected()
        daq_channel = self._to_daq_channel(channel)
        range_bits = self._last_range_bits_by_daq_channel[daq_channel] & 0b11
        error_bit = self.get_error_bit(channel)
        range_name = self._range_name_for_bits(range_bits)

        if error_bit is None:
            return ErrorStatus(
                user_channel=int(channel),
                daq_channel=daq_channel,
                range_name=range_name,
                range_bits=range_bits,
                error_bit=None,
                raw_value=None,
                error=False,
            )

        raw = int(self.daq.digital_read_bit(error_bit, configure=False)) & 1
        is_active_high = self.error_active_high if active_high is None else bool(active_high)
        error = bool(raw) if is_active_high else not bool(raw)
        return ErrorStatus(
            user_channel=int(channel),
            daq_channel=daq_channel,
            range_name=range_name,
            range_bits=range_bits,
            error_bit=error_bit,
            raw_value=raw,
            error=error,
        )

    def read_errors(
        self,
        channels: Optional[Sequence[int]] = None,
        *,
        active_high: Optional[bool] = None,
    ) -> Dict[int, ErrorStatus]:
        """Read error status for selected channels, or all four channels by default."""
        self._ensure_connected()
        if channels is None:
            channels = tuple(self.channel_base + ch for ch in self.DAQ_CHANNELS)
        return {int(ch): self.read_error(int(ch), active_high=active_high) for ch in channels}

    def any_error(self, channels: Optional[Sequence[int]] = None, *, active_high: Optional[bool] = None) -> bool:
        """Return True if any selected channel reports an active error."""
        return any(status.error for status in self.read_errors(channels, active_high=active_high).values())

    # ------------------------------------------------------------------
    # Calculation helpers
    # ------------------------------------------------------------------
    def calculate_command(
        self,
        channel: int,
        current: Number,
        *,
        unit: Union[str, CurrentUnit] = CurrentUnit.UA,
    ) -> CurrentCommand:
        """Calculate range bits and AO voltage without writing hardware."""
        daq_channel = self._to_daq_channel(channel)
        current_uA = to_microamps(current, unit)
        selected_range = self.select_range(current_uA)
        voltage = selected_range.voltage_for_current_uA(current_uA)
        if voltage < -1e-12 or voltage > 10.0000001:
            raise CurrentSourceError(
                f"Calculated {voltage:.6g} V for {current_uA:.6g} uA, outside the expected 0..10 V range."
            )
        port_value = self._with_channel_bits(self._range_port_shadow, daq_channel, selected_range.range_bits)
        return CurrentCommand(
            user_channel=int(channel),
            daq_channel=daq_channel,
            current_uA=current_uA,
            voltage=max(0.0, min(10.0, voltage)),
            range=selected_range,
            range_port_value=port_value,
        )

    def select_range(self, current_uA: Number) -> CurrentRange:
        """Return the first enabled range whose max current includes current_uA."""
        current_uA = float(current_uA)
        if current_uA < 0:
            raise ValueError("Current must be non-negative for this unipolar current-source circuit.")
        for rng in self.ranges:
            if rng.contains_current_uA(current_uA):
                return rng
        max_current = max((rng.max_current_uA for rng in self.ranges if rng.enabled), default=0.0)
        raise ValueError(f"Current {current_uA:g} uA is above the maximum supported {max_current:g} uA.")

    def get_last_state(self, channel: int) -> Dict[str, Union[float, int, None, str]]:
        """Return the last commanded state for one channel."""
        daq_channel = self._to_daq_channel(channel)
        range_bits = self._last_range_bits_by_daq_channel[daq_channel] & 0b11
        return {
            "user_channel": int(channel),
            "daq_channel": int(daq_channel),
            "current_uA": self._last_current_uA_by_daq_channel[daq_channel],
            "voltage": self._last_voltage_by_daq_channel[daq_channel],
            "range_bits": range_bits,
            "range_name": self._range_name_for_bits(range_bits),
            "range_port_value": self._range_port_shadow,
            "error_bit": self.get_error_bit(channel),
        }

    @property
    def range_port_shadow(self) -> int:
        """Last logical AUXPORT range-selector value written by this class."""
        return self._range_port_shadow

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _ensure_connected(self) -> None:
        if not self._connected:
            self.connect()

    def _to_daq_channel(self, channel: int) -> int:
        daq_channel = int(channel) - self.channel_base
        if daq_channel not in self.DAQ_CHANNELS:
            if self.channel_base == 1:
                raise ValueError("Channel must be 1, 2, 3, or 4.")
            raise ValueError("Channel must be 0, 1, 2, or 3.")
        return daq_channel

    def _normalize_current_input(self, currents: CurrentInput) -> Dict[int, float]:
        if isinstance(currents, Mapping):
            return {int(ch): float(value) for ch, value in currents.items()}
        return {self.channel_base + idx: float(value) for idx, value in enumerate(currents)}

    def _all_range_bits(self) -> Tuple[int, ...]:
        bits = []
        for offset in self.range_bit_offsets:
            bits.extend((offset, offset + 1))
        return tuple(sorted(set(int(bit) for bit in bits)))

    def _with_channel_bits(self, port_value: int, daq_channel: int, range_bits: int) -> int:
        shift = self.range_bit_offsets[daq_channel]
        mask = 0b11 << shift
        return (int(port_value) & ~mask) | ((int(range_bits) & 0b11) << shift)

    def _extract_channel_bits(self, daq_channel: int, port_value: int) -> int:
        shift = self.range_bit_offsets[daq_channel]
        return (int(port_value) >> shift) & 0b11

    def _configure_all_range_bits_output_low(self) -> None:
        """Configure all AUX selector bits as outputs and drive them low."""
        # A whole-port write is safe here because this helper intentionally resets
        # every selector/error pin back to a driven-low selector state.
        self.daq.configure_digital_port("out")
        self.daq.digital_write_port(0, configure=False)
        for bit in self._all_range_bits():
            self._dio_direction_by_bit[int(bit)] = "out"
        self._range_port_shadow = 0

    def _write_channel_range_bits(self, daq_channel: int, range_bits: int) -> None:
        range_bits = int(range_bits) & 0b11
        if self.reuse_unused_dio_for_errors:
            self._write_channel_range_bits_with_error_reuse(daq_channel, range_bits)
            return

        self._range_port_shadow = self._with_channel_bits(self._range_port_shadow, daq_channel, range_bits) & 0xFF
        self.daq.digital_write_port(self._range_port_shadow)
        self._last_range_bits_by_daq_channel[daq_channel] = range_bits

    def _write_channel_range_bits_with_error_reuse(self, daq_channel: int, range_bits: int) -> None:
        if range_bits == 0b11:
            raise CurrentSourceError("Range bit pattern b11 is reserved/invalid when DIO error reuse is enabled.")

        bit0 = self.range_bit_offsets[daq_channel]
        bit1 = bit0 + 1
        channel_bits = (bit0, bit1)

        # Safe sequence:
        # 1) make both selector bits outputs,
        # 2) drive both low,
        # 3) drive the selected range bit high, if any,
        # 4) change the inactive bit to input when it is used for error readback.
        for bit in channel_bits:
            self.daq.configure_digital_bit(bit, "out")
            self._dio_direction_by_bit[bit] = "out"
            self.daq.digital_write_bit(bit, 0, configure=False)

        for rel_bit, abs_bit in enumerate(channel_bits):
            if (range_bits >> rel_bit) & 1:
                self.daq.digital_write_bit(abs_bit, 1, configure=False)

        rel_error_bit = self.error_input_by_range_bits.get(range_bits)
        if rel_error_bit is not None:
            abs_error_bit = channel_bits[rel_error_bit]
            self.daq.configure_digital_bit(abs_error_bit, "in")
            self._dio_direction_by_bit[abs_error_bit] = "in"

        self._range_port_shadow = self._with_channel_bits(self._range_port_shadow, daq_channel, range_bits) & 0xFF
        self._last_range_bits_by_daq_channel[daq_channel] = range_bits

    def _remember_command(self, command: CurrentCommand) -> None:
        self._last_current_uA_by_daq_channel[command.daq_channel] = command.current_uA
        self._last_voltage_by_daq_channel[command.daq_channel] = command.voltage
        self._last_range_bits_by_daq_channel[command.daq_channel] = command.range.range_bits & 0b11

    def _range_name_for_bits(self, range_bits: int) -> str:
        range_bits = int(range_bits) & 0b11
        for rng in self.ranges:
            if rng.enabled and (rng.range_bits & 0b11) == range_bits:
                return rng.name
        for rng in self.ranges:
            if (rng.range_bits & 0b11) == range_bits:
                return rng.name
        return f"b{range_bits:02b}"


def to_microamps(current: Number, unit: Union[str, CurrentUnit] = CurrentUnit.UA) -> float:
    """Convert a current value in uA/mA/A to microamps."""
    value = float(current)
    key = unit.value if isinstance(unit, CurrentUnit) else str(unit)
    key = key.strip().lower().replace("µ", "u")
    if key in {"ua", "microamp", "microamps", "microampere", "microamperes"}:
        return value
    if key in {"ma", "milliamp", "milliamps", "milliampere", "milliamperes"}:
        return value * 1_000.0
    if key in {"a", "amp", "amps", "ampere", "amperes"}:
        return value * 1_000_000.0
    raise ValueError("unit must be 'uA', 'mA', or 'A'.")


def build_range_port_value(
    range_bits_by_daq_channel: Mapping[int, int],
    range_bit_offsets: Sequence[int] = (0, 2, 4, 6),
) -> int:
    """
    Build the logical AUXPORT byte from per-channel 2-bit range selectors.

    Example:
        CH0 bits b00, CH1 b01, CH2 b10, CH3 b00 -> 0b00100100 = 0x24

    In error-reuse mode this value is still useful for logging/debugging, but the
    actual hardware directions may be mixed: selected range bits are outputs and
    inactive 5 mA / 100 mA bits are inputs.
    """
    value = 0
    for daq_channel, bits in range_bits_by_daq_channel.items():
        daq_channel = int(daq_channel)
        if daq_channel not in (0, 1, 2, 3):
            raise ValueError("DAQ channel keys must be 0, 1, 2, or 3.")
        shift = int(range_bit_offsets[daq_channel])
        value |= (int(bits) & 0b11) << shift
    return value & 0xFF


def error_input_bit_for_range(
    daq_channel: int,
    range_bits: int,
    range_bit_offsets: Sequence[int] = (0, 2, 4, 6),
    error_input_by_range_bits: Mapping[int, int] = DEFAULT_ERROR_INPUT_BY_RANGE_BITS,
) -> Optional[int]:
    """Return the AUXPORT error-input bit for a DAQ channel/range-bit pattern."""
    daq_channel = int(daq_channel)
    if daq_channel not in (0, 1, 2, 3):
        raise ValueError("daq_channel must be 0, 1, 2, or 3.")
    rel_bit = error_input_by_range_bits.get(int(range_bits) & 0b11)
    if rel_bit is None:
        return None
    return int(range_bit_offsets[daq_channel]) + int(rel_bit)


if __name__ == "__main__":
    # Calculation-only demo; this block does not connect to the DAQ.
    src = QCSv1.__new__(QCSv1)
    src.channel_base = 1
    src.ranges = DEFAULT_RANGES
    src.range_bit_offsets = (0, 2, 4, 6)
    src.reuse_unused_dio_for_errors = True
    src.error_input_by_range_bits = dict(DEFAULT_ERROR_INPUT_BY_RANGE_BITS)
    src.error_active_high = True
    src._range_port_shadow = 0
    src._last_range_bits_by_daq_channel = {ch: 0 for ch in QCSv1.DAQ_CHANNELS}
    src._last_current_uA_by_daq_channel = {ch: 0.0 for ch in QCSv1.DAQ_CHANNELS}
    src._last_voltage_by_daq_channel = {ch: 0.0 for ch in QCSv1.DAQ_CHANNELS}

    for channel, current_uA in enumerate([25, 2500, 75_000, 0], start=1):
        command = QCSv1.calculate_command(src, channel, current_uA, unit="uA")
        src._last_range_bits_by_daq_channel[command.daq_channel] = command.range.range_bits
        print(
            f"CH{channel}: {current_uA:g} uA -> {command.voltage:.6g} V, "
            f"range={command.range.name}, bits=0b{command.range.range_bits:02b}, "
            f"port=0x{command.range_port_value:02X}, "
            f"error_bit={QCSv1.get_error_bit(src, channel)}"
        )
