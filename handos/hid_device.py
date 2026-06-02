from __future__ import annotations

import math
import platform
from typing import Any, Callable


MOUSE_REPORT_ID = 1
KEYBOARD_REPORT_ID = 2
CONSUMER_REPORT_ID = 3
SIGNED_REPORT_LIMIT = 127
MAX_KEYBOARD_KEYS = 6

BUTTON_BITS = {
    "left": 0b001,
    "right": 0b010,
    "middle": 0b100,
}

CONSUMER_USAGES = {
    "mute": 0x00E2,
    "volume_up": 0x00E9,
    "volume_down": 0x00EA,
    "play_pause": 0x00CD,
    "play": 0x00B0,
    "pause": 0x00B1,
    "stop": 0x00B7,
    "next_track": 0x00B5,
    "previous_track": 0x00B6,
}


class HIDDeviceError(RuntimeError):
    """Raised when a virtual HID device cannot be opened or used."""


class VirtualHIDDevice:
    """Virtual mouse, keyboard, and consumer-control HID device."""

    def __init__(
        self,
        *,
        dry_run: bool = False,
        sender: Callable[[bytes], None] | None = None,
    ) -> None:
        self.dry_run = dry_run
        self.sender = sender
        self.sent_reports: list[bytes] = []
        self.is_open = False

        self._buttons = 0
        self._normal_keys: list[int] = []
        self._modifier_mask = 0
        self._consumer_usage = 0
        self._last_absolute_position: tuple[float, float] | None = None
        self._report_descriptor = self._build_report_descriptor()
        self._device: Any | None = None
        self._handle_report: Callable[..., Any] | None = None

    def open(self) -> None:
        if self.is_open:
            return

        if self.dry_run or self.sender is not None:
            self.is_open = True
            return

        system = platform.system()
        if system == "Darwin":
            self._open_macos()
            self.is_open = True
            return

        if system == "Linux":
            # Linux support should use uinput or HID gadget APIs when added.
            # This layer deliberately avoids shelling out to desktop automation.
            raise HIDDeviceError(
                "Linux virtual HID support is not implemented in HandOS yet",
            )

        raise HIDDeviceError(f"unsupported platform for virtual HID device: {system}")

    def close(self) -> None:
        if not self.is_open:
            return

        self._device = None
        self._handle_report = None
        self.is_open = False

    def move_relative(self, dx: float, dy: float) -> None:
        delta_x = self._to_integer_delta("dx", dx)
        delta_y = self._to_integer_delta("dy", dy)

        for chunk_x, chunk_y in self._split_signed_pair(delta_x, delta_y):
            self._emit_mouse(chunk_x, chunk_y, 0, 0)

    def move_absolute(self, x: float, y: float) -> None:
        absolute_x = self._validate_finite("x", x)
        absolute_y = self._validate_finite("y", y)

        if self._last_absolute_position is None:
            self._last_absolute_position = (absolute_x, absolute_y)
            return

        last_x, last_y = self._last_absolute_position
        self._last_absolute_position = (absolute_x, absolute_y)
        self.move_relative(absolute_x - last_x, absolute_y - last_y)

    def click(self, button: str, down: bool) -> None:
        button_key = str(button).lower()
        if button_key not in BUTTON_BITS:
            raise ValueError("button must be left, right, or middle")

        bit = BUTTON_BITS[button_key]
        next_buttons = self._buttons | bit if down else self._buttons & ~bit
        if next_buttons == self._buttons:
            return

        self._buttons = next_buttons
        self._emit_mouse(0, 0, 0, 0)

    def scroll(self, dx: float, dy: float) -> None:
        pan = self._to_integer_delta("dx", dx)
        wheel = self._to_integer_delta("dy", dy)

        for chunk_wheel, chunk_pan in self._split_signed_pair(wheel, pan):
            self._emit_mouse(0, 0, chunk_wheel, chunk_pan)

    def key(self, keycode: int, down: bool) -> None:
        usage = self._validate_keyboard_usage(keycode)
        if 0xE0 <= usage <= 0xE7:
            self._set_modifier(usage, down)
            return

        self._set_normal_key(usage, down)

    def consumer_key(self, usage: str | int, down: bool) -> None:
        consumer_usage = self._resolve_consumer_usage(usage)
        self._consumer_usage = consumer_usage if down else 0
        self._emit_consumer()

    def _set_modifier(self, usage: int, down: bool) -> None:
        bit = 1 << (usage - 0xE0)
        next_mask = self._modifier_mask | bit if down else self._modifier_mask & ~bit
        if next_mask == self._modifier_mask:
            return

        self._modifier_mask = next_mask
        self._emit_keyboard()

    def _set_normal_key(self, usage: int, down: bool) -> None:
        if down:
            if usage in self._normal_keys:
                return
            if len(self._normal_keys) >= MAX_KEYBOARD_KEYS:
                raise HIDDeviceError("keyboard report supports six-key rollover only")
            self._normal_keys.append(usage)
            self._emit_keyboard()
            return

        if usage not in self._normal_keys:
            return

        self._normal_keys.remove(usage)
        self._emit_keyboard()

    def _emit_mouse(self, dx: int, dy: int, wheel: int, pan: int) -> None:
        report = bytes(
            [
                MOUSE_REPORT_ID,
                self._buttons,
                self._signed_int8(dx),
                self._signed_int8(dy),
                self._signed_int8(wheel),
                self._signed_int8(pan),
            ],
        )
        self._send_report(report)

    def _emit_keyboard(self) -> None:
        key_slots = self._normal_keys[:MAX_KEYBOARD_KEYS]
        key_slots.extend([0] * (MAX_KEYBOARD_KEYS - len(key_slots)))
        report = bytes(
            [
                KEYBOARD_REPORT_ID,
                self._modifier_mask,
                0,
                *key_slots,
            ],
        )
        self._send_report(report)

    def _emit_consumer(self) -> None:
        report = bytes(
            [
                CONSUMER_REPORT_ID,
                self._consumer_usage & 0xFF,
                (self._consumer_usage >> 8) & 0xFF,
            ],
        )
        self._send_report(report)

    def _send_report(self, report: bytes) -> None:
        if not self.is_open:
            raise HIDDeviceError("virtual HID device is not open")

        if self.dry_run:
            self.sent_reports.append(report)

        if self.sender is not None:
            self.sender(report)
            return

        if self.dry_run:
            return

        if self._device is None or self._handle_report is None:
            raise HIDDeviceError("virtual HID device backend is not open")

        result = self._handle_report(self._device, report, len(report))
        if result not in (None, 0):
            raise HIDDeviceError(f"IOHIDUserDevice rejected report: {result}")

    def _open_macos(self) -> None:
        try:
            import IOKit  # type: ignore[import-not-found]
        except ImportError as exc:
            raise HIDDeviceError(
                "PyObjC IOKit IOHIDUserDevice is unavailable; "
                "install pyobjc-framework-IOKit to enable virtual HID",
            ) from exc

        create = getattr(IOKit, "IOHIDUserDeviceCreate", None)
        handle_report = getattr(IOKit, "IOHIDUserDeviceHandleReport", None)
        if create is None or handle_report is None:
            raise HIDDeviceError(
                "PyObjC IOKit does not expose IOHIDUserDevice support",
            )

        device = create(None, self._macos_properties(IOKit))
        if device is None:
            raise HIDDeviceError("IOHIDUserDeviceCreate failed")

        self._device = device
        self._handle_report = handle_report

    def _macos_properties(self, iokit: Any) -> dict[Any, Any]:
        properties: dict[Any, Any] = {
            self._iokit_key(iokit, "kIOHIDReportDescriptorKey", "ReportDescriptor"): (
                self._report_descriptor
            ),
            self._iokit_key(iokit, "kIOHIDVendorIDKey", "VendorID"): 0x1209,
            self._iokit_key(iokit, "kIOHIDProductIDKey", "ProductID"): 0x4801,
            self._iokit_key(iokit, "kIOHIDVersionNumberKey", "VersionNumber"): 1,
            self._iokit_key(iokit, "kIOHIDManufacturerKey", "Manufacturer"): "HandOS",
            self._iokit_key(iokit, "kIOHIDProductKey", "Product"): (
                "HandOS Virtual HID"
            ),
            self._iokit_key(iokit, "kIOHIDDeviceUsagePageKey", "DeviceUsagePage"): 0x01,
            self._iokit_key(iokit, "kIOHIDDeviceUsageKey", "DeviceUsage"): 0x02,
        }

        primary_usage_page = getattr(iokit, "kIOHIDPrimaryUsagePageKey", None)
        primary_usage = getattr(iokit, "kIOHIDPrimaryUsageKey", None)
        if primary_usage_page is not None:
            properties[primary_usage_page] = 0x01
        if primary_usage is not None:
            properties[primary_usage] = 0x02

        return properties

    @staticmethod
    def _iokit_key(iokit: Any, name: str, fallback: str) -> Any:
        return getattr(iokit, name, fallback)

    @staticmethod
    def _build_report_descriptor() -> bytes:
        return bytes(
            [
                0x05,
                0x01,
                0x09,
                0x02,
                0xA1,
                0x01,
                0x85,
                MOUSE_REPORT_ID,
                0x09,
                0x01,
                0xA1,
                0x00,
                0x05,
                0x09,
                0x19,
                0x01,
                0x29,
                0x03,
                0x15,
                0x00,
                0x25,
                0x01,
                0x95,
                0x03,
                0x75,
                0x01,
                0x81,
                0x02,
                0x95,
                0x01,
                0x75,
                0x05,
                0x81,
                0x03,
                0x05,
                0x01,
                0x09,
                0x30,
                0x09,
                0x31,
                0x09,
                0x38,
                0x15,
                0x81,
                0x25,
                0x7F,
                0x75,
                0x08,
                0x95,
                0x03,
                0x81,
                0x06,
                0x05,
                0x0C,
                0x0A,
                0x38,
                0x02,
                0x95,
                0x01,
                0x81,
                0x06,
                0xC0,
                0xC0,
                0x05,
                0x01,
                0x09,
                0x06,
                0xA1,
                0x01,
                0x85,
                KEYBOARD_REPORT_ID,
                0x05,
                0x07,
                0x19,
                0xE0,
                0x29,
                0xE7,
                0x15,
                0x00,
                0x25,
                0x01,
                0x75,
                0x01,
                0x95,
                0x08,
                0x81,
                0x02,
                0x75,
                0x08,
                0x95,
                0x01,
                0x81,
                0x03,
                0x05,
                0x07,
                0x19,
                0x00,
                0x2A,
                0xFF,
                0x00,
                0x15,
                0x00,
                0x26,
                0xFF,
                0x00,
                0x75,
                0x08,
                0x95,
                MAX_KEYBOARD_KEYS,
                0x81,
                0x00,
                0xC0,
                0x05,
                0x0C,
                0x09,
                0x01,
                0xA1,
                0x01,
                0x85,
                CONSUMER_REPORT_ID,
                0x15,
                0x00,
                0x26,
                0xFF,
                0x03,
                0x19,
                0x00,
                0x2A,
                0xFF,
                0x03,
                0x75,
                0x10,
                0x95,
                0x01,
                0x81,
                0x00,
                0xC0,
            ],
        )

    @classmethod
    def _split_signed_pair(cls, first: int, second: int) -> list[tuple[int, int]]:
        chunks: list[tuple[int, int]] = []
        remaining_first = first
        remaining_second = second

        while remaining_first != 0 or remaining_second != 0:
            chunk_first = cls._next_signed_chunk(remaining_first)
            chunk_second = cls._next_signed_chunk(remaining_second)
            chunks.append((chunk_first, chunk_second))
            remaining_first -= chunk_first
            remaining_second -= chunk_second

        return chunks

    @staticmethod
    def _next_signed_chunk(value: int) -> int:
        if value > SIGNED_REPORT_LIMIT:
            return SIGNED_REPORT_LIMIT
        if value < -SIGNED_REPORT_LIMIT:
            return -SIGNED_REPORT_LIMIT
        return value

    @staticmethod
    def _signed_int8(value: int) -> int:
        if value < -SIGNED_REPORT_LIMIT or value > SIGNED_REPORT_LIMIT:
            raise ValueError("report value must fit in signed int8 payload")
        return value & 0xFF

    @classmethod
    def _to_integer_delta(cls, name: str, value: float) -> int:
        numeric = cls._validate_finite(name, value)
        magnitude = math.floor(abs(numeric) + 0.5)
        return int(math.copysign(magnitude, numeric))

    @staticmethod
    def _validate_finite(name: str, value: float) -> float:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be finite")
        return numeric

    @staticmethod
    def _validate_keyboard_usage(keycode: int) -> int:
        usage = int(keycode)
        if usage <= 0 or usage > 0xFF:
            raise ValueError("keyboard keycode must be in the HID usage range 1..255")
        return usage

    @staticmethod
    def _resolve_consumer_usage(usage: str | int) -> int:
        if isinstance(usage, str):
            key = usage.lower().replace("-", "_")
            if key not in CONSUMER_USAGES:
                raise ValueError("unknown consumer usage")
            return CONSUMER_USAGES[key]

        consumer_usage = int(usage)
        if consumer_usage <= 0 or consumer_usage > 0x03FF:
            raise ValueError("consumer usage must be in the HID range 1..1023")
        return consumer_usage


__all__ = ["HIDDeviceError", "VirtualHIDDevice"]
