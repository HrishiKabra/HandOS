import builtins
import platform

import pytest

from handos.hid_device import HIDDeviceError, VirtualHIDDevice


def signed(value):
    return value - 256 if value > 127 else value


def mouse_payloads(device):
    return [report for report in device.sent_reports if report[0] == 1]


def keyboard_payloads(device):
    return [report for report in device.sent_reports if report[0] == 2]


def consumer_payloads(device):
    return [report for report in device.sent_reports if report[0] == 3]


def test_dry_run_open_close_toggles_state_without_os_access():
    device = VirtualHIDDevice(dry_run=True)

    assert not device.is_open

    device.open()
    assert device.is_open

    device.close()
    assert not device.is_open


def test_move_relative_splits_large_deltas_into_signed_int8_reports():
    device = VirtualHIDDevice(dry_run=True)
    device.open()

    device.move_relative(300, -260)

    reports = mouse_payloads(device)
    assert [(signed(report[2]), signed(report[3])) for report in reports] == [
        (127, -127),
        (127, -127),
        (46, -6),
    ]
    assert all(-127 <= signed(report[2]) <= 127 for report in reports)
    assert all(-127 <= signed(report[3]) <= 127 for report in reports)


def test_move_absolute_establishes_baseline_then_emits_relative_delta():
    device = VirtualHIDDevice(dry_run=True)
    device.open()

    device.move_absolute(100, 50)
    assert mouse_payloads(device) == []

    device.move_absolute(125, 20)

    reports = mouse_payloads(device)
    assert len(reports) == 1
    assert signed(reports[0][2]) == 25
    assert signed(reports[0][3]) == -30


def test_click_maps_buttons_to_bitmask_and_rejects_invalid_button():
    device = VirtualHIDDevice(dry_run=True)
    device.open()

    device.click("left", True)
    device.click("right", True)
    device.click("middle", True)
    device.click("right", False)

    assert [report[1] for report in mouse_payloads(device)] == [
        0b001,
        0b011,
        0b111,
        0b101,
    ]
    with pytest.raises(ValueError, match="button"):
        device.click("primary", True)


def test_scroll_emits_vertical_wheel_and_horizontal_pan_components():
    device = VirtualHIDDevice(dry_run=True)
    device.open()

    device.scroll(20, -300)

    reports = mouse_payloads(device)
    assert [(signed(report[4]), signed(report[5])) for report in reports] == [
        (-127, 20),
        (-127, 0),
        (-46, 0),
    ]


def test_key_emits_keyboard_reports_for_normal_keys_and_modifiers():
    device = VirtualHIDDevice(dry_run=True)
    device.open()

    device.key(0x04, True)
    device.key(0x05, True)
    device.key(0xE1, True)
    device.key(0x04, False)
    device.key(0xE1, False)

    reports = keyboard_payloads(device)
    assert reports[0] == bytes([2, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00])
    assert reports[1] == bytes([2, 0x00, 0x00, 0x04, 0x05, 0x00, 0x00, 0x00, 0x00])
    assert reports[2] == bytes([2, 0x02, 0x00, 0x04, 0x05, 0x00, 0x00, 0x00, 0x00])
    assert reports[3] == bytes([2, 0x02, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00])
    assert reports[4] == bytes([2, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00])


def test_key_rejects_more_than_six_normal_keys():
    device = VirtualHIDDevice(dry_run=True)
    device.open()

    for keycode in range(0x04, 0x0A):
        device.key(keycode, True)

    with pytest.raises(HIDDeviceError, match="six-key"):
        device.key(0x0A, True)


def test_consumer_key_emits_report_id_3_for_media_usages():
    device = VirtualHIDDevice(dry_run=True)
    device.open()

    device.consumer_key("volume_up", True)
    device.consumer_key("volume_up", False)

    assert consumer_payloads(device) == [
        bytes([3, 0xE9, 0x00]),
        bytes([3, 0x00, 0x00]),
    ]


def test_non_dry_run_open_raises_clear_error_when_host_is_unsupported(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Windows")

    device = VirtualHIDDevice(dry_run=False)

    with pytest.raises(HIDDeviceError, match="unsupported"):
        device.open()


def test_non_dry_run_open_raises_clear_error_when_macos_backend_is_missing(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "IOKit":
            raise ImportError("missing IOKit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    device = VirtualHIDDevice(dry_run=False)

    with pytest.raises(HIDDeviceError, match="PyObjC IOKit"):
        device.open()
