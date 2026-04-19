from __future__ import annotations

import threading
import time
from typing import Any

try:
    import serial
    from serial import SerialException
except ImportError:  # pragma: no cover - optional dependency
    serial = None

    class SerialException(Exception):
        pass


ARDUINO_STATE: dict[str, Any] = {
    "turbidity": None,
    "temperature": None,
    "connected": False,
    "last_update": None,
    "last_error": None,
    "port": None,
    "baud": None,
    "baseline_turbidity": None,
    "last_sent_phase": None,
}

_SERIAL = None
_LOCK = threading.Lock()
_THREAD = None
_CONFIG: dict[str, Any] = {"port": None, "baud": 9600}


def _update_baseline_turbidity(current_turbidity: float) -> None:
    baseline = ARDUINO_STATE.get("baseline_turbidity")
    if baseline is None:
        ARDUINO_STATE["baseline_turbidity"] = current_turbidity
        return
    # Drift the baseline upward slowly so clear water can re-establish the reference.
    if current_turbidity > baseline:
        ARDUINO_STATE["baseline_turbidity"] = (0.85 * baseline) + (0.15 * current_turbidity)


def _open_serial_connection() -> None:
    global _SERIAL
    if serial is None:
        ARDUINO_STATE["connected"] = False
        ARDUINO_STATE["last_error"] = "pyserial not installed"
        return

    port = _CONFIG["port"]
    baud = _CONFIG["baud"]
    try:
        _SERIAL = serial.Serial(port=port, baudrate=baud, timeout=1)
        # Opening the port resets most Arduinos once. Wait here so writes do not
        # trigger repeated reboots later by reopening the port.
        time.sleep(2)
        ARDUINO_STATE["connected"] = True
        ARDUINO_STATE["last_error"] = None
        ARDUINO_STATE["port"] = port
        ARDUINO_STATE["baud"] = baud
    except Exception as exc:  # pragma: no cover - depends on hardware
        _SERIAL = None
        ARDUINO_STATE["connected"] = False
        ARDUINO_STATE["last_error"] = str(exc)


def _close_serial_connection() -> None:
    global _SERIAL
    if _SERIAL is not None:
        try:
            _SERIAL.close()
        except Exception:
            pass
    _SERIAL = None
    ARDUINO_STATE["connected"] = False


def _parse_sensor_line(raw_line: str) -> tuple[float, float]:
    parts = [part.strip() for part in raw_line.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'turbidity,temperature', got: {raw_line!r}")
    return float(parts[0]), float(parts[1])


def _serial_loop() -> None:
    while True:  # pragma: no branch - persistent daemon
        if _SERIAL is None:
            with _LOCK:
                _open_serial_connection()
            if _SERIAL is None:
                time.sleep(3)
                continue

        try:
            if _SERIAL.in_waiting <= 0:
                time.sleep(0.1)
                continue

            raw_line = _SERIAL.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                continue

            turbidity, temperature = _parse_sensor_line(raw_line)
            ARDUINO_STATE["turbidity"] = turbidity
            ARDUINO_STATE["temperature"] = temperature
            ARDUINO_STATE["last_update"] = time.time()
            ARDUINO_STATE["connected"] = True
            ARDUINO_STATE["last_error"] = None
            _update_baseline_turbidity(turbidity)
        except (ValueError, UnicodeDecodeError) as exc:
            ARDUINO_STATE["last_error"] = f"Malformed serial line: {exc}"
        except SerialException as exc:  # pragma: no cover - depends on hardware
            ARDUINO_STATE["last_error"] = str(exc)
            _close_serial_connection()
            time.sleep(3)
        except Exception as exc:  # pragma: no cover - depends on hardware
            ARDUINO_STATE["last_error"] = str(exc)
            _close_serial_connection()
            time.sleep(3)


def start_serial_bridge(port: str, baud: int = 9600) -> None:
    global _THREAD
    _CONFIG["port"] = port
    _CONFIG["baud"] = baud
    if _THREAD is not None and _THREAD.is_alive():
        return
    _THREAD = threading.Thread(target=_serial_loop, daemon=True, name="arduino-serial-bridge")
    _THREAD.start()


def send_phase(phase: int) -> bool:
    if _SERIAL is None or not ARDUINO_STATE.get("connected"):
        return False

    last_sent = ARDUINO_STATE.get("last_sent_phase")
    if last_sent == phase:
        return True

    try:
        with _LOCK:
            _SERIAL.write(f"{phase}\n".encode("utf-8"))
        ARDUINO_STATE["last_sent_phase"] = phase
        return True
    except Exception as exc:  # pragma: no cover - depends on hardware
        ARDUINO_STATE["last_error"] = str(exc)
        _close_serial_connection()
        return False
