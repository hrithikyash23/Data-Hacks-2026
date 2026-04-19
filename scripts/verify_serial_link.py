from __future__ import annotations

import argparse
import time

import serial


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Arduino serial payloads.")
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument(
        "--send-phase",
        type=int,
        choices=[0, 1, 2],
        default=None,
        help="Optionally send one phase command after opening the port.",
    )
    args = parser.parse_args()

    print(f"Opening {args.port} @ {args.baud}")
    ser = serial.Serial(args.port, args.baud, timeout=2)
    time.sleep(args.warmup)

    if args.send_phase is not None:
        ser.write(f"{args.send_phase}\n".encode("utf-8"))
        print(f"Sent phase command: {args.send_phase}")

    received = 0
    start = time.time()
    while received < args.samples and time.time() - start < 15:
        raw = ser.readline().decode("utf-8", errors="ignore").strip()
        if not raw:
            continue

        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 2:
            print(f"INVALID: {raw}")
            continue

        try:
            turbidity = float(parts[0])
            temperature = float(parts[1])
        except ValueError:
            print(f"INVALID_NUMBERS: {raw}")
            continue

        received += 1
        print(f"OK {received}/{args.samples}: turbidity={turbidity:.0f} temperature={temperature:.2f}")

    ser.close()
    print(f"Samples received: {received}")
    return 0 if received > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
