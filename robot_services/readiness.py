"""Readiness reports; offline by default, explicit read-only robot connection."""

import argparse
import asyncio
import importlib
from importlib import metadata
import json
import math
import platform
from pathlib import Path
import subprocess
import sys

from .qi_service import QiRobotService


def item(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def offline_checks():
    """Run inside an isolated child process. Never connect or listen."""
    results = [item("Runtime", "PASS", f"{platform.system()} {platform.release()}, "
                    f"{platform.machine()}, Python {platform.python_version()}")]
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        results.append(item("Deployment platform", "WARNING",
                            "Planned connector target is Pop!_OS Linux x86-64; this runtime differs."))
    if sys.version_info < (3, 10):
        results.append(item("Python", "FAIL", "Python 3.10 or newer is required."))
    try:
        qi = importlib.import_module("qi")
        session = qi.Session()
        if session is None:
            raise RuntimeError("qi.Session() returned no session")
        try:
            version = metadata.version("qi")
        except metadata.PackageNotFoundError:
            version = "unknown"
        results.append(item("qi SDK", "PASS", f"Session created without connecting; package {version}."))
    except Exception as exc:
        results.append(item("qi SDK", "FAIL", str(exc)))
    results.append(item("Physical compatibility", "NOT TESTED",
                        "Offline checks cannot verify robot firmware, sensors, or physical behavior."))
    return results


async def connection_checks(service):
    """Use read-only adapter methods and always attempt disconnection."""
    results = []
    try:
        status = await service.connect()
        if not status.connected:
            raise RuntimeError("SDK did not confirm a connection")
        results.append(item("Connection", "PASS", "SDK session confirmed; no actuation enabled."))
        services = await service.inspect_services()
        for name, available in services.items():
            severity = "FAIL" if name in ("ALBattery", "ALMemory") else "WARNING"
            results.append(item(name, "PASS" if available else severity,
                                "Service resolved; no command invoked." if available else "Service unavailable."))
        snapshot = await service.read_telemetry()
        for name in ("battery", "imu", "ultrasonic", "fsr", "joints"):
            sample = getattr(snapshot, name)
            quality = sample.quality.value
            severity = "PASS" if quality == "valid" else "FAIL" if quality == "invalid" else "WARNING"
            results.append(item(name, severity, quality + (": " + sample.error if sample.error else "")))
        if not (await service.get_status()).connected:
            raise RuntimeError("Connection lost after telemetry read")
    except Exception as exc:
        results.append(item("Read-only inspection", "FAIL", str(exc)))
    finally:
        try:
            await service.disconnect()
            results.append(item("Disconnect", "PASS", "Local adapter cleanup completed."))
        except Exception as exc:
            results.append(item("Disconnect", "FAIL", str(exc)))
    results.append(item("Physical operation", "NOT TESTED",
                        "No posture, walking, turning, sonar activation, or camera capture requested. "
                        "Service presence does not establish physical readiness or sensor freshness."))
    return results


def worker(mode, host, port, timeout):
    results = offline_checks()
    if host:
        try:
            service = QiRobotService(host, port, timeout)  # Posture remains disabled.
            results.append(item("Connection settings", "PASS", service.endpoint))
        except ValueError as exc:
            results.append(item("Connection settings", "FAIL", str(exc)))
            return results
    if mode == "read-only":
        if any(r["status"] == "FAIL" for r in results):
            results.append(item("Robot connection", "NOT TESTED", "Fix offline failures first."))
        else:
            results.extend(asyncio.run(connection_checks(service)))
    else:
        results.append(item("Robot connection", "NOT TESTED", "Offline mode; no connection attempted."))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "read-only"), default="offline")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=9559)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0 or not 1 <= args.port <= 65535:
        parser.error("timeout must be positive and finite; port must be 1..65535")
    if args.mode == "read-only" and not args.host:
        parser.error("--host is required in read-only mode")
    if args.worker:
        print("READINESS_RESULT=" + json.dumps(worker(args.mode, args.host, args.port, args.timeout)))
        return 0
    command = [sys.executable, "-B", "-m", "robot_services.readiness", "--worker",
               "--mode", args.mode, "--port", str(args.port), "--timeout", str(args.timeout)]
    if args.host:
        command.extend(["--host", args.host])
    try:
        # Bound native import/session hangs as well as async calls. No automatic retries.
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=15 + 30 * args.timeout,
                                cwd=Path(__file__).resolve().parents[1])
        lines = [line.removeprefix("READINESS_RESULT=") for line in result.stdout.splitlines()
                 if line.startswith("READINESS_RESULT=")]
        if result.returncode or not lines:
            raise RuntimeError("SDK probe process failed; no complete report returned.")
        checks = json.loads(lines[-1])
    except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
        checks = [item("Probe process", "FAIL", str(exc))]
    report = {"mode": args.mode, "checks": checks,
              "physical_readiness_verified": False}
    if args.json:
        print(json.dumps(report))
    else:
        print(f"NAO readiness check â€” {args.mode}")
        for check in checks:
            print(f"[{check['status']}] {check['check']}: {check['detail']}")
        print("Physical readiness is NOT verified by this tool.")
    return 1 if any(c["status"] == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
