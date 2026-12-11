"""Standalone hardware readiness launcher; offline unless explicitly selected."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from robot_services.readiness import main
    raise SystemExit(main())
