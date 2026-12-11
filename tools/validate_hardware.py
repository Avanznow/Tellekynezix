"""Launch one hardware validation stage; robot host must be explicitly supplied."""
from pathlib import Path
import sys
if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from robot_services.hardware_validation import main
    raise SystemExit(main())
