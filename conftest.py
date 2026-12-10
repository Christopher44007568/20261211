import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for candidate in (
    Path("/home/hj/.local/lib/python3.12/site-packages"),
    Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
):
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
