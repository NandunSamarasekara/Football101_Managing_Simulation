"""scripts/play_ui.py — Launch the Pygame UI (works from any directory)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui.app import main  # noqa: E402

if __name__ == "__main__":
    main()
