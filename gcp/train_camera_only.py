"""lerobot-train with the camera-only patch applied. Takes the same arguments as lerobot-train."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import camera_only  # noqa: E402,F401

from lerobot.scripts.lerobot_train import main  # noqa: E402

if __name__ == "__main__":  # data-loader workers re-import this file
	main()
