"""``python -m bondsim [file.bsim]`` starts the Bondsim editor."""
import sys

from bondsim.gui.app import main

if __name__ == "__main__":
    sys.exit(main(sys.argv))
