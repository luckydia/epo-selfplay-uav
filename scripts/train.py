"""Run the simulator in train mode."""

from multiprocessing import freeze_support
from sys import argv

from src.uav_epo.cli import main


if __name__ == "__main__":
    freeze_support()
    main(["--mode", "train", *argv[1:]])
