"""Independent server inference entrypoint.

This script does not import the project package. It only needs Gray's server
runtime, the exported TorchScript model and its manifest.
"""
import sys

from gray.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["server_infer", *sys.argv[1:]]))
