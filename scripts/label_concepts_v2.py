"""Compatibility entry point for the local annotation command."""

import sys

from legal_stage_class.cli import main


if __name__ == "__main__":
    main(["concepts", "annotate", *sys.argv[1:]])
