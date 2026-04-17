"""
Compatibility evaluation entry.

This script now delegates to `evaluate_system_bank_ner.py` so that:
- latency optimization,
- F1-oriented parsing/post-processing,
- text encoding/garble fixes,
all stay consistent in one maintained implementation.
"""

from evaluate_system_bank_ner import main


if __name__ == "__main__":
    main()
