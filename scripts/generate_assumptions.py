"""CLI utility to regenerate ASSUMPTIONS.md from core/params.py."""

from __future__ import annotations

from core.assumptions_gen import write_assumptions_file


def main() -> None:
    path = write_assumptions_file("ASSUMPTIONS.md")
    print(f"Wrote {path.resolve()}")


if __name__ == "__main__":
    main()
