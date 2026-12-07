"""Auto-generates ASSUMPTIONS.md from the centralized parameter registry."""

from __future__ import annotations

from pathlib import Path
from core.params import PARAMETER_REGISTRY


def generate_assumptions_markdown() -> str:
    """Render ASSUMPTIONS.md content with every parameter's value, unit, range, and source."""
    lines: list[str] = [
        "# Physical Parameters and Modeling Assumptions",
        "",
        "This file is auto-generated from `core/params.py`. Every physical parameter carries its "
        "nominal value, unit, plausible uncertainty range, provenance (`DESIGN_DOC`, `DATASHEET`, "
        "`LITERATURE`, or `ASSUMPTION`), and engineering rationale.",
        "",
        "> **Uncertainty Notice:** Simulation outcomes are bounded by the accuracy of these parameters. "
        "Parameters tagged `ASSUMPTION` or `LITERATURE` should be calibrated with field tests before "
        "treating numerical margins as real-world validation.",
        "",
        "| Parameter | Category | Nominal | Unit | Range | Source | Reference / Notes |",
        "|---|---|---:|---|---|---|---|",
    ]
    for p in PARAMETER_REGISTRY:
        lines.append(
            f"| `{p.name}` | {p.category} | {p.value} | {p.unit} | "
            f"[{p.min_val}, {p.max_val}] | **{p.source}** | {p.reference} — {p.notes} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_assumptions_file(output_path: str | Path = "ASSUMPTIONS.md") -> Path:
    """Write the generated ASSUMPTIONS.md to disk."""
    path = Path(output_path)
    path.write_text(generate_assumptions_markdown(), encoding="utf-8")
    return path
