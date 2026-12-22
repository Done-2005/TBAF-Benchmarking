"""Rebuild Phase 10 source CSVs, render all 10 charts, and persist PLOT_LOG."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import phase10_plot_common as common  # noqa: E402
import generate_phase10_charts_and_data as gen  # noqa: E402
import render_fig01_05 as r15  # noqa: E402
import render_fig06_10 as r610  # noqa: E402


def main():
    common.PNG.mkdir(parents=True, exist_ok=True)
    common.SVG.mkdir(parents=True, exist_ok=True)
    common.VAL.mkdir(parents=True, exist_ok=True)
    gen.build_all_source_data()
    common.PLOT_LOG.clear()
    r15.render_fig01()
    r15.render_fig02()
    r15.render_fig03()
    r15.render_fig04()
    r15.render_fig05()
    r610.render_fig06()
    r610.render_fig07()
    r610.render_fig08()
    r610.render_fig09()
    r610.render_fig10()
    out = common.VAL / "plotted_values.json"
    out.write_text(json.dumps(common.PLOT_LOG, indent=2), encoding="utf-8")
    print(f"Rendered 10 charts; PLOT_LOG entries: {len(common.PLOT_LOG)} -> {out}")


if __name__ == "__main__":
    main()
