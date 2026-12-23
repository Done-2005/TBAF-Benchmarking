#!/usr/bin/env python3
"""Read-only consistency check of the Stage D harness boundary.

The harness code that turned Goose stdout into checkpoint JSON / results JSON is
not preserved. This script tests whether the preserved artifacts are internally
consistent, which is the strongest available evidence about the boundary:

  stdout.txt  --CKPT_BEGIN..CKPT_END-->  *_ckpt.json (params + header)
  stdout.txt  --init/step/final lines--> STAGE_D_RESULTS.json (history/finals)

It does not run the harness and changes nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
STAGE_D = EV / "phase9" / "stage_d"
RESULTS = STAGE_D / "reports" / "STAGE_D_RESULTS.json"
OUT = Path(__file__).resolve().parent.parent / "results" / "harness_artifact_consistency.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_stdout(text: str) -> dict:
    lines = text.splitlines()
    init = next(l for l in lines if l.startswith("init_train_loss="))
    final = [l for l in lines if l.startswith("final_")]
    steps = [l for l in lines if l.startswith("step=")]
    b = lines.index("CKPT_BEGIN")
    e = lines.index("CKPT_END")
    header = {}
    params = {}
    for line in lines[b + 1:e]:
        if line.startswith("ckpt."):
            k, v = line[len("ckpt."):].split("=", 1)
            header[k] = int(v)
        elif line.startswith("p."):
            k, v = line[2:].split("=", 1)
            params[int(k)] = float(v)
    return {"init": init, "final": final, "steps": steps, "header": header, "params": params,
            "ckpt_lines": e - b - 1, "line_count": len(lines)}


def num_after(line: str, key: str) -> float:
    m = re.search(re.escape(key) + r"=(-?[0-9.eE+]+)", line)
    if not m:
        raise ValueError(f"{key} not found in {line!r}")
    return float(m.group(1))


def main() -> int:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    report = {
        "schema": "phase10.d_pilot_readiness_closure.harness_artifact_consistency.v1",
        "stage_d_results": {"path": str(RESULTS), "sha256": sha(RESULTS)},
        "pipelines": {},
        "all_consistent": True,
    }

    for pipe, rkey in (("nrtf", "nrtf_cleanroom"), ("rtf", "rtf_frozen")):
        log = STAGE_D / "logs" / f"train_{pipe}"
        stdout_path = log / "stdout.txt"
        ckpt_path = STAGE_D / "checkpoints" / f"{pipe}_ckpt.json"
        parsed = parse_stdout(stdout_path.read_text(encoding="utf-8"))
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))

        header_ok = (
            parsed["header"].get("vocab") == ck["vocab"]
            and parsed["header"].get("seq") == ck["seq"]
            and parsed["header"].get("d_model") == ck["d_model"]
            and parsed["header"].get("n_heads") == ck["n_heads"]
            and parsed["header"].get("d_ff") == ck["d_ff"]
            and parsed["header"].get("n") == ck["n"]
        )
        n = ck["n"]
        params_ok = (
            len(parsed["params"]) == n
            and all(parsed["params"].get(i) == ck["params"][i] for i in range(n))
        )
        first_diff = None
        if not params_ok:
            for i in range(n):
                if parsed["params"].get(i) != ck["params"][i]:
                    first_diff = {"index": i, "stdout": parsed["params"].get(i), "ckpt": ck["params"][i]}
                    break

        r = results["pipelines"][rkey]["train"]
        init_ok = num_after(parsed["init"], "init_train_loss") == r["init_loss"]
        final_ok = (
            num_after(parsed["final"][0], "final_train_loss") == r["train_loss"]
            and num_after(parsed["final"][1], "final_val_loss") == r["val_loss"]
            and num_after(parsed["final"][2], "final_test_loss") == r["test_loss"]
        )
        hist_ok = True
        hist_detail = []
        for row, line in zip(r["history"], parsed["steps"]):
            ok = (
                num_after(line, "sample_loss") == row["sample_loss"]
                and num_after(line, "train_loss") == row["train_loss"]
                and num_after(line, "val_loss") == row["val_loss"]
                and int(num_after(line, "step")) == row["step"]
            )
            hist_ok = hist_ok and ok
            hist_detail.append({"step": row["step"], "match": ok})

        entry = {
            "stdout": {"path": str(stdout_path), "sha256": sha(stdout_path),
                       "lines": parsed["line_count"],
                       "ckpt_lines": parsed["ckpt_lines"]},
            "checkpoint": {"path": str(ckpt_path), "sha256": sha(ckpt_path), "n": n},
            "header_match": header_ok,
            "params_match_exactly": params_ok,
            "first_param_diff": first_diff,
            "init_line_matches_results": init_ok,
            "final_lines_match_results": final_ok,
            "history_lines_match_results": hist_ok,
            "history_detail": hist_detail,
        }
        entry["all_consistent"] = all((
            header_ok, params_ok, init_ok, final_ok, hist_ok,
        ))
        report["pipelines"][pipe] = entry
        report["all_consistent"] = report["all_consistent"] and entry["all_consistent"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for pipe, e in report["pipelines"].items():
        print(f"{pipe}: header={e['header_match']} params={e['params_match_exactly']} "
              f"init={e['init_line_matches_results']} final={e['final_lines_match_results']} "
              f"history={e['history_lines_match_results']} n={e['checkpoint']['n']}")
    print("ALL_CONSISTENT", report["all_consistent"])
    return 0 if report["all_consistent"] else 1


if __name__ == "__main__":
    sys.exit(main())
