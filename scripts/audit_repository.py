#!/usr/bin/env python3
"""Create a compact, machine-readable inventory of the committed repository."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def tracked_files() -> list[str]:
    result = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True)
    return sorted(line for line in result.stdout.splitlines() if line)


def zip_inventory(path: Path) -> dict[str, int]:
    import zipfile

    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    if path.suffix == ".pptx":
        return {"slides": len([name for name in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)])}
    if path.suffix == ".docx":
        return {"document_xml_parts": len([name for name in names if name.startswith("word/") and name.endswith(".xml")])}
    return {}


def output_inventory(path: Path) -> dict:
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        result = {"type": "json", "top_level": type(value).__name__}
        if isinstance(value, list):
            result["rows"] = len(value)
            if value and isinstance(value[0], dict):
                result["keys"] = sorted(value[0])
                if "question_id" in value[0]:
                    result["unique_questions"] = len({row.get("question_id") for row in value})
                if "person_id" in value[0]:
                    result["unique_people"] = len({row.get("person_id") for row in value})
        elif isinstance(value, dict):
            result["keys"] = sorted(value)
        return result
    if path.suffix in {".pptx", ".docx"}:
        return {"type": "office-zip", **zip_inventory(path)}
    if path.suffix == ".pdf":
        raw = path.read_bytes()
        return {"type": "pdf", "bytes": len(raw), "page_markers": raw.count(b"/Type /Page")}
    return {"type": path.suffix.lstrip(".") or "file", "bytes": path.stat().st_size}


def main() -> None:
    files = tracked_files()
    source_files = []
    for relative in files:
        path = ROOT / relative
        if path.suffix != ".py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        source_files.append(
            {
                "path": relative,
                "lines": text.count("\n") + 1,
                "data_dependency": bool(re.search(r"survey_|personas_|hackathon_dataset|final_test_questions", text, re.I)),
                "network_or_secret_surface": bool(re.search(r"gemini|openai|requests|urllib|http|api[_-]?key|os\.environ", text, re.I)),
                "has_cli_entrypoint": "if __name__ == \"__main__\"" in text,
            }
        )
    committed_artifacts = []
    for relative in files:
        path = ROOT / relative
        if path.suffix in {".json", ".pdf", ".pptx", ".docx"} and not relative.startswith("data/") and not relative.startswith("app/"):
            committed_artifacts.append({"path": relative, **output_inventory(path)})
    inventory = {
        "baseline_commit": "0c9730f",
        "tracked_file_count_at_baseline": 77,
        "python_source_count_at_baseline": 48,
        "current_tracked_file_count": len(files),
        "initial_committed_test_count": 0,
        "source_files": source_files,
        "committed_artifacts": committed_artifacts,
        "findings": [
            "Raw survey/persona inputs are absent from the baseline commit and ignored by .gitignore.",
            "The committed prediction JSON has predictions but no answer key.",
            "The committed reranking report contains absolute paths outside the repository.",
            "Original top-level BranchArena documents are unrelated historical material.",
        ],
    }
    output_json = ROOT / "docs" / "audit" / "repository_inventory.json"
    output_json.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Repository inventory",
        "",
        f"Baseline commit: `{inventory['baseline_commit']}`",
        f"Baseline tracked files: **{inventory['tracked_file_count_at_baseline']}**",
        f"Baseline Python sources: **{inventory['python_source_count_at_baseline']}**",
        f"Initial committed tests: **{inventory['initial_committed_test_count']}**",
        "",
        "## Python source inventory",
        "",
        "| File | Lines | Data dependency | Network/secret surface | CLI |",
        "| --- | ---: | :---: | :---: | :---: |",
    ]
    for item in source_files:
        lines.append(
            f"| `{item['path']}` | {item['lines']} | {'yes' if item['data_dependency'] else 'no'} | {'yes' if item['network_or_secret_surface'] else 'no'} | {'yes' if item['has_cli_entrypoint'] else 'no'} |"
        )
    lines.extend(["", "## Committed binary and JSON artifacts", "", "| File | Shape | Details |", "| --- | --- | --- |"])
    for item in committed_artifacts:
        details = ", ".join(f"{key}={value}" for key, value in item.items() if key not in {"path", "type"}) or item["type"]
        lines.append(f"| `{item['path']}` | {item['type']} | {details} |")
    lines.extend(["", "## Audit findings", ""])
    lines.extend(f"- {finding}" for finding in inventory["findings"])
    (ROOT / "docs" / "audit" / "repository_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"source_files": len(source_files), "committed_artifacts": len(committed_artifacts), "output": str(output_json)}, indent=2))


if __name__ == "__main__":
    main()

