"""Export versioned JSON Schemas for repository documentation and cross-repo contracts."""

from __future__ import annotations

import json
from pathlib import Path

from vietflood.schemas import AssimilationPayload, SpaceToGroundHandoff


def export_all_schemas(output_dir: Path = Path("schemas")) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "hydro_telemetry_assimilation.schema.json": AssimilationPayload.model_json_schema(),
        "space_to_ground_handoff.schema.json": SpaceToGroundHandoff.model_json_schema(),
    }
    written: list[Path] = []
    for filename, schema_obj in targets.items():
        path = output_dir / filename
        path.write_text(json.dumps(schema_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    for p in export_all_schemas():
        print(f"Exported schema: {p}")
