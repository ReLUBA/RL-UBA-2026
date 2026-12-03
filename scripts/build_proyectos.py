"""Genera assets/proyectos.json a partir de proyectos/*/meta.json (ignora los que empiezan con '_')."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
proyectos_dir = root / "proyectos"
out_path = root / "assets" / "proyectos.json"

proyectos = []
for d in sorted(proyectos_dir.iterdir()):
    if not d.is_dir() or d.name.startswith("_"):
        continue
    meta_path = d / "meta.json"
    if not meta_path.exists():
        continue
    meta = json.loads(meta_path.read_text())
    meta["slug"] = d.name
    proyectos.append(meta)

out_path.write_text(json.dumps(proyectos, ensure_ascii=False, indent=2))
print(f"{len(proyectos)} proyectos -> {out_path}")
