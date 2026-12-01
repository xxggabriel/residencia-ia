"""Extrai os PNGs e resume as saídas de uma execução do gerador."""

import base64
import json
import sys
from pathlib import Path


def extract(notebook: Path, output_dir: Path) -> int:
    nb = json.loads(notebook.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = errors = unexecuted = 0
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        if cell["execution_count"] is None:
            print(f"[{index}] célula não executada")
            unexecuted += 1
        for output in cell["outputs"]:
            kind = output["output_type"]
            data = output.get("data", {})
            if kind == "error":
                print(f"[{index}] erro: {output['ename']} - {output['evalue']}")
                errors += 1
            elif kind == "stream":
                print(f"[{index}] saída:", "".join(output["text"])[:1500])
            if "image/png" in data:
                figures += 1
                path = output_dir / f"f{figures:02d}_c{index}.png"
                path.write_bytes(base64.b64decode("".join(data["image/png"])))
            if "text/markdown" in data:
                print(f"[{index}] Markdown:", "".join(data["text/markdown"]))
            elif "text/plain" in data and "image/png" not in data:
                print(f"[{index}] texto:", "".join(data["text/plain"])[:300].replace("\n", " | "))
    print(f"{figures} figuras, {errors} erros, {unexecuted} células pendentes")
    return int(bool(errors or unexecuted or not figures))


if __name__ == "__main__":
    sys.exit(extract(Path(sys.argv[1]), Path(sys.argv[2])))
