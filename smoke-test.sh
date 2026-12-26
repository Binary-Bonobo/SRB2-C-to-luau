#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/.c2luau-smoke-output}"
rm -rf "$OUT"
python3 "$ROOT/tools/c2luau/c2luau.py" \
  --root "$ROOT" \
  --files \
    src/m_fixed.c \
    src/p_mobj.c \
    src/v_video.c \
    tools/c2luau/tests/semantics.c \
  --out "$OUT"
python3 - "$OUT" <<'PY'
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
report = json.loads((out / "translation-report.json").read_text())
assert report["sources_translated"] == 4, report
assert not report["parse_failures"], report["parse_failures"]
assert report["unsupported_count"] == 0, report["units"]
fixture = (out / "tools/c2luau/tests/semantics.luau").read_text()
assert "platform.system.ptr_diff(" in fixture
assert "local c2luau_static_counter" in fixture
types = (out / "types.luau").read_text()
assert "export type c2luau_fixture_t" in types
assert "function constructors.new_c2luau_fixture_t()" in types
assert (out / "platform/compat.luau").exists()
assert (out / "platform/wad.luau").exists()
assert "string_table: string?" in types, types
assert "opaque: any" in types, types
assert "??" not in types, "invalid nested optional annotation"
video = (out / "platform/video.luau").read_text()
assert "local function ptrParts(pointer: any)" in video
assert "Video.blitIndexed(editableImage, source, paletteBuffer" in video
used = set()
for module in (out / "src").rglob("*.luau"):
    import re
    used.update(re.findall(r"platform\.system\.([A-Za-z_][A-Za-z0-9_]*)", module.read_text()))
system = (out / "platform/system.luau").read_text()
defined = set(re.findall(r"(?:function System\.|System\.)([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|=)", system))
assert not (used - defined), sorted(used - defined)
print("c2luau smoke test passed")
PY
