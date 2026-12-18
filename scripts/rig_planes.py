"""Export the separated texture planes for the 4x rig builder and Blender."""
from pathlib import Path
import json
import sys
from psd_tools import PSDImage

root = Path(sys.argv[2])
root.mkdir(exist_ok=True, parents=True)
psd = PSDImage.open(sys.argv[1])
assert psd.size == (4160, 10880) and len(psd) == 89
meta = {}
for i, layer in enumerate(psd, 1):
    meta[i] = [layer.name, layer.left, layer.top, layer.width, layer.height]
    if i <= 9 or i >= 52 or i in (37, 38):
        layer.topil().save(root / f"{i}.png")
(root / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
