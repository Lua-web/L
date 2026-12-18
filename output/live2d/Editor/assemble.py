"""Restore the editor project from the ten binary pieces in this directory."""
from pathlib import Path
import hashlib, tempfile

root = Path(__file__).resolve().parent
target = root / 'Amane_Lua.cmo3'
expected = '5eda9f17f83418066fb4c5712100efcd9301aec496fcd95d4ef0bf483b61a27a'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

if target.exists():
    if digest(target) != expected:
        raise SystemExit('An edited project already exists. Back it up before assembling.')
else:
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)/target.name
        with path.open('xb') as f:
            for n in range(1, 11):
                piece = root / f'{target.name}.{n:03d}'
                f.write(piece.read_bytes())
        if digest(path) != expected:
            raise SystemExit('Checksums differ. Check all ten pieces.')
        if target.exists():
            raise SystemExit('Destination was created during assembly.')
        path.rename(target)
print('SHA-256 OK', target)
