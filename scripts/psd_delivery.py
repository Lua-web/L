"""Package the 89 rig planes as a layered editing PSD with their own unique Photoshop IDs."""
import json, sys, tempfile, subprocess
from pathlib import Path
from psd_tools import PSDImage
from psd_tools.constants import Tag, BlendMode

source, destination = map(Path, sys.argv[1:])
assert source.resolve() != destination.resolve()
psd = PSDImage.open(source)
assert psd.size == (4160, 10880) and psd.channels == 4 and psd.depth == 8
assert len(psd) == len({layer.name for layer in psd}) == 89
hidden = {'벌린 입', '윗니', '혀'}
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    stack = []
    for i,layer in enumerate(psd,1):
        assert not layer.is_group() and not layer.has_mask() and not layer.clipping
        assert layer.blend_mode == BlendMode.NORMAL and layer.opacity == 255
        layer._record.tagged_blocks.set_data(Tag.LAYER_ID, i)
        layer._record.name = f'Lua_{i:03d}'
        layer.visible = layer.name not in hidden
        if layer.visible:
            f = folder / f'{i}.png'
            layer.topil().save(f)
            stack.append(dict(input=str(f),left=layer.left,top=layer.top))
    data = dict(width=psd.width,height=psd.height,layers=stack)
    (folder/'layers.json').write_text(json.dumps(data))
    subprocess.run(['node',str(Path(__file__).with_name('psd_preview.cjs')),tmp],check=True)
    psd._update_record()
    psd._record.layer_and_mask_information.layer_info.layer_count = -len(psd)
    psd._record.image_data.set_data([(folder/str(i)).read_bytes() for i in range(4)], psd._record.header)
    with destination.open('wb') as fp:
        psd._record.write(fp)
result = PSDImage.open(destination)
assert len(result) == len({l.name for l in result}) == len({l.layer_id for l in result}) == 89
assert {l.name for l in result if not l.visible} == hidden
assert all(l.name==r.name and l.bbox==r.bbox and l.topil().tobytes()==r.topil().tobytes()
           for l,r in zip(PSDImage.open(source),result))
print('All 89 planes retained, including hidden mouth parts. Names, IDs and bounds verified.')
