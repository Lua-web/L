"""Tune tracking without changing the underlying Cubism parameter ranges."""
import sys, json
from pathlib import Path

doc = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
axes = {
    'ParamAngleX': (30, 18), 'ParamAngleY': (20, 20), 'ParamAngleZ': (30, 20),
    'ParamBodyAngleX': (5, 32), 'ParamBodyAngleY': (4, 38), 'ParamBodyAngleZ': (4.5, 36),
}
# No cheek deformation in the v4_4x runtime. Keep the Editor ID for future art.
doc['ParameterSettings'] = [p for p in doc['ParameterSettings']
                            if p['OutputLive2D'] != 'ParamCheekPuff']
found = set()
for p in doc['ParameterSettings']:
    output = p['OutputLive2D']
    if output in axes:
        limit, smoothing = axes[output]
        p.update(OutputRangeLower=-limit, OutputRangeUpper=limit, Smoothing=smoothing,
                 ClampInput=True, ClampOutput=True)
        found.add(output)
    elif output in ('ParamEyeLOpen', 'ParamEyeROpen'):
        p['Smoothing'] = 5
assert found == axes.keys()
Path(sys.argv[2]).write_text(json.dumps(doc, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
