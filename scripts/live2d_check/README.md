# Cubism Core 실행 검증

뷰어 코드와 테스트 도구만 저장소에 포함했다. [Live2D](https://www.live2d.com/)에서 사용 조건에 맞게 받은 Web용 Core 파일을 준비한다. 아래 명령은 저장소 루트에서 시작한다.

```bash
D="$PWD/work/test"
mkdir -p "$D/core" "$D/web"
cp /path/to/live2dcubismcore.min.js "$D/core/"
cp scripts/live2d_check/{viewer.html,shoot.js,poses.js,performance.py,sheet.py} "$D/"
ln -sfn "$PWD/output/live2d/Amane_Lua" "$D/packaged"
cd "$D"
npm install --no-save playwright
npx playwright install chromium
(cd web && npm init -y && npm install pixi.js@6.5.10 pixi-live2d-display@0.4.0)
python3 -m http.server 8765 --bind 127.0.0.1 &
server=$!
trap 'kill "$server"' EXIT
python3 performance.py performance.json
node poses.js poses.json
node shoot.js performance.json shots
ffmpeg -framerate 30 -i 'shots/lua_%04d.png' -pix_fmt yuv420p lua.mp4
```

- `poses.js`는 MOC3의 ID, 마스크, 삼각형 인덱스, UV, 텍스처 참조를 확인한다. 회전 245조합에서 입을 닫고 벌릴 때, 두 눈을 감을 때, 좌우로 윙크할 때를 측정하고 발화 21단계도 검사한다. 정점과 불투명도에 유효하지 않은 수가 있거나 턱이 위로 움직이면 실패한다.
- `performance.py`는 입력값을 프레임별로 만들고 `shoot.js`가 WebGL로 그린다. 앞의 180프레임은 비교 영상의 왼쪽 화면이다. 이후 전신과 모션 5개, 표정 7개를 따로 불러오고 `info.json`, `drawables.json`, `console.log`를 저장한다.
- `view`의 좌표는 PSD 원점에서 시작하는 x, y, 너비, 높이다. `poseAt`은 물리 계산 전에 해당 프레임에 적용된다. 개별 동작을 테스트하려면 `live`를 true로 두고 `motion`에 그룹 이름을 지정한다.


## 비교 영상 다시 만들기

위 과정으로 얻은 `work/test/shots`와 Blender의 렌더 결과를 사용한다. 저장소 루트에서 실행한다. FFmpeg의 drawtext와 DejaVu Sans 글꼴이 필요하다.

```bash
blender -b output/3d/Amane_Lua.blend --python-exit-code 1 -P scripts/blender/check.py -- preview work/frames
bash scripts/compare_motion.sh work/test/shots work/frames work/video
```
