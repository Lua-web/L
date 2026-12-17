# Live2D 모델 검증 (공식 Cubism Core, 헤드리스 Chromium)

`output/live2d/Amane_Lua_rig/`의 `.moc3`를 Live2D 공식 **Cubism Core for Web**으로 읽어 파라미터·모션·물리를 돌려 보고
PNG(와 영상)로 남기는 도구.

- `viewer.html` — Cubism Core + pixi.js 6 + pixi-live2d-display 0.4(cubism4)로 모델을 띄운다.
  `load(url)`, `view(x, y, w, h)`(PSD 픽셀 좌표의 사각형을 화면에 맞춤), `setStatic(pose)`(모든 파라미터를 기본값으로
  돌린 뒤 `pose`만 고정, 깜박임·호흡·대기 모션 끔, 물리는 켬), `setLive()`(깜박임·호흡·대기 모션 켬), `motion(group)`,
  `expression(name)`, `step(ms, n)`(n프레임 진행 후 그리기)를 쓴다.
- `shoot.js` — Playwright로 `viewer.html`을 열고 계획 JSON의 샷을 차례로 찍는다(`info.json`에 Core 버전·파라미터 목록).
- `sheet.py` — 찍은 PNG를 이름표 붙은 접촉 시트로.

Cubism Core는 Live2D의 독점 소프트웨어라 저장소에 넣지 않는다. 쓰려면
[Live2D Proprietary Software License](https://www.live2d.com/eula/live2d-proprietary-software-license-agreement_en.html)에
동의하고 받는다(개인·소규모 사업자 무료).

```bash
D=/어딘가/cubism; mkdir -p $D/core $D/web
curl -o $D/core/live2dcubismcore.min.js https://cubism.live2d.com/sdk-web/cubismcore/live2dcubismcore.min.js
(cd $D/web && npm init -y && npm install pixi.js@6.5.10 pixi-live2d-display@0.4.0)
cp scripts/live2d_check/* $D/
ln -sfn "$PWD/output/live2d/Amane_Lua_rig" $D/model
(cd $D && python3 -m http.server 8765 --bind 127.0.0.1 &)
```

계획 JSON 예(머리 X+30°와 입 벌림):

```json
{"w": 700, "h": 700, "model": "/model/Amane_Lua_rig.model3.json",
 "shots": [{"name": "head_x30", "view": [880, 430, 1440, 1440], "pose": {"ParamAngleX": 30}, "settle": 90},
           {"name": "mouth_open", "view": [1480, 1170, 240, 240], "pose": {"ParamMouthOpenY": 1}, "settle": 30},
           {"name": "talk", "view": [560, 330, 2000, 3556], "live": true, "motion": "Talk", "frames": 180}]}
```

```bash
cd $D && node shoot.js plan.json shots/        # 화면 크기 w×h, settle = 물리가 자리 잡을 프레임 수
python3 sheet.py sheet.png 3 0.6 shots/*.png
ffmpeg -framerate 30 -pattern_type glob -i 'shots/talk_*.png' -pix_fmt yuv420p talk.mp4
```

`view`는 정사각형이 아닌 사각형도 받지만 화면 비율과 다르면 남는 쪽을 가운데 정렬한다.
