# 아마네 루아 — Live2D 리깅 · 3D 모델 제작 프롬프트

파츠 분리 PSD(`output/v4/Amane_Lua_Live2D_parts_v4.psd`, 87파츠)에서 시작해 (A) 움직이는 Live2D 모델(.moc3)과
(B) 같은 캐릭터의 3D 모델(.blend · VRM)을 만드는 작업 프롬프트와, 이 저장소에서 실행한 기록.
파츠 분리 PSD를 만드는 과정은 `prompt/Amane_Lua_PSD_parts_prompt.md`.

---

## PROMPT

# 역할

당신은 Live2D 리거이자 3D 캐릭터 아티스트다. 이미 레이어가 나뉜 원화 PSD로, 원화를 바꾸지 않고(기본 자세의 그림은 PSD 합성과
같아야 한다) 움직이는 Live2D 모델을 만들고, 같은 디자인의 3D 모델을 만든다.

# 입력

| 항목 | 값 |
|---|---|
| 파츠 PSD | `output/v4/Amane_Lua_Live2D_parts_v4.psd` — 3120×8160(그림 2880×7920 + 위 240 · 좌우 120 여백), 87파츠 + 숨긴 참고 레이어, 한글 레이어명, 좌우(L/R)는 캐릭터 기준(캐릭터의 왼쪽 = 그림의 오른쪽) |
| 입 | `입`(다문 입 선), `입안`(숨김: 벌린 입 한 장 — 입속 · 혀 · 윗니를 단색 3가지로) |
| 원화 | `output/v4/`의 업스케일 · 컷아웃 (3D 질감 · 형태 참고) |

# A. Live2D

## A1단계 — 리그용 PSD (`scripts/live2d_rig_psd.py`)

자동 리깅 도구(PSD2Live)는 레이어 이름으로 부위를 알아본다. 그림 픽셀은 그대로 두고 이름과 구조만 맞춘다.

1. **부위 이름**: 이름 전체가 도구의 별칭이거나 별칭 + `_`/`-`/공백으로 시작해야 한다(한국어 별칭 있음: 뒷머리, 앞머리, 옆머리,
   흰자, 눈동자, 윗속눈썹, 아랫속눈썹, 눈썹, 얼굴, 목, 상의, 몸, 팔, 손, 소매, 스커트, 허벅지, 종아리, 다리, 신발, 머리장식,
   귀걸이, 목장식 …). 별칭이 아닌 이름은 앞에 붙인다: `아호게`→`바보털`, `초커`→`목장식_초커`, `목리본_보석`→`목장식_리본보석`,
   `커프스_L`→`소매_커프스_l`, `허리리본`→`상의_허리리본`, `의상프릴_상`→`상의_프릴`, `의상프릴_하_앞판`→`스커트_앞판`,
   `발목리본_L`→`신발_발목리본_l`, `가터`→`다리_가터`, `금사슬_L`→`스커트_금사슬_l` …(`리본`만 쓰면 머리장식으로 읽힌다).
2. **좌우**: 이름 끝의 `_l`/`_r`만 좌우로 읽힌다 → `뒷머리_L_바깥_상` → `뒷머리_바깥_상_l`, `앞머리_L1` → `앞머리_1_l`.
   좌우 기준은 도구도 캐릭터 기준이라 그대로 옮긴다.
3. **입**: 도구는 "가장 크게 벌린 입"을 그려 주면 닫는 모양을 스스로 만든다.
   - `입안` 한 장을 색으로 나눠 `벌린 입`(입속 모양 전체, 입속 색) · `윗니` · `혀`로(단색 그림이라 경계는 4배 확대 → 가우시안 →
     축소로 안티에일리어싱). 셋 다 보이게 두고, 이와 혀는 도구가 입속 안으로 클리핑한다.
   - `입`(다문 입 선)은 `다문 입`으로 — 쉴 때 보이고 입이 열리면 벌린 입으로 넘어간다.
4. **그룹 풀기**: 도구는 PSD 그룹마다 Cubism 파츠를 하나씩 더 만들면서 ID를 그룹 이름(한글)에서 따오는데 Cubism ID에는
   영문 · 숫자 · `_`만 쓸 수 있다. 그룹을 풀어 레이어 89장을 한 줄로 둔다(순서 유지). 파츠는 도구가 태그로 만든다.
5. 숨긴 참고 레이어(업스케일 원본)는 뺀다.

## A2단계 — 뒷머리 밑칠 (`scripts/live2d_backhair.py`)

파츠 PSD는 얼굴 · 목 · 몸 뒤에 가려진 뒷머리를 평평한 색으로 칠해 두었다. 고개를 돌리면 얼굴과 앞머리가 비켜나며 그 평평한
보라색 덩어리(원래 머리보다 어둡고, 리본 · 바보털 윤곽을 따라 칠해진 모양)가 그대로 드러난다. 기본 자세의 그림은 바꾸지 않고
가려진 픽셀만 고친다.

1. **가려진 픽셀**: 뒷머리 레이어(9장)마다 그 위 모든 레이어의 덮임 `1−Π(1−α)`가 0.98을 넘는 픽셀 = 밑칠. 나머지는 손대지 않는다.
2. **머리 타원**: `뒷머리_상` 윤곽 중 1150줄 위, 액세서리(리본 매듭 · 리본 꼬리 · 달 핀 · 바보털)에서 15px 넘게 떨어진 점들에
   타원을 맞춘다(중심 1581, 1064 · 지름 1056×1352 · 176°, 3% 키움).
3. **리본 윤곽선 옮기기**: 파츠 분리 때 머리 리본의 바깥 윤곽선(리본 바로 바깥 1~4px 선)이 리본이 아니라 뒷머리 레이어에
   들어갔다. 리본이 머리와 같이 움직이면 이 선이 뒷머리에 유령처럼 남는다. 뒷머리 픽셀 중 리본(α>0.05 — 리본 고리는 비치는
   천이라 안쪽 α가 낮다)에서 10px 안, 머리 타원과 몸(얼굴 · 목 · 몸통 15px 팽창) 밖, 덮임 0.98 미만인 것을 가장 가까운 리본
   레이어로 옮긴다(리본 아래에 합성: 기본 자세 그림은 같다 — 리본 매듭 4,869px, 꼬리 15,195px). 뒷머리에 생긴 구멍은
   주변이 머리카락이면(반지름 6 닫힘) 남겨서 머리결로 다시 칠하고, 바깥(배경 쪽)이면 지운다.
4. **다듬기**: 1150줄 위에서 머리 타원 · 몸 밖에 있는 밑칠은 지운다(리본 · 바보털 모양 — `뒷머리_상` 46,453px, `뒷머리_안쪽_상_r`
   7,343px). 1150줄 아래(목 · 어깨 · 등 뒤)는 머리가 있는 자리라 그대로.
5. **머리결 칠하기**(밑칠 3,786,532px, 5장: `뒷머리_상`, `뒷머리_안쪽_상/하_l/r` + 윤곽선을 옮긴 `뒷머리_바깥_상_r`):
   - 밝기를 보이는 머리 쪽으로: LAB 명도 중앙값 181 → 196 쪽으로 80%(보이는 머리 중앙값 203).
   - 결 방향: 정수리(타원 위쪽 42% 지점)에서 퍼지고, 머리 중심보다 아래는 점점 아래로 꺾이며 약하게 물결(±0.22rad).
   - 가닥 4벌(1만px당 개수 · 길이 · 굵기 · 명도 · 불투명도): 넓은 그늘 띠 1.6 · 250~700 · 10~22 · −14 · 0.22,
     중간 가닥 4.0 · 180~600 · 3~7 · +7 · 0.28, 가는 어두운 결 3.0 · 150~500 · 1~2 · −38 · 0.30,
     하이라이트 1.4 · 120~380 · 2~4 · +26 · 0.30. 안티에일리어싱 선 + σ0.8 흐림, 시드 고정(같은 입력 → 같은 결과).
   - 밑칠이 배경과 닿는 가장자리에 명도 −55 윤곽선(3px, 0.55).
   - 밑칠/보이는 픽셀 경계는 σ1.5로 섞는다.
   - Stable Diffusion 인페인팅(anything-4.0)도 시도했지만 목 · 어깨 모양 밑칠에 사람 뒷모습(맨어깨)을 그리고 가는 머리 가닥
     자리에 잡티를 만들어 쓰지 않았다.
6. 결과: 바뀐 레이어(뒷머리 6장 + 리본 2장)의 PNG와 `index.json` → A1 스크립트가 세 번째 인자로 받아 그 레이어를 바꿔 넣는다.

검수: 기본 자세 합성(모든 레이어 일반 합성) 비교 — 최대 차이 9.4, 2 넘게 다른 픽셀 8개(밑칠로 바뀐 픽셀이 위 레이어의
반투명 가장자리로 아주 조금 비치는 곳), 8 넘는 픽셀 1개.

## A3단계 — 자동 리깅 (PSD2Live 3.15.0)

PSD2Live(GPL-3.0 앱, MIT 런타임 · 포맷 모듈, https://github.com/tsunehimatoi/psd2live)를 소스에서 빌드해(JDK 25,
`./gradlew writeRunArgs`) 헤드리스 CLI로 실행한다. 기본 설정 그대로: 텍스처 4096×4장, 메시 간격 64, 머리 회전 1.0, 몸 1.0,
물리 · 모션 · 표정 생성, 눈썹 · 눈이 앞머리 너머로 비침(0.5).

```bash
psd2live --input output/live2d/Amane_Lua_rig.psd --output output/live2d/Amane_Lua_rig --lang en
psd2live export output/live2d/Amane_Lua_rig.psd --target vtube-studio --output <임시>   # .vtube.json · 아이콘 (moc3는 같은 파일)
```

모든 레이어가 태그를 받는다(89장 전부 preset 분류, 모름 0). 만들어지는 것: 드로어블 96, 디포머 78, 파라미터 94, 물리 그룹
24(눈 흔들림, 리본 4갈래, 뒷머리 · 앞머리 · 바보털, 팔 흔들림, 눈썹 · 입 스프링), 모션 5(Idle 12초 반복, Blink, Nod,
Shake, Talk), 표정 7(Smile, Sad, Angry, Surprised, Shy, Sleepy, Gloomy), `EyeBlink` · `LipSync` 그룹.

주요 파라미터: 머리 `ParamAngleX/Y/Z`(±30/±20/±30), 몸 `ParamBodyAngleX/Y/Z`(±10), 눈 `ParamEyeL/ROpen`(0~2, 1이 기본) ·
`ParamEyeL/RSmile` · `ParamEyeBallX/Y`, 눈썹 `ParamBrowL/RY` · `Angle` · `Form`, 입 `ParamMouthOpenY` · `ParamMouthForm` ·
모음 `ParamA/I/U/E/O`, 호흡 `ParamBreath`, 볼 `ParamCheek`, 팔 `ParamArmL/RSwing`, 머리카락 · 리본 물리 출력.

도구가 남기는 경고(20개, 모두 확인함):
- 이름 중복(뒷머리_바깥_하 등 6개): 좌우 쌍이라 같은 이름 — 도구가 레이어 ID로 구분, 정상.
- `PartHeadAccessories` 공유 파츠 ID가 64바이트를 넘음: moc3에는 `m32_shared_part_PartHeadAccessories_6153349976`로 줄여 씀.
- 입(다문 입 · 벌린 입 · 혀 · 윗니)의 기본 자세 크기가 PSD와 다름: 기본값(입 닫힘)에서 벌린 입을 접어 두기 때문 — 정상.
- 물리 키폼이 한 축이 아님(앞머리 · 뒷머리): 안내.
- CMO3: 앞머리 너머로 비치는 눈썹 · 눈 때문에 그리기 순서 번호를 다시 매김, 아틀라스 페이지를 다시 합치지 않음 — 안내.
- VTube Studio 내보내기: 4축 키폼 격자 14개를 3축으로 근사(그 대상의 한계), 파츠 ID 줄임 2개.

## A4단계 — 검증 (Live2D 공식 Cubism Core, `scripts/live2d_check/`)

Live2D 공식 Cubism Core for Web 5.1.0(`0x05010000`, 최신 moc 버전 5)을 헤드리스 Chromium(SwiftShader WebGL)에서
pixi-live2d-display(cubism4)와 함께 돌린다. moc3(버전 5)를 그대로 읽고, 샷마다 모든 파라미터를 기본값으로 돌린 뒤 확인할
값만 고정하고 물리를 90프레임 돌려 찍는다.

| 확인 | 결과 |
|---|---|
| 불러오기 | moc3 · 텍스처 4장 · physics3 · 모션 · 표정 모두 오류 없이(콘솔 경고는 SwiftShader의 ReadPixels 성능 안내뿐) |
| 기본 자세 | PSD 합성과 같은 그림 |
| 머리 X ±30 · Y ±20 · Z ±30 · 대각 | 뒤에 드러나는 뒷머리가 머리결로 보임(A2 전: 평평한 보라 덩어리 · 리본 모양 · 리본 윤곽 유령선) |
| 눈 | 감기 · 반쯤 · 웃는 눈 · 크게 뜨기 · 시선 4방향 |
| 입 | 0 → 0.3 → 0.6 → 1 열림, 모양 ±1, 모음 A I U E O |
| 몸 | X · Y · Z ±10, 머리와 함께 |
| 모션 | Idle(깜박임 · 호흡) · Nod · Shake · Talk, 머리 좌우 훑기 + 물리 — 미리보기 영상 `output/live2d/Amane_Lua_live2d_preview.mp4`(720×1280, 30fps, 19초) |

## A 결과물 (`output/live2d/`)

| 파일 | 내용 |
|---|---|
| `Amane_Lua_rig.psd` | 리그용 PSD(89레이어, 그룹 없음, A1 · A2 적용) — PSD2Live나 다른 도구로 다시 리깅할 때 |
| `Amane_Lua_rig/Amane_Lua_rig.model3.json` | 모델 진입점(Cubism SDK · VTube Studio · nizima LIVE 등에서 이 파일을 연다) |
| `Amane_Lua_rig/Amane_Lua_rig.moc3` | 런타임 모델(moc 버전 5 = Cubism 5.0) |
| `Amane_Lua_rig/Amane_Lua_rig.4096/texture_00~03.png` | 텍스처 아틀라스 4096×4096 4장 |
| `Amane_Lua_rig/*.physics3.json` · `*.cdi3.json` | 물리 · 표시 이름 |
| `Amane_Lua_rig/*.motion3.json` (5) · `*.exp3.json` (7) | 모션 · 표정 |
| `Amane_Lua_rig/Amane_Lua_rig.vtube.json` · `.icon.png` | VTube Studio 모델 설정(폴더째 VTube Studio의 Live2DModels에 넣는다) |
| `Amane_Lua_rig/Amane_Lua_rig.cmo3` · `.can3` | Cubism Editor 5.0 편집 프로젝트 · 애니메이션 |
| `Amane_Lua_rig/Amane_Lua_rig.psd2live.json` · `*.vtube-studio.report.json` | 레이어 분류 · 디포머 구조 · 경고 / VTS 변환 손실 기록 |
| `Amane_Lua_live2d_preview.mp4` | 공식 Core로 그린 확인 영상 |

다시 만들기: `P2L=<PSD2Live 실행 스크립트> bash scripts/run_live2d.sh` (A1 → A2 → A1 → PSD2Live → VTS 내보내기, CPU 4코어
약 5분). 같은 입력이면 같은 PSD · 같은 moc3가 나온다(두 번 실행해 체크섬 비교).

## A 알려진 한계

- 벌린 입은 원래 단색 3가지 그림이라 입술 윤곽선 없이 평평하다(닫힌 입 선은 원화 그대로).
- 눈을 감으면 눈 위 피부(파츠 PSD의 얼굴 밑칠)에 쌍꺼풀 · 속눈썹 자리의 흐린 자국이 조금 보인다.
- 머리 Z ±30에서 왼쪽(그림 기준) 긴 머리 아래쪽이 꺾이며 결이 조금 늘어난다(도구의 머리 기울기 · 머리카락 꺾임 설정).
- 고개를 크게 돌리면 뒷머리 밑칠의 머리결(A2, 절차적으로 그린 것)이 보인다 — 원화의 머리 그림만큼 섬세하지는 않다.
- 모션 · 표정은 PSD2Live가 만든 기본값이다.

# B. 3D 모델 (AI 형태 + Blender 정리, Baku)

원화 한 장에서 AI(image-to-3D)로 형태를 만들고, Blender(Baku로 조작)에서 다듬고 원화 색을 입히고 휴머노이드 리그를 달아
.blend · 확인 영상 · VRM 1.0으로 내보낸다. 손으로 모델링하지 않는다(해부 형태를 정점 계산으로 만들지 않는다). Blender 안의 직접
정점 편집은 측정한 작은 영역의 보정(볼 패임 평탄화, 정수리 색 보정)과 가중치 계산뿐이다.

| 항목 | 값 |
|---|---|
| 입력 | `output/v4/Amane_Lua_cutout_3120x8160.png` (전신 컷아웃) |
| AI 3D | CharacterGen(SIGGRAPH 2024, Apache-2.0): 한 장 → A-포즈 4방향 그림(SD 2.1 기반 다중 시점 확산) → LRM 메시 |
| 정리 · 리그 | Blender 5.3 + Baku 0.7.4(`ba`, JavaScript로 bpy 조작), CPU Cycles만(GPU 없음) |
| 목표 | 키 1.58 m, 얼굴 -Y(glTF +Z), 캐릭터의 왼쪽 = +X, 70,000면, 텍스처 4096, 본 이름 = VRM 1.0 휴머노이드 이름, 기본 자세 T-포즈 |

## B1단계 — AI 형태 (`scripts/charactergen_cpu.py`)

환경: CharacterGen 클론(github.com/zjp-shadow/CharacterGen), 가중치 huggingface `zjpshadow/CharacterGen`(약 14 GB), SD 2.1은
fp16 부분만(`sd2-community/stable-diffusion-2-1`). 파이썬 가상환경에 diffusers 0.24.0 · huggingface_hub 0.25.2 ·
transformers 4.46.3 · omegaconf · einops · jaxtyping · pytorch_lightning · trimesh · pymeshlab · typeguard 등(torchvision은
CPU판을 의존성 없이). Hunyuan3D 계열은 라이선스가 대한민국을 제외해 쓰지 않는다.

공식 코드는 CUDA 전용(xformers · nvdiffrast · torch.cuda.amp)이다. 모델 · 샘플링 단계는 그대로 두고 CPU에 필요한 것만 바꾼다.

1. **4방향 그림** (`views`): 컷아웃을 알파로 자르고 2:3 틀 · 512×768 · 회색 0.5 배경. bfloat16 + CPU autocast(AMX),
   다중 시점 어텐션은 `scaled_dot_product_attention`으로(4시점 × 6144토큰 점수 행렬을 만들지 않게), 체크포인트는 mmap +
   weights_only. 40스텝 · 시드 2333 — 약 13분. 결과 순서: view0 = 오른쪽(캐릭터의 -X에서), view1 = 뒤, view2 = 왼쪽, view3 = 앞.
2. **메시** (`mesh`): isnetis로 각 그림의 배경을 지우고(alpha 0.2~0.9) 검정에 premultiply, 정사각 패딩 504×504, LRM 입력 순서
   [뒤, 앞, 오른쪽, 왼쪽]. xformers · nvdiffrast는 빈 모듈로 대신하고, 장치 함수는 CPU로, `lrm.ckpt`는 텐서 · 기본 컨테이너만
   허용하는 언피클러로 연다. 등위면 추출의 `all_edges`(7,200만 변 `torch.unique` → 12.7 GB OOM)는 쓰지 않게 막는다.
   정점 색 메시(68,032정점, 136,140면, 17초, 최대 RSS 약 4 GB).

## B2단계 — Blender 정리 (`scripts/blender/amane_build.js`)

1. 불러오기 · 키 1.58 m · 발바닥 z = 0.
2. **얼굴**: AI 메시의 입 자리에 폭 7 cm · 깊이 12 cm 구멍이 있다(얼굴 그림은 평평한 원화에서 오므로 면이 하나여야 한다).
   타원체(중심 (-0.006, -0.066, 1.337), 반지름 5.8 × 5 × 3 cm)로 메우고 3 mm 복셀 리메시 → 스컬프트 smooth 3획 → 9만 면 감면 →
   원래 메시에서 정점 색 옮기기(DataTransfer, POLYINTERP_NEAREST) → 얼굴 타원 영역 Smooth(0.9 × 40) → 왼뺨 패임(0.045, 1.35)을
   주변 얼굴 깊이(y = -0.106)로 꺼낸 뒤 Smooth(0.9 × 30).
3. **좌우 반전**: CharacterGen의 카메라 행렬은 행렬식이 -1이라 메시가 거울상이다(머리 리본이 반대쪽). X를 뒤집고 법선을 바깥으로.
4. **7만 면 + UV**: 감면 후 Smart UV(각도 1.4, 여백 0.0015). 펼치는 동안만 머리(z > 1.255)를 머리 중심 기준 2.5배로 키워
   얼굴 섬을 크게(텍스처 73% 사용).

검증: 같은 OBJ로 다시 돌리면 위치 · UV · 인덱스가 완전히 같은 메시가 나온다.

## B3단계 — 텍스처 (`scripts/amane3d_views.py`, Baku `texture.project`, `scripts/amane3d_texture.py`)

1. **투영 그림**: 4방향 그림을 Real-CUGAN 4배(2048×3072) + isnetis 알파. AI 그림의 단색 배경(회색 · 갈색 · 겨자색)을 가장자리
   픽셀에서 풀어내고(F = (I − (1 − a)·B) / a) 투영용 알파를 6 px 안쪽으로 줄인다 — 아호게 · 리본 끝의 어두운 테두리 원인.
   앞 그림의 머리는 **원화 컷아웃**으로: 머리 영역을 ECC 아핀 정합(상관 0.85)해 타원 페더로 합성 — 얼굴은 원화 그대로.
2. **카메라**: 그림마다 알파 상자를 메시의 투영 상자에 맞춘 정투영 카메라(높이로 축척, glTF Y-up 좌표) `cameras.json`.
3. **투영 · 굽기**: `ba texture.project` 4096(그림이 정면으로 보는 텍셀, 73%). 나머지(겨드랑이 · 머리 안쪽 · 정수리 · 밑창)는
   메시 정점 색을 같은 UV로 굽는다 — 그 전에 정수리 아호게의 어두운 정점 색을 머리색으로 올린다. 위치 맵도 굽는다.
4. **합성**: 투영 위에 정점 색. 위치 맵으로 얼굴 밖 머리 위(z > 1.38)의 어둡고 회색인 투영 텍셀은 정점 색으로, 정수리
   (z > 1.52)는 머리색 쪽으로 올린다.

## B4단계 — 툰 룩 (`scripts/blender/amane_toon.js`)

GPU가 없어 EEVEE의 Shader-to-RGB를 못 쓴다. Cycles에서: 법선 · 빛 방향 내적 → ColorRamp(CONSTANT, 그림자색 연보라) × 텍스처 +
Layer Weight 림 → Emission(텍스처 색이 그대로 나오게), 뷰 변환 Standard. 외곽선은 Solidify 뒤집힌 껍데기(2.5 mm, 법선 반전,
두 번째 재질 = 뒷면만 진보라 Emission, 앞면 투명).

## B5단계 — 리그 (`scripts/blender/amane_rig.js`)

1. **뼈대 22개**: VRM 1.0 휴머노이드 이름(hips · spine · chest · upperChest · neck · head, 좌우 shoulder · upperArm · lowerArm ·
   hand · upperLeg · lowerLeg · foot · toes). 관절 위치는 메시 단면에서 잰다. 모든 뼈의 로컬 Z가 앞(-Y)을 보게 roll을 맞춘다
   (발 · 발가락은 위).
2. **가중치**: 본 히트(자동 가중치)는 이 메시(리메시가 만든 얇은 이중 껍데기)에서 해를 못 찾고 0을 준다. 대신 뼈 선분까지의
   거리로: w = (1 − d/R)² / (d + 0.01)⁴(가장 가까운 뼈가 지배). 문을 둔다 — 팔은 |x| > 0.13 · z > 0.80 · y < 0.05(등 뒤
   긴 머리 제외), 소매는 팔 뼈에서 12 cm까지 따라오게, 몸통 뼈는 머리(z > 1.25/1.33)에 못 닿게, 다리는 z < 0.82. 그 뒤 변 그래프로
   4번 라플라시안 평활, 정규화, 상위 4개. 얼굴 정점 head 0.93.
3. **T-포즈**: 위팔 · 아래팔 · 손을 차례로 +X/−X 방향으로 돌리고(위팔 37.4°) 메시에 변형을 적용한 뒤 그 포즈를 기본 자세로.

## B6단계 — 확인 영상 (`scripts/blender/amane_anim.js`)

24 fps, 276프레임(11.5초): 1~144 턴테이블(카메라 한 바퀴, 대기 동작 — 숨쉬기 · 몸 흔들림 · 고개), 145~276 정면 3/4 근접 —
오른손 흔들기 5번 + 고개 기울이기. 포즈는 뼈 roll과 상관없게 아마추어 좌표의 "이 방향을 가리켜라 / 이 축으로 돌려라"로 적는다.
손 흔들 때 위팔은 수평 위 약 25°까지만 든다(더 들면 소매가 옆머리까지 늘어난다). Cycles CPU 8샘플, 720×1280, 프레임당 약 1초.

## B7단계 — VRM (`scripts/amane3d_vrm.py`, `scripts/vrm_check/`)

1. glTF 내보내기: 아마추어 + 메시, 기본 자세(T-포즈), 스킨 4영향, Principled 재질 + 4096 JPEG 텍스처, 외곽선 모디파이어 · 정점 색
   제외, Y-up(얼굴 +Z).
2. 후처리로 확장 추가: `VRMC_vrm`(메타 · 휴머노이드 22뼈 · 1인칭 · 썸네일), `VRMC_materials_mtoon`(그림자 = 텍스처 × 연보라,
   림, 월드 좌표 외곽선 2.5 mm). 스킨 메시 노드는 장면 루트로.
3. 메타(기본값, `--meta`로 바꿈): 이름 Amane Lua, 작성자 "Amane Lua project", 라이선스 VRM Public License 1.0, 아바타 사용
   작성자만, 개인 비영리, 크레딧 표기 필요, 재배포 · 수정 금지, 폭력 · 성적 · 정치 · 반사회 용도 불가.
4. 검증: Khronos glTF Validator — 오류 0 · 경고 0(정보 3: VRM 확장 2개를 검증기가 모름 등). three.js 0.187 + @pixiv/three-vrm
   3.6.1(VRM 참조 구현)을 헤드리스 Chromium에서: 휴머노이드 22뼈 · MToon + 외곽선, 정규화 뼈로 팔 내리기 · 손 흔들기 · 고개 ·
   다리 들기.

## B 결과물 (`output/3d/`)

| 파일 | 내용 |
|---|---|
| `Amane_Lua.vrm` | VRM 1.0(7.6 MB): VTuber 앱(VSeeFace · Warudo · VNyan 등) · VRChat 변환 · three-vrm |
| `Amane_Lua.blend` | Blender 5.3 장면: 툰 재질 + 외곽선, 아마추어(T-포즈 기본), 확인 애니메이션 · 카메라, 텍스처 포함(pack) |
| `Amane_Lua_rigged.glb` | VRM 확장 없는 리그 glTF(다른 도구용) |
| `Amane_Lua_3d_preview.mp4` | 확인 영상(720×1280, 24 fps, 11.5초) |
| `textures/Amane_Lua_basecolor_4k.png` | 4096 베이스 컬러 |

.blend · .vrm · .glb는 **Git LFS**. 다시 만들기: `CG_PY=<CharacterGen 환경 python> CG=<CharacterGen 클론> bash scripts/run_3d.sh`
(메시가 이미 있으면 1~2 건너뜀. B2~B7 약 6분 + 영상 5분).

## B 알려진 한계

- AI 메시는 한 덩어리다: 머리카락 · 소매 · 뒷자락 · 몸이 붙어 있어 팔을 크게 들면 소매가 옆머리까지 막처럼 늘어나고, 머리카락 ·
  옷자락의 흔들림 뼈(spring bone)가 없다.
- 표정(눈 깜박임 · 입 모양)이 없다 — 얼굴은 원화 그림을 투영한 텍스처라 눈 · 입이 움직이지 않는다(VTuber 앱의 립싱크 · 깜박임
  불가). 원하면 Live2D 쪽 감은 눈 · 벌린 입 그림으로 텍스처 교체 표정을 추가할 수 있다.
- 등 · 옆 · 뒷자락 색은 AI가 그린 다른 방향 그림에서 온다(원화의 정면만 정확). 턱 옆의 작은 구멍 하나는 남아 있다.
- 손가락 뼈가 없다(AI 메시의 손은 장갑 낀 덩어리).
