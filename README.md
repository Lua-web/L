# 아마네 루아 · v4_4x

[![아마네 루아의 Live2D와 Blender 얼굴 회전 비교](output/checks/Amane_Lua.jpg)](output/checks/Amane_Lua_Motion.mp4)

[실제 모델로 렌더링한 6초 비교 영상](output/checks/Amane_Lua_Motion.mp4) · [리본과 눈 감기 수정 전후](output/checks/Amane_Lua_Review.jpg) · [검증 결과 및 재빌드](BUILD_KO.md)

| 용도 | 시작 방법 |
|---|---|
| Live2D 뷰어 | [Amane_Lua 폴더](output/live2d/Amane_Lua) 전체를 받은 뒤 `Amane_Lua.model3.json`을 연다. 컴파일한 `.moc3`, 텍스처 6장, 모션 5개, 표정 7개, 물리 설정이 함께 필요하다. |
| 추적 점검 | [Check.html](output/live2d/Check.html)을 내려받아 PC의 Chrome이나 Edge로 연다. 로컬 API를 켜고 포트 번호를 맞춘 뒤 연결한다. 얼굴 인식 중 회전 3축, 양쪽 눈과 입의 입력 및 모델 출력 변화폭을 확인한다. |
| VTube Studio | 위 폴더 전체를 `Live2DModels` 아래에 넣고 모델을 선택한다. 마우스나 카메라에 맞게 추적을 보정한다. |
| Cubism Editor | [Editor 폴더](output/live2d/Editor) 전체를 받는다. Windows에서는 `assemble.cmd`를 실행하고 다른 환경에서는 해당 폴더에서 `python3 assemble.py`를 실행한다. SHA-256 검증 후 생성되는 `Amane_Lua.cmo3`를 연다. `.can3`는 동작 편집 파일이다. |
| Blender | [3d 폴더](output/3d) 전체를 받아 `textures`를 같은 위치에 둔다. `Amane_Lua.blend`에서 스페이스바로 인사 동작을 재생한다. 재질 미리보기나 렌더 모드를 사용한다. |

GitHub의 **Code → Download ZIP**으로 네 가지 항목을 함께 받을 수 있다. 실행용 모델에는 Git LFS가 필요 없다. 원본 4배 해상도 PSD를 가져올 때는 Git LFS를 사용한다.

## 조작과 확인 범위

- Live2D는 고개를 돌릴 때 턱 아래 목이 얼굴을 따라가고 초커 쪽으로 갈수록 움직임이 줄어든다. 몸통은 고개보다 느리게 움직이도록 추적 범위와 평활도를 따로 설정했다. 리본 옆에 남던 윤곽과 어깨 경계를 정리했고 한쪽 눈만 감아도 해당 눈의 홍채와 흰자가 함께 숨겨진다.
- Blender에서는 전신·얼굴·상반신 카메라를 고를 수 있다. 1프레임은 정면, 25프레임은 눈 감기, 46프레임은 발화, 114프레임은 반대 방향 보기다. 액션을 분리한 뒤 리그의 사용자 정의 속성 `JawOpen`, `Blink_L`, `Blink_R`, `Smile`을 0~1로 조절한다. 시선은 `GazeX`와 `GazeY`로 각각 −1~1에서 따로 조절한다. 양수는 화면 오른쪽과 위쪽이다.
- Live2D는 Cubism Core for Web 5.1에서, Blender는 4.3.2에서 열어 검증했다. Cubism Editor와 VTube Studio의 실시간 카메라 추적은 별도 확인이 필요하다. 편집 파일에서 다시 내보낼 때는 텍스처 아틀라스와 눈·입 기본형을 먼저 확인한다.
- 3D는 저장소의 기존 전신 메시를 바탕으로 정면과 가벼운 회전 위주로 작업했다. 팔과 손목에 움직임이 있으며 개별 손가락 제어나 카메라 실시간 추적 연결은 포함하지 않는다.

## 원화와 작업 기록

| 폴더 | 내용 |
|---|---|
| `source/` | 원본 일러스트(960×1280), 참고 시트 3장, 하반신을 붙인 전신 소스(960×2640, `05_…`), 하반신 의상을 가져온 전신 그림(`06_…`) |
| `prompt/Amane_Lua_PSD_parts_prompt.md` | 하반신 추가 → 배경 분리 → 업스케일 → 파츠 분리 PSD 작업 프롬프트(규격·레이어 목록·검수 기준) |
| `prompt/Amane_Lua_Live2D_prompt.md` | **이전 판 제작 기록** · 파츠 PSD → Live2D 리깅(뒷머리 밑칠, 턱 · 목 · 귀걸이 이음매, PSD2Live 자동 리깅 + 세부값 조정 · 목 기울기 · 턱 벌림 키폼 수정, 공식 Cubism Core 검증) 작업 프롬프트와 실행 기록 |
| `scripts/` | 프롬프트를 실행하는 구현 (`download_models.sh` → `run_all.sh`, Live2D는 `run_live2d.sh` · PSD2Live 드라이버 `psd2live/` · 검증 도구 `live2d_check/`) |
| `output/v4/` | 결과(전신): 파츠 분리 PSD(3120×8160, 87파츠 — 머리카락 21조각, 스커트 7: 앞판·옆자락·속·뒷자락 좌우, 하반신 20: 긴 뒷자락은 좌우 겉감·안감 + 금사슬 둘, 발목 리본·앞코 장식 좌우 + 가터 별 장식은 따로), 업스케일, 컷아웃, 검수 시트. 내용은 프롬프트 문서의 "v4 하반신 추가", 허리 아래(물결치며 흘러내리는 시스루 뒷자락 + 별 장식 금사슬, 발목 커프스·엇갈린 리본·흰 플랫폼 펌프스)를 전신 그림(`source/06`)에서 옮겨 온 내용은 "v4 하반신 의상 수정" |
| `output/v4_4x/` | 같은 결과의 4배 해상도: 파츠 분리 PSD(4160×10880, 그림 3840×10560, 같은 87파츠), 업스케일, 컷아웃, 라벨 맵, 검수 시트. PSD는 약 149MB라 **Git LFS**로 올라가 있다(`git lfs install && git lfs pull`). 만드는 방법은 프롬프트 문서 "7단계"와 "v4 신발 · 머리카락 굵기 · 4배 해상도" |
| `output/v3/` | 상반신 프레임 결과(3120×4080, 65파츠). v4의 윗부분으로 그대로 쓰인다. 이전 판(1차·v2) 대비 수정 내용은 프롬프트 문서의 "v3 변경점" |

## 원화 다시 만들기

```bash
pip install numpy opencv-python-headless pillow onnxruntime scipy scikit-image psd-tools
bash scripts/download_models.sh
bash scripts/run_all.sh      # → output/v4 + output/v4_4x (하반신 생성 단계는 프롬프트 문서 "다시 실행하기" 참고)
```
