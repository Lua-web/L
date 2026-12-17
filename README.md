# 아마네 루아 — Live2D 파츠 분리 원화

| 폴더 | 내용 |
|---|---|
| `source/` | 원본 일러스트(960×1280), 참고 시트 3장, 하반신을 붙인 전신 소스(960×2640, `05_…`), 하반신 의상을 가져온 전신 그림(`06_…`) |
| `prompt/Amane_Lua_PSD_parts_prompt.md` | 하반신 추가 → 배경 분리 → 업스케일 → 파츠 분리 PSD 작업 프롬프트(규격·레이어 목록·검수 기준) |
| `prompt/Amane_Lua_Live2D_3D_prompt.md` | 파츠 PSD → Live2D 리깅(PSD2Live 자동 리깅, 뒷머리 밑칠, 공식 Cubism Core 검증) · 3D 모델(CharacterGen AI 형태 → Blender/Baku 정리 · 원화 투영 텍스처 · 휴머노이드 리그 · VRM) 작업 프롬프트와 실행 기록 |
| `scripts/` | 프롬프트를 실행하는 구현 (`download_models.sh` → `run_all.sh`, Live2D는 `run_live2d.sh` · 검증 도구 `live2d_check/`, 3D는 `run_3d.sh` · Blender 모듈 `blender/` · VRM 검증 도구 `vrm_check/`) |
| `output/live2d/` | Live2D 모델: `Amane_Lua_rig/Amane_Lua_rig.model3.json`(moc3 · 텍스처 4096×4 · 물리 · 모션 5 · 표정 7 · VTube Studio 설정 · Cubism Editor용 cmo3), 리그용 PSD, 공식 Core로 그린 확인 영상. 리그용 PSD와 cmo3는 **Git LFS** |
| `output/3d/` | 3D 모델: `Amane_Lua.vrm`(VRM 1.0, 휴머노이드 22뼈 · MToon), `Amane_Lua.blend`(툰 재질 · 외곽선 · T-포즈 리그 · 확인 애니메이션), 리그 glTF, 4096 텍스처, 확인 영상. .blend · .vrm · .glb는 **Git LFS** |
| `output/v4/` | 결과(전신): 파츠 분리 PSD(3120×8160, 87파츠 — 머리카락 21조각, 스커트 7: 앞판·옆자락·속·뒷자락 좌우, 하반신 20: 긴 뒷자락은 좌우 겉감·안감 + 금사슬 둘, 발목 리본·앞코 장식 좌우 + 가터 별 장식은 따로), 업스케일, 컷아웃, 검수 시트. 내용은 프롬프트 문서의 "v4 하반신 추가", 허리 아래(물결치며 흘러내리는 시스루 뒷자락 + 별 장식 금사슬, 발목 커프스·엇갈린 리본·흰 플랫폼 펌프스)를 전신 그림(`source/06`)에서 옮겨 온 내용은 "v4 하반신 의상 수정" |
| `output/v4_4x/` | 같은 결과의 4배 해상도: 파츠 분리 PSD(4160×10880, 그림 3840×10560, 같은 87파츠), 업스케일, 컷아웃, 라벨 맵, 검수 시트. PSD는 약 149MB라 **Git LFS**로 올라가 있다(`git lfs install && git lfs pull`). 만드는 방법은 프롬프트 문서 "7단계"와 "v4 신발 · 머리카락 굵기 · 4배 해상도" |
| `output/v3/` | 상반신 프레임 결과(3120×4080, 65파츠). v4의 윗부분으로 그대로 쓰인다. 이전 판(1차·v2) 대비 수정 내용은 프롬프트 문서의 "v3 변경점" |

다시 만들기:

```bash
pip install numpy opencv-python-headless pillow onnxruntime scipy scikit-image psd-tools
bash scripts/download_models.sh
bash scripts/run_all.sh      # → output/v4 + output/v4_4x (하반신 생성 단계는 프롬프트 문서 "다시 실행하기" 참고)
```
