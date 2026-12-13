# 아마네 루아 — Live2D 파츠 분리 원화

| 폴더 | 내용 |
|---|---|
| `source/` | 원본 일러스트(960×1280), 참고 시트 3장, 하반신을 붙인 전신 소스(960×2640, `05_…`), 하반신 의상을 가져온 전신 그림(`06_…`) |
| `prompt/Amane_Lua_PSD_parts_prompt.md` | 하반신 추가 → 배경 분리 → 업스케일 → 파츠 분리 PSD 작업 프롬프트(규격·레이어 목록·검수 기준) |
| `scripts/` | 프롬프트를 실행하는 구현 (`download_models.sh` → `run_all.sh`) |
| `output/v4/` | 결과(전신): 파츠 분리 PSD(3120×8160, 87파츠 — 머리카락 21조각, 스커트 7: 앞판·옆자락·속·뒷자락 좌우, 하반신 20: 긴 뒷자락은 좌우 겉감·안감 + 금사슬 둘, 발목 리본·앞코 장식 좌우 + 가터 별 장식은 따로), 업스케일, 컷아웃, 검수 시트. 내용은 프롬프트 문서의 "v4 하반신 추가", 허리 아래(물결치며 흘러내리는 시스루 뒷자락 + 별 장식 금사슬, 발목 커프스·엇갈린 리본·흰 플랫폼 펌프스)를 전신 그림(`source/06`)에서 옮겨 온 내용은 "v4 하반신 의상 수정" |
| `output/v3/` | 상반신 프레임 결과(3120×4080, 65파츠). v4의 윗부분으로 그대로 쓰인다. 이전 판(1차·v2) 대비 수정 내용은 프롬프트 문서의 "v3 변경점" |

다시 만들기:

```bash
pip install numpy opencv-python-headless pillow onnxruntime scipy scikit-image psd-tools
bash scripts/download_models.sh
bash scripts/run_all.sh      # → output/v4 (하반신 생성 단계는 프롬프트 문서 "다시 실행하기" 참고)
```
