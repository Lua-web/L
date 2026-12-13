# 아마네 루아 — Live2D 파츠 분리 원화

| 폴더 | 내용 |
|---|---|
| `source/` | 원본 일러스트(960×1280), 참고 시트 3장, 하반신을 그려 넣은 전신 소스(960×2280, `05_…`) |
| `prompt/Amane_Lua_PSD_parts_prompt.md` | 하반신 추가 → 배경 분리 → 업스케일 → 파츠 분리 PSD 작업 프롬프트(규격·레이어 목록·검수 기준) |
| `scripts/` | 프롬프트를 실행하는 구현 (`download_models.sh` → `run_all.sh`) |
| `output/v4/` | 결과(전신): 파츠 분리 PSD(3120×7080, 72파츠 — 머리카락 21조각, 하반신 10), 업스케일, 컷아웃, 검수 시트. 내용은 프롬프트 문서의 "v4 하반신 추가", 뒷자락(층층이 떨어지는 뾰족한 밑단의 시스루 겹 + 별 장식 금사슬)·구두(흰 플랫폼 힐 + 큰 리본)를 참고 시트에 맞게 다시 그린 내용은 "v4 하반신 의상 수정" |
| `output/v3/` | 상반신 프레임 결과(3120×4080, 65파츠). v4의 윗부분으로 그대로 쓰인다. 이전 판(1차·v2) 대비 수정 내용은 프롬프트 문서의 "v3 변경점" |

다시 만들기:

```bash
pip install numpy opencv-python-headless pillow onnxruntime scipy scikit-image psd-tools
bash scripts/download_models.sh
bash scripts/run_all.sh      # → output/v4 (하반신 생성 단계는 프롬프트 문서 "다시 실행하기" 참고)
```
