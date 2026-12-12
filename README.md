# 아마네 루아 — Live2D 파츠 분리 원화

| 폴더 | 내용 |
|---|---|
| `source/` | 원본 일러스트(960×1280)와 참고 시트 3장 |
| `prompt/Amane_Lua_PSD_parts_prompt.md` | 배경 분리 → 업스케일 → 파츠 분리 PSD 작업 프롬프트(규격·레이어 목록·검수 기준) |
| `scripts/` | 프롬프트를 실행하는 구현 (`download_models.sh` → `run_all.sh`) |
| `output/v2/` | 프롬프트대로 실행한 결과: 파츠 분리 PSD(3120×4080, 55파츠), 업스케일, 컷아웃, 검수 시트 |
| `output/` (v2 밖) | 이전 버전 결과(1차 작업, 39레이어) — 참고용으로 남겨 둠 |

다시 만들기:

```bash
pip install numpy opencv-python-headless pillow onnxruntime scipy psd-tools
bash scripts/download_models.sh
bash scripts/run_all.sh
```
