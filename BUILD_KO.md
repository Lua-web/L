# 아마네 루아 모델 검증과 재빌드

## 배포본 확인

| 항목 | 확인한 내용 |
|---|---|
| 원화 | `output/v4_4x`의 4160 × 10880 PSD를 사용했다. 87개 파츠 중 입 안을 구강·윗니·혀로 나눠 리그에는 89개 그림이 들어간다. 편집용 PSD는 입 안 3개를 숨기고 고유 이름과 ID를 부여한다. 이전 편집본에서 뒷머리 4장, 몸 1장, 윗속눈썹과 눈썹 좌우 4장을 수정했다. 89개 레이어의 이름, ID, 위치와 표시 상태는 이전과 동일하다. |
| 실행 파일 | Cubism Core for Web 5.1에서 MOC3 버전 5, 파라미터 94개, 그리기 대상 89개, 파트 그룹 8개와 물리 설정을 확인했다. 실행 폴더 24개 파일과 편집용 모델, 텍스처 내장 Blender 모델은 배포용 ZIP에서 다시 읽어 검증한 파일과 바이트 단위로 대조했다. |
| 얼굴과 목 | 목의 X·Y·Z 기준 키폼은 27개다. 중간 자세까지 포함해 X·Z는 −30~30, Y는 −20~20에서 10씩 바꿨다. 245가지 각도에서 각각 입 닫기·입 벌리기·양쪽 눈 감기·좌우 윙크를 검사했다. 기본 자세와 발화 21단계를 더해 총 1,247개 상태다. 정점, UV, 삼각형, 마스크, ID, 불투명도 검사는 [결과](output/checks/poses.json)와 [코드](scripts/live2d_check/poses.js)를 참고한다. |
| 턱 | 정면에서 입을 끝까지 열 때 턱 끝이 23.91px 내려갔다. 회전 전 조합에서는 화면 세로축으로 20.11~23.91px 움직였다. 머리 기울기 입력 ±30에서 실제 회전은 약 ±14.1°이고, 턱 아래의 움직임은 초커에 가까워지면서 줄어든다. |
| 동작 | 다섯 모션과 일곱 표정의 시작 성공을 확인했다. [영상](output/checks/Amane_Lua_Motion.mp4)은 합성한 추적 입력으로 실제 모델을 재생한 6초, 30fps 비교 영상이다. Blender 프로젝트의 원본 동작은 30fps다. |
| Blender | 4.3.2에서 외부 텍스처 버전과 내장 버전을 각각 다시 열었다. 이미지 9장, 뼈 31개, 카메라 3대와 일곱 프레임의 정점을 검사했다. 1~181프레임에서 시선·눈꺼풀 제어를 확인했다. 한 프레임 사이의 머리 회전은 최대 1.091°였고, 1프레임과 181프레임의 뼈 행렬 차이는 0이다. 46프레임의 턱 끝 기준점은 머리 좌표계에서 약 5.2mm 내려갔다. |

## 수정한 동작

[같은 입력으로 비교한 수정 전후](output/checks/Amane_Lua_Review.jpg)에서 위쪽은 머리 X 30, Y 20, Z −30이고 아래쪽은 두 눈의 열림 입력이 각각 0.22인 구간이다.

- 리본과 분리되어 움직이던 뒷머리의 외곽선을 정리하고, 머리와 어깨가 만나는 영역에서 밑칠을 겹쳤다.
- 눈을 감으면 흰자·홍채·반사광의 불투명도가 함께 0이 된다. 윙크에서 반대쪽의 최솟값은 1이다. 윗속눈썹은 남는다.
- 입술 선과 입 안쪽 그림의 전환 범위를 입 벌림 0~0.12로 넓히고 윗니와 혀가 천천히 드러나게 했다.
- Blender에서는 좌우 흰자 영역을 고정하고 홍채와 반사광을 함께 움직인다. 고개 회전은 주기적 3차 에르미트 보간으로 중간 자세를 통과한다.

## 호환성

- PSD2Live 3.15.0으로 편집용 모델과 실행 파일을 각각 내보냈다. [내보내기 경고](output/checks/export-warnings.txt)에는 편집 프로젝트의 아틀라스 미재구성, 일부 입·눈의 기본 모양 차이, 머리 물리의 다축 키폼이 기록돼 있다. 재빌드한 CMO3는 바이트가 달라질 수 있다. 배포본을 분할 후 복원해 원본과 직접 비교했으며 기준 SHA-256은 아래와 같다. 이전 버전의 분할 파일과 섞지 않는다.
- [VTube Studio 내보내기 기록](output/checks/vts-export.json)에는 눈썹·눈·머리카락의 4축 변형을 근사한 항목과 긴 파트 ID를 줄인 기록이 있다. 최초 생성된 매핑은 22개이고 나머지에는 물리와 표정에 쓰이는 파라미터가 포함된다. 배포 프로필은 얼굴·몸의 추적 범위와 평활도를 조정했다. 볼 부풀리기(ParamCheekPuff)는 좌우 회전과 입 열림 9조합에서 메시와 불투명도가 변하지 않아 연결을 해제했다. 자동 호흡을 포함해 21개 매핑을 사용한다.
- 얼굴, 눈, 상체는 원화의 픽셀 밀도를 유지하고 긴 치맛자락 4개의 긴 변만 4064px로 제한했다. 4096px 아틀라스 6장에 배치했다.
- CMO3는 PSD2Live 재읽기까지 확인했다. Cubism Editor에서 직접 열고 재수출하는 과정과 VTube Studio 실시간 카메라 추적은 검증하지 못했다. Windows 명령 파일과 같은 조립 과정을 Python에서 검증했다.
- 3D는 이전 메시의 두상·턱선·가중치를 조정하고 원화에서 얼굴·눈·옷의 UV 텍스처를 준비했다. 턱뼈, 표정용 셰이프 키, 시선 제어, 머리·목·가슴의 시간차, 손목과 머리카락·치맛자락의 보조 동작을 넣었다. 큰 회전에서는 앞쪽에 맞춘 텍스처 측면 경계가 보일 수 있다.

```text
Amane_Lua.moc3  d4cf7e81cf0476edb5bf416798e67073c1916166be26997afbbc9209c8de9951
Amane_Lua.cmo3  3446c3e3aa64863ec8c8bad9251236ea40de7fd9badb4673b8f9067677c742c3
```

## 빌드

Linux 기준으로 저장소 루트에서 실행한다. 배포본을 사용하는 경우에는 빌드가 필요 없다. 새 빌드 경로가 이미 존재하면 `RIG_WORK`를 새 위치로 지정한다.

```bash
git lfs install
git lfs pull --include='output/v4_4x/*.psd'
python3 -m pip install numpy scipy opencv-python-headless pillow psd-tools==1.28.0
npm install --no-save --package-lock=false sharp@0.35.6
```

Live2D 전체 빌드는 JDK 25와 kotlinc 2.4.10을 PATH에 등록하고 [PSD2Live 3.15.0](https://github.com/tsunehimatoi/psd2live) 소스와 같은 버전의 Linux 배포판을 준비한다. `P2L_LIB`는 `psd2live-classpath.jar`가 있는 디렉터리다. 빌드 중 4K 페이지 설정을 적용한 클래스는 작업 폴더에만 생성한다.

```bash
export P2L_SRC=/path/to/psd2live-3.15.0
export P2L_LIB=/path/to/PSD2Live/lib/app
export RIG_WORK=work/rebuild
bash scripts/run_live2d.sh
bash scripts/run_blender.sh
```

- PSD와 Blender만 만들 때는 첫 번째 명령을 `bash scripts/run_live2d.sh planes`로 바꾼다. 이 경우 Java, Kotlin, PSD2Live가 필요 없다. Blender는 PATH에 `blender`를 등록한다.
- Blender 스크립트는 커밋 `f99bc6991b6851318c4dfeb7754650ecd3aea836`의 원래 GLB를 내려받아 SHA-256을 확인한다. 이미 가지고 있다면 `BASE_GLB`에 파일 경로를 지정한다.
- 생성물은 `$RIG_WORK` 아래의 `Amane_Lua_v4_4x_89.psd`, `Amane_Lua/`, `Editor/`, `3d/`에 있다. 중간 파일 `Amane_Lua.psd`는 리깅 입력으로만 사용한다.
- 배포된 Blender를 다시 검사하려면 `blender -b output/3d/Amane_Lua.blend --python-exit-code 1 -P scripts/blender/check.py`를 실행한다. 텍스처 내장 사본이 필요하면 끝에 `-- pack work/Amane_Lua_Packed.blend`를 붙인다.
- [Cubism Core 검증 방법](scripts/live2d_check/README.md)은 별도로 정리했다.
