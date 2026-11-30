# POVING — LLM 기반 페르소나 매칭 (프로젝트 코드 발췌)

포스코 AI·빅데이터 아카데미에서 진행한 팀 프로젝트의 일부 실험·구현 코드를 정리한 저장소입니다. **전체 서비스의 완전한 실행본은 아닙니다.** 팀 프로젝트이므로 개인 기여 범위는 별도로 확인해 기술해야 합니다.

## 주요 내용

- **페르소나 매칭 실험:** 정형 조건 필터링과 문장 임베딩의 코사인 유사도 비교 (`notebooks/matching_experiments.ipynb`)
- **EXAONE 기반 대화 분석:** 로컬 GGUF 모델 호출, 질문 구성, JSON 응답 추출·검증 (`src/exaone_rag.py`)
- **RAG 인덱스 구축:** 대화 데이터 청크 분할, SentenceTransformer 임베딩, FAISS 인덱스 저장 (`src/build_rag_index.py`)

## 폴더 구조

```text
notebooks/matching_experiments.ipynb  # 매칭 실험 2개 버전
src/exaone_rag.py                     # EXAONE 기반 분석 함수
src/build_rag_index.py               # RAG 인덱스 생성
requirements.txt
.gitignore
```

## 실행 준비

Python 환경에서 `pip install -r requirements.txt`로 의존성을 설치할 수 있습니다. 일부 패키지는 OS/GPU 환경에 따라 별도 설치가 필요합니다.

- `POVING_DATA_DIR`: 데이터 폴더 경로. 기본값은 저장소 내 `data/`
- `POVING_EXAONE_MODEL`: 로컬 EXAONE GGUF 파일 경로. 기본값은 `models/EXAONE-3.5-7.8B-Instruct-Q6_K.gguf`

`build_rag_index.py`는 `대화.csv` 및 `TL_연애,결혼.zip.part0`를 참조하도록 작성된 원본 코드에 기반합니다. **`.part0`는 분할 압축 파일일 수 있어 정상적인 ZIP으로 열리지 않을 수 있습니다.** 실제 데이터 파일 형식과 사용 권한을 확인하고 경로를 조정해야 실행할 수 있습니다. `exaone_rag.py` 역시 별도 모델 파일이 필요합니다. 노트북은 `BM-K/KoSimCSE-roberta-multitask` 모델을 사용합니다.

## 공개 범위 및 유의사항

모델 가중치, 원본 대화 데이터, 생성된 FAISS 인덱스, 개인 환경 설정은 포함하지 않았습니다. 이 저장소는 **코드 구성 및 실험 방식 소개용**이며, 데이터·모델이 없는 상태에서 전체 동작을 검증하지 않았습니다. 팀 코드 공개 동의와 데이터·모델 라이선스를 확인한 뒤 공개해 주세요.
