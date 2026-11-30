import os
import re
import json
import pickle
import zipfile
import pandas as pd
import numpy as np
import faiss
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


BASE_DIR = os.environ.get("POVING_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))

CSV_PATH = os.path.join(
    BASE_DIR,
   "대화.csv"
)

ZIP_PATH = os.path.join(BASE_DIR, "TL_연애,결혼.zip.part0")

INDEX_DIR = os.path.join(BASE_DIR, "rag_index")
os.makedirs(INDEX_DIR, exist_ok=True)

EMBED_MODEL = "jhgan/ko-sroberta-multitask"


def clean_text(text):
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text, chunk_size=700, overlap=100):
    text = clean_text(text)

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks


# =========================
# 1. ODDATA CSV 로드
# =========================
def load_love_category_csv(path):
    docs = []

    print("[1] 연애 상황 분류표 CSV 로드 중...")

    df = pd.read_csv(path)

    for idx, row in df.iterrows():
        major = clean_text(row.get("대분류", ""))
        middle = clean_text(row.get("중분류", ""))
        minor = clean_text(row.get("소분류", ""))
        detail = clean_text(row.get("세분류(세세한 분류)", ""))
        example = clean_text(row.get("예시 문장", ""))

        text = f"""
        데이터유형: 연애 상황 분류표
        용도: 사용자의 연애 발화를 상황/감정/관계 유형으로 분류하고, 다음 질문 생성에 참고

        대분류: {major}
        중분류: {middle}
        소분류: {minor}
        세분류: {detail}
        예시 문장: {example}
        """

        docs.append({
            "source": "love_category_csv",
            "role": "연애 상황 분류 및 질문 생성 참고",
            "text": clean_text(text)
        })

    print(f"CSV 문서 수: {len(docs)}")
    return docs


# =========================
# 2. Personas_연애_결혼 ZIP 로드
# =========================
def load_persona_zip(zip_path, max_files=400):
    docs = []

    print("[2] 페르소나 연애/결혼 JSON 로드 중...")

    with zipfile.ZipFile(zip_path, "r") as z:
        json_files = [
            name for name in z.namelist()
            if name.endswith(".json") and "Personas_연애_결혼" in name
        ]

        json_files = json_files[:max_files]

        print(f"사용할 JSON 파일 수: {len(json_files)}")

        for name in tqdm(json_files):
            try:
                with z.open(name) as f:
                    data = json.load(f)
            except Exception as e:
                print(f"로드 실패: {name} / {e}")
                continue

            info = data.get("info", {})
            topic = info.get("topic", "")
            category = info.get("category", "")

            # 페르소나 정보
            persona_texts = []
            for p in info.get("personas", []):
                persona_id = p.get("persona_id", "")
                profiles = p.get("persona", [])

                profile_text = []
                for prof in profiles:
                    profile_text.append(prof.get("profile", ""))

                persona_texts.append(
                    f"persona_id={persona_id}: " + " ".join(profile_text)
                )

            # 대화 정보
            dialogue_lines = []
            for u in data.get("utterances", []):
                persona_id = u.get("persona_id", "")
                text = u.get("text", "")
                if text:
                    dialogue_lines.append(f"[persona_id={persona_id}] {text}")

            full_text = f"""
            데이터유형: 페르소나 기반 연애/결혼 대화
            용도: 페르소나 생성, 연애/결혼 가치관, 대화 시뮬레이션 참고

            주제: {topic}
            카테고리: {category}

            페르소나 정보:
            {' '.join(persona_texts)}

            대화:
            {' '.join(dialogue_lines)}
            """

            for chunk in chunk_text(full_text):
                docs.append({
                    "source": "persona_love_json",
                    "role": "페르소나 생성 및 연애/결혼 시뮬레이션 참고",
                    "text": chunk
                })

    print(f"페르소나 chunk 수: {len(docs)}")
    return docs


# =========================
# 3. 전체 RAG 인덱스 생성
# =========================
def build_index():
    all_docs = []

    all_docs.extend(load_love_category_csv(CSV_PATH))
    all_docs.extend(load_persona_zip(ZIP_PATH, max_files=400))

    print(f"\n총 RAG 문서 chunk 수: {len(all_docs)}")

    texts = [doc["text"] for doc in all_docs]

    print("\n임베딩 모델 로드 중...")
    embedder = SentenceTransformer(EMBED_MODEL)

    print("임베딩 생성 중...")
    embeddings = embedder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(INDEX_DIR, "rag.faiss"))

    with open(os.path.join(INDEX_DIR, "docs.pkl"), "wb") as f:
        pickle.dump(all_docs, f)

    print("\nRAG 인덱스 저장 완료!")
    print(f"- {os.path.join(INDEX_DIR, 'rag.faiss')}")
    print(f"- {os.path.join(INDEX_DIR, 'docs.pkl')}")


if __name__ == "__main__":
    build_index()
