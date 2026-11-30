import os
import json
import re
import numpy as np
from llama_cpp import Llama

# =========================
# 0. 경로 설정
# =========================
BASE_DIR   = os.environ.get("POVING_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
MODEL_PATH = os.environ.get("POVING_EXAONE_MODEL", os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "EXAONE-3.5-7.8B-Instruct-Q6_K.gguf"))

# =========================
# 1. 질문 리스트 (RAG용)
# =========================
QUESTION_DB = {
    "데이트_경제관": [
        "일주일에 데이트는 몇 번 정도 만나는 게 가장 적당하다고 생각해?",
        "평일에 퇴근하고 잠깐이라도 짬 내서 얼굴 보는 게 좋아, 아니면 평일엔 각자 쉬고 주말에 길게 만나는 게 좋아?",
        "데이트할 때 트렌디한 핫플을 찾는 활동적인 편이야, 조용하고 편안한 공간에서 정적으로 노는 편이야?",
        "예고 없이 갑자기 찾아오거나 서프라이즈 이벤트를 해주는 걸 좋아하는 편이야?",
        "빼빼로데이나 로즈데이 같은 사소한 기념일들도 섬세하게 다 챙기는 걸 선호해?",
        "핫한 맛집이나 카페에 웨이팅이 길다면, 끝까지 기다리는 편이야 아니면 바로 다른 곳으로 가는 편이야?",
        "데이트 비용은 어떻게 정산하는 게 가장 합리적이라고 생각해?",
        "돈을 쓸 때 미래를 위한 저축이 우선이야, 현재의 행복을 위한 소비가 우선이야?",
        "1주년이나 생일 같은 특별한 기념일에 투입하는 비용은 어느 정도가 적정선이라고 생각해?",
        "\"주 1~2회 만나서 풀코스로 찐하게 데이트하기\" vs \"주 4~5회 퇴근 후 1시간이라도 잠깐 얼굴 보기\", 어떤 만남이 더 애틋해?",
        "팝업 스토어나 놀이공원처럼 사람 많고 텐션 높은 곳이 좋아, 아니면 외곽의 한적하고 조용한 대형 카페가 좋아?",
    ],
    "소통_갈등_가치관": [
        "연인에게 불만이나 서운한 게 생기면 직설적으로 말하는 편이야, 우회적으로 티를 내는 편이야?",
        "다퉜을 때 즉각적인 대화로 당장 해결해야 해, 아니면 감정을 정리할 혼자만의 시간이 필요해?",
        "밈이나 드립을 찰지게 주고받는 티키타카가 잘 맞는 게 좋아, 아니면 가치관이나 미래에 대해 딥한 대화가 통하는 게 좋아?",
        "삶에서 일, 사랑, 개인의 시간 중 가장 에너지를 집중하는 1순위는 뭐야?",
        "연인이 어떤 행동을 해줄 때 가장 사랑받는다고 느껴? (예: 신체 접촉, 인정의 말, 시간 공유 등)",
        "상대방을 충분히 다 알아간 다음에 사귀는 신중파야, 아니면 호감이 생기면 일단 직진해서 사귀면서 맞춰가는 금사빠에 가까워?",
        "관계 유지를 위해 다툼을 피하려 하는 하얀 거짓말을 하는 것에 대해 어떻게 생각해?",
        "썸에서 연인으로 발전하거나 스킨십 진도가 나가는 것에 있어서 본인만의 적절한 속도가 있어?",
        "싸우고 나서 화해할 때, 논리적으로 잘잘못을 짚고 넘어가는 게 중요해, 아니면 감정적으로 먼저 공감하고 다독여주는 게 우선이야?",
        "연인이 이성 친구와 단둘이 밥 먹고 카페 가는 거, 쿨하게 신경 안 쓰고 허용할 수 있어?",
        "결혼이나 미래에 대해 연인이랑 진지하게 대화 나눠본 적 있어? 어떻게 생각해?",
    ],
    "생활습관_취향": [
        "평소에 방이나 개인 공간을 얼마나 자주, 깔끔하게 정리하는 편이야?",
        "설거지나 빨래 같은 집안일은 그때그때 바로 치우는 편이야? 아니면 한 번에 몰아서 하는 편이야?",
        "평소 술이나 담배는 어느 정도 해? 연인의 음주나 흡연에 대해서는 어떻게 생각해?",
        "보통 언제 자고 언제 일어나? 아침형 인간에 가까워, 아니면 야행성에 가까워?",
        "주말에 쉴 때, 온전히 혼자만의 시간을 가지는 게 좋아, 아니면 연인과 같이 취미를 공유하는 게 좋아?",
        "영화, 음악, 운동, 게임 등 쉴 때 주로 어떤 여가 활동을 즐겨?",
        "여행 갈 때, 꼼꼼하게 계획을 짜는 관광형이야, 발길 닿는 대로 움직이는 휴양형이야?",
        "연인이 입었을 때 가장 선호하는 패션 스타일이나 향기 취향이 있어?",
        "데이트할 때 분위기 좋은 파스타 집을 주로 찾아, 아니면 맛만 있으면 허름하고 시끌벅적한 노포도 완전 콜이야?",
        "\"주말엔 역시 넷플릭스 정주행하며 방콕\" vs \"새로운 원데이 클래스나 팝업스토어 도장 깨기\", 어떤 주말이 더 좋아?",
        "아무것도 안 하고 멍때리는게 진짜 쉬는거라고 생각해, 아니면 사람들을 만나고 밖에서 에너지를 써야 스트레스 풀려?",
    ],
    "사회적_관계": [
        "연인의 남사친/여사친 문제! 단둘이 밥 먹기나 술 마시기 등 어디까지 허용 가능하다고 생각해?",
        "인스타 같은 SNS에 커플 사진을 올리거나 대외적으로 연애를 공개하는 걸 좋아하는 편이야?",
        "내 연인의 친한 친구들이나 지인들 모임에 같이 나가서 어울리는 거, 부담 없이 즐길 수 있는 편이야?",
        "연애하면 카톡 프사나 인스타 스토리에 커플 티를 팍팍 내는 편이야, 아니면 굳이 티 안 내고 비밀스럽게 만나는 게 편해?",
        "내 연인이 내 친구들과 다 같이 어울려 노는 인싸 스타일이 좋아, 우리 둘만 조용히 만나는 아싸 스타일이 좋아?",
        "\"내 친구들 모임에 연인 데려가서 다 같이 놀기\" vs \"무조건 우리 둘이서만 오붓하게 데이트하기\", 어떤 만남이 더 편해?",
    ],
    "연락_공유_디지털": [
        "일상적인 연락 빈도나 주기는 어느 정도가 적당해? 카톡과 전화 중 어떤 걸 더 선호해?",
        "아침에 일어나서부터 자기 전까지 소소한 일상을 계속 카톡으로 말해주는 게 좋아, 아니면 굵직한 일만 연락하는 게 편해?",
        "연인이 바쁘거나 놀러 갔을 때, 연락 두절이 최대 몇 시간까지 수용 가능해?",
        "어디 갈 때 묻기 전에 자발적으로 공유해 주는 게 좋아, 질문할 때만 대답해 줘도 괜찮아?",
        "연인 사이에 휴대폰 비밀번호를 서로 오픈하는 건 신뢰의 상징이라고 생각해, 아니면 넘지 말아야 할 프라이버시 선이라고 생각해?",
        "\"하루 종일 틈틈이 이어지는 카톡 티키타카\" vs \"자기 전 하루 일과를 나누는 1시간 전화 통화\", 더 선호하는 연락 방식은?",
        "연인이 게임을 하거나 자기만의 취미에 빠져 있을 때, 3~4시간 정도는 톡 확인을 안 해도 기다려줄 수 있어?",
    ],
}

CATEGORY_KEYWORDS = {
    "데이트_경제관":    ["데이트", "만남", "빈도", "장소", "서프라이즈", "이벤트", "웨이팅", "비용", "저축", "소비", "기념일", "핫플", "활동"],
    "소통_갈등_가치관": ["서운", "갈등", "대화", "우선순위", "사랑", "결혼", "미래", "썸", "스킨십", "질투", "거짓말", "싸우", "화해", "티키타카"],
    "생활습관_취향":   ["청결", "정리", "술", "담배", "루틴", "기상", "취미", "여행", "패션", "향수", "음식", "휴식", "넷플릭스", "운동"],
    "사회적_관계":     ["남사친", "여사친", "SNS", "인스타", "친구", "모임", "외향", "내향", "경계"],
    "연락_공유_디지털": ["연락", "카톡", "전화", "통화", "폰", "프라이버시", "비밀번호", "공유", "잠수"],
}

def get_rag_questions(target_cat, used_questions, n=3):
    """타깃 카테고리에서 미사용 질문 n개 랜덤 반환"""
    import random
    pool      = QUESTION_DB.get(target_cat, [])
    available = [q for q in pool if q not in used_questions]
    return random.sample(available, min(n, len(available)))
# =========================
# 감성 대화 예시 (자연스러운 말투 참고용)
# =========================
DIALOGUE_EXAMPLES = [
    {"Q": "데이트 스타일이 어때?", "A": "활동적인 걸 좋아해서 주로 밖에서 뭔가 하는 걸 즐겨!", "followup": "오 그렇구나~ 그럼 주로 어떤 활동 즐겨? 스포츠나 야외활동 같은 거?"},
    {"Q": "연락은 자주 하는 편이야?", "A": "바쁠 때는 좀 뜸한 편이야", "followup": "아 그렇구나, 바쁠 때 연락이 좀 뜸해지면 상대방이 섭섭할 수도 있잖아~ 몇 시간 정도 연락 없어도 괜찮아?"},
    {"Q": "기념일 챙기는 거 좋아해?", "A": "큰 날만 챙기는 편이야", "followup": "그렇구나! 그러면 생일이나 1주년 같은 날엔 어느 정도 비용 써도 괜찮다고 생각해?"},
    {"Q": "갈등 생기면 어떻게 해결해?", "A": "그냥 시간이 지나면 풀리더라", "followup": "맞아 시간이 약이기도 하지~ 근데 상대방이 서운한 게 있을 때 바로 말해주는 편이야, 아니면 좀 참다가 얘기하는 편이야?"},
    {"Q": "SNS에 커플 사진 올리는 거 어때?", "A": "별로 올리고 싶지 않아", "followup": "그렇구나~ 그러면 연인이랑 사귄다는 걸 친구들한테는 공개하는 편이야, 아니면 조용히 만나는 스타일이야?"},
]

def get_rag_dialogues(n=1):
    """감성 대화 예시 n개 랜덤 반환"""
    import random
    return random.sample(DIALOGUE_EXAMPLES, min(n, len(DIALOGUE_EXAMPLES)))



# =========================
# 2. 모델 싱글톤 로드
# =========================
_llm = None

def get_llm():
    global _llm
    if _llm is None:
        print("[EXAONE] 모델 로드 중...")
        _llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=4096,
            n_gpu_layers=-1,
            n_batch=512,
            n_threads=8,
            f16_kv=True,
            verbose=False
        )
        print("[EXAONE] 모델 로드 완료")
    return _llm

# =========================
# 3. JSON 추출 함수
# =========================
def extract_json_from_text(text):
    text = text.strip()
    text = re.sub(r"```json", "", text)
    text = re.sub(r"```", "", text)
    start = text.find("{")
    if start == -1:
        return text
    depth, end = 0, -1
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end != -1:
        return text[start:end+1]
    fragment   = text[start:]
    open_count = fragment.count("{") - fragment.count("}")
    if open_count > 0:
        repaired = fragment + "}" * open_count
        try:
            json.loads(repaired)
            return repaired
        except Exception:
            pass
    return fragment

# =========================
# 4. EXAONE 호출 함수
# =========================
def exaone_call(prompt, max_tokens=512):
    llm = get_llm()
    response = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "너는 친근한 연애 상담사야. 반드시 JSON만 출력해. "
                    "친구한테 말하듯 편하고 자연스러운 말투로 질문해. "
                    "딱딱하거나 격식체 절대 금지. 스키마에 없는 key 만들지 마."
                )
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=max_tokens
    )
    raw      = response["choices"][0]["message"]["content"]
    json_str = extract_json_from_text(raw)
    return json_str, raw

# =========================
# 5. 축별 관련 함수 (기존 호환)
# =========================
AXIS_PROMPTS = {
    "데이트_경제관": {
        "keys": ["데이트 빈도", "장소 선호도", "서프라이즈 여부", "활동성 정도",
                 "사소한 이벤트 선호도", "웨이팅 호불호", "데이트 비용 분담", "저축/소비 성향", "기념일 지출 기준"],
        "instruction": "데이트 빈도, 장소, 서프라이즈, 비용 분담, 기념일 관련 답변에 집중해서 요약해라."
    },
    "소통_갈등_가치관": {
        "keys": ["서운함 표현 방식", "갈등 해결 방식", "대화 스타일", "삶의 우선순위",
                 "사랑 확인 방식", "결혼/미래관", "썸 기간 선호도", "스킨십 속도 선호도",
                 "질투에 대한 가치관", "내가 좋아하는 사람 vs 나를 좋아해주는 사람 선호", "하얀 거짓말 허용 여부"],
        "instruction": "서운함, 갈등, 우선순위, 썸/스킨십 속도, 질투, 사랑 확인 방식 관련 답변에 집중해서 요약해라."
    },
    "생활습관_취향": {
        "keys": ["청결도", "음주/흡연 빈도", "생활 루틴", "휴식의 정의",
                 "취미 활동", "여행지 스타일", "패션 스타일", "선호 향", "음식 스타일"],
        "instruction": "청결, 음주, 취미, 여행, 패션, 향, 음식 관련 답변에 집중해서 요약해라."
    },
    "사회적_관계": {
        "keys": ["남사친/여사친 기준", "SNS 공개 여부", "연인의 외향성/내향성 선호", "사회적 관계에서의 경계 기준"],
        "instruction": "이성친구, SNS 공개, 연인의 사회적 관계 경계 관련 답변에 집중해서 요약해라."
    },
    "연락_공유_디지털": {
        "keys": ["연락 빈도", "몇 시간 동안 연락이 없어도 괜찮은지", "통화/카톡 선호",
                 "물어보지 않은 정보도 미리 말하는 스타일인지", "연인의 폰 사용/프라이버시에 대한 기준"],
        "instruction": "연락 빈도, 통화/카톡 선호, 일상 공유 스타일, 프라이버시 관련 답변에 집중해서 요약해라."
    },
}

def load_qa_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    qa_text = ""
    if isinstance(data, list):
        for i, item in enumerate(data, 1):
            qa_text += f"[항목 {i}]\nQ: {item.get('question','')}\nA: {item.get('answer','')}\n\n"
    elif isinstance(data, dict):
        for i, item in enumerate(data.values(), 1):
            if isinstance(item, dict):
                qa_text += f"[항목 {i}]\nQ: {item.get('question','')}\nA: {item.get('answer','')}\n\n"
            else:
                qa_text += f"[항목 {i}]\n{item}\n\n"
    else:
        qa_text = str(data)
    return data, qa_text

def build_axis_prompt(axis_name, keys, instruction, qa_text):
    keys_str = ",\n".join([f'  "{key}": "한 문장 요약, 없으면 정보 부족"' for key in keys])
    return f"""
너는 한국어로만 답변하는 연애 성향 분석 AI다.
아래 Q&A를 읽고 [{axis_name}] 항목만 JSON으로 요약해라.
규칙: JSON만 출력. Q&A에 없는 내용 지어내지 말 것. 모르면 "정보 부족".
{instruction}
[Q&A]
{qa_text}
반드시 아래 JSON 형식 그대로 출력:
{{
{keys_str}
}}
"""

def parse_axis_output(json_str, raw, keys):
    try:
        parsed  = json.loads(json_str)
        cleaned = {}
        for key in keys:
            value = parsed.get(key, "정보 부족")
            if isinstance(value, (dict, list)) or value is None or str(value).strip() == "":
                value = "정보 부족"
            cleaned[key] = str(value).strip()
        return cleaned, True
    except Exception as e:
        print(f"⚠️ JSON 파싱 실패: {e}")
        print(raw[:500])
        return {key: "정보 부족" for key in keys}, False
