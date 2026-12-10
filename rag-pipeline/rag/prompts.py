"""프롬프트 버전 관리. 버전 이름으로 고르고, 모델 비교에서는 두 모델이 항상 같은 버전을 쓴다.
새 프롬프트(v2 등)는 PROMPTS에 추가하면 설정 파일의 `prompt.version`만 바꿔 갈아 끼울 수 있다."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    system: str
    context_header: str = "지문:"
    question_header: str = "질문:"

    def render_user(self, context: str, question: str) -> str:
        return f"{self.context_header}\n{context}\n\n{self.question_header}\n{question}"

    def messages(self, context: str, question: str) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.render_user(context, question)}]


# D43: 학습(korag/scripts/64)·기본 모델 답변(63)·Colab 노트북과 똑같은 문구. 바꾸면 학습 전후 비교가 깨진다.
V1_SYSTEM = ("주어진 지문에 근거해 질문에 한국어로 간결하게 답하세요. 지문에 없는 내용은 지어내지 말고 '지문에서 확인할 수 없습니다'라고 답하세요. 아래 형식으로 답하세요.\n"
             "[답변]: (답변 내용)\n[출처]: (파일명) (쪽수)쪽\n답할 수 없으면 [출처]: 없음 으로 쓰세요.")

# D66(2026-12-08): v3 입력 형식용 프롬프트. v1은 v1·v2 재현을 위해 그대로 둔다.
V3_SYSTEM = ("주어진 지문에 근거해 질문에 한국어로 답하세요. 질문이 묻는 내용을 빠짐없이, 불필요한 설명 없이 쓰세요. 지문에 답이 있으면 답하고, 지문에 없는 내용은 지어내지 말고 '지문에서 확인할 수 없습니다'라고 답하세요. "
             "수치·계획·전망처럼 문서나 연도에 따라 값이 달라지는 내용은 어느 문서(연도) 기준인지 함께 밝히세요. 설명이나 정의처럼 기준이 필요 없는 내용은 밝히지 않아도 됩니다. 아래 형식으로 답하세요.\n"
             "[답변]: (답변 내용)\n[출처]: (파일명) (쪽수)쪽\n답할 수 없으면 [출처]: 없음 으로 쓰세요.")

PROMPTS: dict[str, PromptTemplate] = {"v1": PromptTemplate(version="v1", system=V1_SYSTEM), "v3": PromptTemplate(version="v3", system=V3_SYSTEM)}


def get_prompt(version: str) -> PromptTemplate:
    if version not in PROMPTS:
        raise ValueError(f"등록되지 않은 프롬프트 버전: {version} (등록됨: {sorted(PROMPTS)})")
    return PROMPTS[version]
