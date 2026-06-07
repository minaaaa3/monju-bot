from pydantic import BaseModel, Field
from typing import List

class QAItem(BaseModel):
    question: str = Field(description="ユーザーが検索しそうな具体的で自然な質問文")
    answer: str = Field(description="質問に対する正確で丁寧な回答（です・ます調）。箇条書きを活用する。")
    source_url: str = Field(description="この情報が記載されていたページのURL、またはテキストフラグメント付きURL")
    status: str = Field(default="完了", description="項目のステータス（完了、要確認など）")

class FAQDataset(BaseModel):
    items: List[QAItem]
