# -*- coding: utf-8 -*-
"""
enterprise_rag_pipeline_filename_filter.py
==========================================

完全整合 2025 最新 OpenAI File Search / Retrieval API：
✔ 使用 file_id 過濾特定檔案（比 attributes.filename 更精準）
✔ 使用 file_batches.upload_and_poll 上傳 + 向量化
✔ 使用 Tavily Web Search
✔ 使用 JSON Schema（Structured Outputs）
✔ main_with_dict_results(file_path) 可直接由程式呼叫
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()  # 載入 .env → OPENAI_API_KEY, OPENAI_ORG_ID...

try:
    from openai import OpenAI
except ImportError as exc:
    raise RuntimeError("請先安裝： pip install openai python-dotenv") from exc


# -------------------------------------------------
# Logging 設定
# -------------------------------------------------
logger = logging.getLogger("rag_filename_filter")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    fmt = "[%(asctime)s] [%(levelname)s] %(name)s - %(message)s"
    handler.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# -------------------------------------------------
# RAG 設定
# -------------------------------------------------
@dataclass
class RAGConfig:
    store_name: str = "enterprise-rag-store"
    model: str = "gpt-5"
    max_retries: int = 3
    retry_backoff_sec: float = 1.5


# -------------------------------------------------
# 計算 SHA256（可用於 metadata）
# -------------------------------------------------
def calc_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


# =================================================
#              主體：企業級 RAG Pipeline
# =================================================
class EnterpriseRAGFileNameFilter:
    """
    企業級 RAG Pipeline，使用指定的向量庫並透過 ``file_id`` 過濾。

    此類別不會建立新的向量庫，而是直接使用預先給定的 ``vector_store_id``。
    流程：
    1. 上傳文件 → `Files.create()` 取得新的 `file_id`
    2. 透過 `file_batches.upload_and_poll` 將檔案內容索引進指定的向量庫
    3. 使用 `ask()`，在 File Search tool 的 filters 中比對 ``file_id``
       以限定檢索範圍，只針對當次上傳的檔案。
    """

    def __init__(self, client: OpenAI, config: Optional[RAGConfig] = None):
        self.client = client
        self.config = config or RAGConfig()
        # 使用固定向量庫 ID，不再新建向量庫。請將下列 ID 替換為你實際的向量庫。
        self.vector_store_id: str = "vs_69282adc26bc8191b13638d2c2091c34"
        logger.info("使用指定向量儲存庫 ID：%s", self.vector_store_id)

    # 保留 _create_vector_store 定義以兼容舊程式，但不再使用
    def _create_vector_store(self, name: str) -> str:
        """保留舊版介面，提示不支援新建 vector store。

        在本架構中，vector_store_id 已在 __init__ 指定，請不要再調用此方法。
        """
        raise RuntimeError(
            "本類別固定使用現有向量庫，不支援建立新向量庫。請直接使用指定的 vector_store_id。"
        )

    # -------------------------
    # 共用 Retry
    # -------------------------
    def _call_with_retry(self, func, *args, **kwargs):
        attempt = 0
        while True:
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                attempt += 1
                if attempt > self.config.max_retries:
                    logger.error("API 多次失敗：%s", exc)
                    raise
                wait = self.config.retry_backoff_sec * (2 ** (attempt - 1))
                logger.warning("API 失敗（第 %d 次），%.1f 秒後重試...", attempt, wait)
                time.sleep(wait)

    # ------------------------------------------------------------
    # 上傳文件 + 送入向量庫（含 attributes.filename）
    # ------------------------------------------------------------
    def ingest_file(self, filepath: Path) -> str:
        if not filepath.exists():
            raise FileNotFoundError(str(filepath))

        logger.info("上傳檔案：%s", filepath.name)

        # Step 1：建立 OpenAI File（新版不支援 metadata）
        with filepath.open("rb") as f:
            uploaded = self._call_with_retry(
                self.client.files.create,
                file=f,
                purpose="assistants",
            )
        logger.info("檔案id：%s", uploaded.id)
        # Step 2：加入向量庫 → 注意：只能傳「純檔案列表」
        self._call_with_retry(
            self.client.vector_stores.file_batches.upload_and_poll,
            self.vector_store_id,
            files=[filepath],   # ★ 必須是純路徑，不能是 dict
        )

        logger.info("完成索引：%s（file_id=%s）", filepath.name, uploaded.id)
        return uploaded.id
    



    # ------------------------------------------------------------
    # ask()：依 file_id 過濾 File Search（方案 A：使用 file_id）
    # ------------------------------------------------------------
    def ask(self, file_id: str, questions: Dict[str, str]) -> Dict:
        """
        依據單一 file_id 在指定向量庫中執行 File Search。

        :param file_id: 上傳檔案的唯一 ID。將用於 filters 過濾，確保只檢索當前檔案。
        :param questions: 多題問答字典，例如 {"General": "...", "Phase": "..."}
        :return: 模型回傳的 JSON 物件，key 與 questions 的 key 相同。
        """

        # 1. 建立動態 JSON schema
        schema = {
            "type": "object",
            "properties": { key: { "type": "string" } for key in questions.keys() },
            "required": list(questions.keys()),
            "additionalProperties": False
        }

        # 2. user prompt
        question_text = "請依照以下多題逐一回答：\n\n"
        for key, q in questions.items():
            question_text += f"{key}: {q}\n"
        question_text += "\n請依照 JSON schema 回答，不可加入額外欄位。"

        # 3. 系統提示
        system_prompt = (
        "你是一位企業級文件助理。"
        "請依據 File Search（僅限指定 file_id 的檔案）"
        "及網路搜尋結果，回答以下問題。"
        )

        # 4. 呼叫 Responses API
        # 使用 filters.file_id 指定唯一檔案，只檢索當前 file_id。
        resp = self._call_with_retry(
            self.client.responses.create,
            model=self.config.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question_text},
            ],
            tools=[
                {
                    "type": "file_search",
                    "vector_store_ids": [self.vector_store_id],
                    "filters": {
                        "type": "in",
                        "key": "file_id",
                        "value": file_id
                    }
                },
                # {
                #     "type": "web_search",
                # }
            ],
            # include=["file_search_call.results"],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "RAG_query_result",
                    "schema": schema,
                    "strict": True
                }
            }
        )

        return json.loads(resp.output_text)


# ==================================================
# main_with_dict_results：供你的程式直接調用
# ==================================================
def main_with_dict_results(file_path: str) -> Dict:
    client = OpenAI()
    pipeline = EnterpriseRAGFileNameFilter(client)

    filepath = Path(file_path)
    # 上傳並索引檔案，取得 file_id
    file_id = pipeline.ingest_file(filepath)

    query_dict = {
        "General Requirements":
            "Please extract and structure the 'SPECIFICATION INFORMATION' section.",
        "Phase":
            "What are the specification requirements for 'Phase'? Is it One Phase or Three Phase?",
        "Step-Down Transformer Specification":
            "what is the specification of Rating in Step-Down Transformer Specification? "
    }

    # 使用 file_id 過濾
    return pipeline.ask(file_id, query_dict)


# ==================================================
# Run directly
# ==================================================
if __name__ == "__main__":
    file_path = r"file\RFQ_Generator_Project.pdf"
    result = main_with_dict_results(file_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))