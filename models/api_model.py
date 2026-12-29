import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.llms import LLM
from pydantic import PrivateAttr

from langchain_google_genai import ChatGoogleGenerativeAI


class RemoteGemini(LLM):
    _api_key: str = PrivateAttr()
    _model: Any = PrivateAttr(default=None)

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key or api_key == "YOUR_GOOGLE_API_KEY":
            raise ValueError(
                "Set GOOGLE_API_KEY in models/.env before starting with the remote model."
            )
        self._api_key = api_key

    def load(self) -> None:
        if self._model is None:
            self._model = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=self._api_key,
            )

    def unload(self) -> None:
        self._model = None

    @property
    def _llm_type(self) -> str:
        return "remote-gemini"

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        self.load()
        response = self._model.invoke(prompt, stop=stop)
        if not isinstance(response.content, str):
            raise TypeError("Gemini returned a non-text response.")
        return response.content
