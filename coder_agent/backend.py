from abc import ABC, abstractmethod

import dotenv
import google.generativeai as genai
from groq import Groq
from openai import OpenAI

dotenv.load_dotenv(dotenv.find_dotenv())

# 加載 .env 文件中的環境變數
dotenv.load_dotenv(dotenv.find_dotenv())


class Backend(ABC):
    """A backend for a large language model."""

    @abstractmethod
    def chat_completion(self, messages: list[dict[str, str]]) -> str:
        """Send a list of messages to the LLM and return the response."""


class OpenaiBackend(Backend):
    """A backend for OpenAI."""

    client: OpenAI
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1500

    def __init__(self) -> None:
        self.client = OpenAI()
        self.client.api_key = os.environ["OPENAI_API_KEY"]
        self.model = "gpt-4o"

    def chat_completion(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore
            max_tokens=self.max_tokens,  # type: ignore
            temperature=self.temperature,
        )
        answer = response.choices[0].message.content or ""
        return answer.strip()


class GroqBackend(Backend):
    """A backend for Groq."""

    client: Groq
    model: str = "llama3-70b-8192"
    # model: str = "deepseek-r1-distill-llama-70b" 會有think
    temperature: float = 0.0
    max_tokens: int = 1500

    def __init__(self) -> None:
        self.client = Groq()

    def chat_completion(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore
            max_tokens=self.max_tokens,  # type: ignore
            temperature=self.temperature,
        )
        answer = response.choices[0].message.content or ""
        return answer.strip()


import os


class GeminiBackend(Backend):
    """A backend for Gemini."""

    max_tokens: int = 1500
    temperature: float = 0.0

    def __init__(self) -> None:
        try:
            self.genai = genai
            self.genai.configure(api_key=os.environ["GEMINI_API_KEY"])  # type: ignore
            # print(os.environ["GEMINI_API_KEY"])
            self.model = self.genai.GenerativeModel("gemini-2.0-flash")  # type: ignore
            # "gemini-2.5-pro-preview-05-06"
            # "gemini-1.5-pro"
            # "gemini-2.0-flash"
        except Exception as e:
            print(f"Failed to initialize Gemini backend: {e}")
            raise

    def chat_completion(self, messages: list[dict[str, str]]) -> str:
        try:
            prompt = "\n".join([m["content"] for m in messages])
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Gemini API call failed: {e}")
            raise
