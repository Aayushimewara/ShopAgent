"""A scripted chat model so the real LangGraph agent loop + tools can run offline in tests."""
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedModel(BaseChatModel):
    """Returns the queued AIMessages one per model call. Records the system prompts it saw."""
    script: list = []
    seen_system_prompts: list = []
    _i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        sys_msgs = [m.content for m in messages if getattr(m, "type", "") == "system"]
        self.seen_system_prompts.append("\n".join(map(str, sys_msgs)))
        msg = self.script[self._i]
        self._i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name: str, args: dict, id_: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id_}])


def say(text: str) -> AIMessage:
    return AIMessage(content=text)
