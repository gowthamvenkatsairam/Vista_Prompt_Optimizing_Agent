import asyncio
import json

import litellm
from pydantic import BaseModel, create_model
from typing import Any, Dict

from vista.core.signature import Signature

# Standard JSON mode — works on all providers (Groq, OpenRouter, OpenAI, etc.)
# Unlike passing a Pydantic model as response_format, this does NOT get
# translated into tool/function calls by litellm.
JSON_MODE = {"type": "json_object"}


class LLMClient:
    """Wrapper around litellm for structured completions."""

    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_base: str = None,
        max_concurrent: int = 2,
        requests_per_minute: int | None = None,
        json_mode: bool = True,
    ):
        self.model_name = model_name
        self.api_base = api_base
        self._json_mode = json_mode
        self._semaphore: asyncio.Semaphore | None = None
        self._max_concurrent = max_concurrent
        self._rate_lock: asyncio.Lock | None = None
        self._min_interval: float | None = (
            60.0 / requests_per_minute if requests_per_minute else None
        )
        self._last_call_time: float = 0.0

    @staticmethod
    def _strip_code_fences(text: str | None) -> str | None:
        """Removes markdown code fences (```json ... ``` or ``` ... ```) that OSS
        models often wrap around their JSON output."""
        if not text:
            return text
        stripped = text.strip()
        if stripped.startswith("```"):
            # Drop the opening fence line and the closing fence
            lines = stripped.splitlines()
            end = len(lines) - 1
            while end > 0 and lines[end].strip() == "```":
                end -= 1
            stripped = "\n".join(lines[1 : end + 1]).strip()
        return stripped

    async def _call_llm(self, messages: list) -> str:
        """
        Core LLM call with unified error handling.
        Uses JSON mode for structured output — avoids litellm converting
        Pydantic models into tool calls on providers that don't support
        native JSON schema response_format (e.g., Groq).
        """
        completion_kwargs = {
            "model": self.model_name,
            "messages": messages,
        }
        if self._json_mode:
            completion_kwargs["response_format"] = JSON_MODE
        if self.api_base:
            completion_kwargs["api_base"] = self.api_base

        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        if self._rate_lock is None:
            self._rate_lock = asyncio.Lock()

        if self._min_interval is not None:
            async with self._rate_lock:
                now = asyncio.get_event_loop().time()
                wait = self._min_interval - (now - self._last_call_time)
                if wait > 0:
                    await asyncio.sleep(wait)
                self._last_call_time = asyncio.get_event_loop().time()

        try:
            async with self._semaphore:
                response = await litellm.acompletion(**completion_kwargs)
            content = response.choices[0].message.content
            # Some models return None content and route output through tool_calls instead.
            # Try to extract JSON from tool_calls arguments as a fallback.
            if content is None:
                tool_calls = getattr(response.choices[0].message, "tool_calls", None)
                if tool_calls:
                    content = tool_calls[0].function.arguments
            return self._strip_code_fences(content)
        except Exception as e:
            # Some providers return the generated text inside the error on schema violations
            error_str = str(e)
            if "failed_generation" not in error_str:
                raise
            try:
                err_json = json.loads(error_str[error_str.find("{"):])
                raw = err_json.get("error", {}).get("failed_generation")
                if not raw:
                    raise e
                return raw
            except (json.JSONDecodeError, KeyError):
                raise e

    def _inject_schema(
        self, messages: list, response_model: type[BaseModel]
    ) -> list:
        """Injects the JSON schema into the first system message so the LLM
        knows the exact output structure without relying on tool calls."""
        schema_str = json.dumps(response_model.model_json_schema(), indent=2)
        schema_instruction = (
            f"\n\nYou MUST respond with valid JSON matching this schema:\n"
            f"```json\n{schema_str}\n```"
        )

        # Append to existing system message or prepend a new one
        messages = [m.copy() for m in messages]
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] += schema_instruction
        else:
            messages.insert(0, {"role": "system", "content": schema_instruction})
        return messages

    async def predict(
        self, signature: Signature, inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Runs the LLM based on the signature and parses structured output."""
        sys_prompt = signature.instructions or "You are a helpful AI assistant."
        sys_prompt += "\n\nGiven the following inputs, generate the requested outputs."

        user_content = ""
        for field in signature.inputs:
            val = inputs.get(field.name, "")
            user_content += f"--- {field.name.upper()} ---\n{val}\n\n"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]

        # Build a Pydantic model for the schema, but inject it into the
        # prompt instead of passing it as response_format
        output_fields = {f.name: (f.type_, ...) for f in signature.outputs}
        OutputModel = create_model("OutputModel", **output_fields)
        messages = self._inject_schema(messages, OutputModel)

        raw_output = await self._call_llm(messages)

        if raw_output is None:
            return {signature.outputs[0].name: ""}
        try:
            return json.loads(raw_output)
        except json.JSONDecodeError:
            return {signature.outputs[0].name: raw_output}

    async def generate_structured(
        self, messages: list, response_model: type[BaseModel]
    ) -> BaseModel:
        """Generates a direct Pydantic model response (used by agents)."""
        messages = self._inject_schema(messages, response_model)
        raw = await self._call_llm(messages)

        if raw is None:
            raise ValueError("LLM returned empty response content")
        try:
            return response_model.model_validate_json(raw)
        except Exception as first_err:
            # Model returned plain text instead of JSON (common with OSS models when
            # the user message instruction conflicts with the schema injection).
            # For single-field models, try using the raw text directly as the field value.
            fields = list(response_model.model_fields.keys())
            if len(fields) == 1:
                try:
                    return response_model(**{fields[0]: raw.strip()})
                except Exception:
                    pass
            raise first_err
