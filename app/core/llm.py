import http.client
import json
import socket
import urllib.error
import urllib.request
from collections.abc import Iterator


class LLMError(RuntimeError):
    def __init__(self, message: str, code: str = "llm_error") -> None:
        super().__init__(message)
        self.code = code


class OllamaBackend:
    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        num_ctx: int = 4096,
        temperature: float = 0.0,
        timeout: float = 300.0,
        max_output_tokens: int = 512,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens

    def _request(self, messages: list[dict], stream: bool):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_output_tokens,
            },
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=self.timeout)

    def _translate(self, exc: BaseException) -> LLMError:
        if isinstance(exc, urllib.error.HTTPError):
            if exc.code == 404:
                return LLMError(
                    f"模型不存在: {self.model}，请先执行 ollama pull {self.model}",
                    "model_missing",
                )
            return LLMError(f"Ollama 返回 HTTP {exc.code}", "http_error")
        reason = getattr(exc, "reason", None)
        if isinstance(exc, (TimeoutError, socket.timeout)) or isinstance(
            reason, (TimeoutError, socket.timeout)
        ):
            return LLMError("Ollama 请求超时", "timeout")
        return LLMError(f"Ollama 未启动或不可达: {exc}", "ollama_unavailable")

    def chat(self, messages: list[dict], stream: bool = False) -> str | Iterator[str]:
        if stream:
            return self.stream(messages)
        try:
            with self._request(messages, False) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            OSError,
            http.client.HTTPException,
        ) as exc:
            raise self._translate(exc) from exc
        return str((data.get("message") or {}).get("content", ""))

    def stream(self, messages: list[dict]) -> Iterator[str]:
        try:
            response = self._request(messages, True)
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            OSError,
        ) as exc:
            raise self._translate(exc) from exc
        with response:
            try:
                for raw in response:
                    line = raw.decode("utf-8").strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = (data.get("message") or {}).get("content") or ""
                    if piece:
                        yield piece
                    if data.get("done"):
                        break
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                OSError,
                http.client.HTTPException,
            ) as exc:
                raise self._translate(exc) from exc


def _translate_cloud(exc: BaseException) -> LLMError:
    try:
        import openai
    except ImportError:
        return LLMError(f"云端调用失败（openai 未安装）: {exc}", "cloud_error")
    # 顺序要紧：APITimeoutError 是 APIConnectionError 的子类，必须先判超时
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return LLMError("云端 API Key 无效或无权限，请检查 KB_CLOUD_API_KEY", "cloud_auth")
    if isinstance(exc, openai.RateLimitError):
        return LLMError("云端 API 触发限流，请稍后重试或降低请求频率", "cloud_rate_limit")
    if isinstance(exc, openai.APITimeoutError):
        return LLMError("云端 API 请求超时，请检查网络或代理设置", "cloud_timeout")
    if isinstance(exc, openai.APIConnectionError):
        return LLMError("无法连接云端 API，请检查网络、代理与 KB_CLOUD_BASE_URL", "cloud_unreachable")
    status = getattr(exc, "status_code", None)
    if status:
        return LLMError(f"云端 API 返回 HTTP {status}", "cloud_error")
    return LLMError(f"云端 API 调用失败: {exc}", "cloud_error")


class CloudBackend:
    name = "cloud"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        timeout: float = 300.0,
        max_output_tokens: int = 512,
    ) -> None:
        if not api_key:
            raise LLMError("云端 API 未启用或缺少 API Key", "cloud_not_configured")
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens

    def _client(self):
        from openai import OpenAI

        return OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

    def chat(self, messages: list[dict], stream: bool = False) -> str | Iterator[str]:
        if stream:
            return self.stream(messages)
        try:
            client = self._client()
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_output_tokens,
            )
            return response.choices[0].message.content or ""
        except LLMError:
            raise
        except Exception as exc:
            raise _translate_cloud(exc) from exc

    def stream(self, messages: list[dict]) -> Iterator[str]:
        try:
            client = self._client()
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                stream=True,
                max_tokens=self.max_output_tokens,
            )
            for event in response:
                piece = event.choices[0].delta.content or ""
                if piece:
                    yield piece
        except LLMError:
            raise
        except Exception as exc:
            raise _translate_cloud(exc) from exc


def list_models(base_url: str, timeout: float = 2.0) -> list[str]:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return [str(item.get("name", "")) for item in data.get("models", [])]


def build_backend(settings) -> OllamaBackend | CloudBackend:
    if settings.llm_backend == "ollama":
        return OllamaBackend(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            num_ctx=settings.num_ctx,
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
        )
    if settings.llm_backend == "cloud":
        return CloudBackend(
            api_key=settings.cloud_api_key,
            base_url=settings.cloud_base_url,
            model=settings.cloud_model,
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
        )
    raise LLMError(f"未知后端: {settings.llm_backend}", "unknown_backend")
