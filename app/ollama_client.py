import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from app.config import settings


class OllamaCloudClient:
    def __init__(self):
        self.base_url = settings.OLLAMA_CLOUD_HOST
        self.headers = {
            "Authorization": f"Bearer {settings.OLLAMA_API_KEY}",
            "Content-Type": "application/json"
        }
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=self.headers,
            timeout=settings.HTTPX_TIMEOUT,
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=100)
        )

    async def close(self):
        await self.client.aclose()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
        reraise=True
    )
    async def chat(self, messages: list, tools: list = None, think: bool = False, json_mode: bool = False):
        payload = {
            "model": settings.DEFAULT_MODEL,
            "messages": messages,
            "stream": False,
            "think": think
        }
        if tools:
            payload["tools"] = tools
        if json_mode:
            payload["format"] = "json"

        # Usamos la URL completa para evitar problemas con barras
        response = await self.client.post("https://ollama.com/api/chat", json=payload)
        response.raise_for_status()
        return response.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
        reraise=True
    )
    async def web_search(self, query: str, max_results: int = 5):
        payload = {"query": query, "max_results": max_results}
        try:
            response = await self.client.post("https://ollama.com/api/web_search", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            # Si Ollama no tiene este endpoint (404), devolvemos vacio para que no rompa
            if e.response.status_code == 404:
                return {"results": []}
            raise e


ollama_client = OllamaCloudClient()
