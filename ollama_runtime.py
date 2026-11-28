"""Keep this application's local models from competing for the same VRAM."""

from threading import RLock
from time import monotonic, sleep


def model_key(name: str) -> str:
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    return name.casefold()


def is_gpu_out_of_memory(error: Exception) -> bool:
    message = str(error).casefold()
    return (("out of memory" in message and any(word in message for word in ("cuda", "gpu", "vram")))
            or "cublas_status_alloc_failed" in message
            or ("cuda" in message and "memory allocation" in message))


def add_runtime_arguments(parser) -> None:
    parser.add_argument("--main-device", choices=("auto", "cpu"), default="auto", help="主模型设备；cpu 使用系统内存")
    parser.add_argument("--audit-device", choices=("auto", "cpu"), default="auto", help="审核模型设备；cpu 使用系统内存")
    parser.add_argument("--cpu-timeout", type=float, default=900, help="CPU 单次推理超时秒数，默认 900")
    parser.add_argument("--no-cpu-fallback", action="store_true", help="关闭 CUDA 显存不足时的 CPU 重试")


def runtime_options(args, role: str) -> dict:
    return {"device": getattr(args, f"{role}_device"), "cpu_fallback": not args.no_cpu_fallback,
            "cpu_timeout": args.cpu_timeout}


class OllamaModelSession:
    """One resident application model at a time; unrelated Ollama models are untouched."""

    def __init__(self, models: list[str], *, unload_timeout: float = 30):
        self.models = {model_key(name) for name in models}
        self.unload_timeout = unload_timeout
        self.lock = RLock()
        self.cpu_models: set[str] = set()
        self._active: tuple[str, str] | None = None
        self._client = None

    def _loaded(self, client) -> list[dict]:
        return client._raw_request("/api/ps").get("models", [])

    @staticmethod
    def _name(item: dict) -> str:
        return item.get("name") or item.get("model", "")

    def _unload(self, client, name: str) -> None:
        client._raw_request("/api/generate", {"model": name, "keep_alive": 0, "stream": False}, timeout=30)
        deadline = monotonic() + self.unload_timeout
        while any(model_key(self._name(item)) == model_key(name) for item in self._loaded(client)):
            if monotonic() >= deadline:
                raise RuntimeError(f"等待 Ollama 卸载模型 {name} 超时，尚未启动下一个模型")
            sleep(.15)

    def prepare(self, client, device: str) -> None:
        self._client = client
        key = model_key(client.model)
        for item in self._loaded(client):
            name = self._name(item)
            loaded_key = model_key(name)
            if loaded_key not in self.models:
                continue
            placement_changed = loaded_key == key and (
                (device == "cpu" and item.get("size_vram", 0) > 0)
                or (self._active is not None and self._active[0] == key and self._active[1] != device)
            )
            if loaded_key != key or placement_changed:
                self._unload(client, name)
        self._active = key, device

    def use_cpu_after_oom(self, client) -> None:
        self._client = client
        self._unload(client, client.model)
        self.cpu_models.add(model_key(client.model))
        self._active = None

    def release(self) -> None:
        """Called after a submission/annotation finishes, including failure paths."""
        with self.lock:
            if self._client is None:
                return
            client = self._client
            for item in self._loaded(client):
                name = self._name(item)
                if model_key(name) in self.models:
                    self._unload(client, name)
            self._active = None
            self._client = None
