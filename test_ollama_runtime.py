"""Model residency and CPU fallback without an Ollama server or a GPU."""

from copy import deepcopy
import unittest

from evaluate_dev import inspect_json
from hazard_recognizer import OPTIONS, Ollama
from ollama_runtime import OllamaModelSession, model_key
from q_and_a import call_json


class Backend:
    def __init__(self):
        self.loaded = {}
        self.events = []
        self.error = None
        self.fail_gpu = set()

    def request(self, path, payload=None, *, timeout=None):
        if path == "/api/ps":
            return {"models": [{"name": name, "size_vram": vram} for name, vram in self.loaded.items()]}
        name = model_key(payload["model"])
        if path == "/api/generate":
            assert payload["keep_alive"] == 0
            self.events.append(("unload", name))
            self.loaded.pop(name, None)
            return {"done": True, "done_reason": "unload"}
        cpu = payload["options"]["num_gpu"] == 0
        self.events.append(("infer", name, "cpu" if cpu else "auto", timeout, deepcopy(payload)))
        if self.error:
            raise RuntimeError(self.error)
        if name in self.fail_gpu and not cpu:
            self.loaded[name] = 1000
            raise RuntimeError('Ollama HTTP 500: {"error":"CUDA error: out of memory"}')
        self.loaded[name] = 0 if cpu else 1000
        return {"message": {"content": "{}"}, "done": True}


class Client(Ollama):
    def __init__(self, backend, model, session=None, **kwargs):
        super().__init__("http://127.0.0.1:11434", model, 15, memory_session=session, cpu_timeout=900, **kwargs)
        self.backend = backend

    def _raw_request(self, path, payload=None, *, timeout=None):
        return self.backend.request(path, payload, timeout=timeout)


def chat(client, **options):
    return client.request("/api/chat", {"model": client.model, "messages": [{"role":"user", "content":"test"}],
                                       "stream":False, "options":{**OPTIONS, **options}})


class OllamaRuntimeTests(unittest.TestCase):
    def test_model_switch_waits_for_unload_and_job_release_preserves_unrelated_models(self):
        backend = Backend()
        backend.loaded["embedding:latest"] = 100
        session = OllamaModelSession(["main", "audit"])
        main, audit = Client(backend,"main",session), Client(backend,"audit",session)
        chat(main); chat(main); chat(audit); chat(main)
        events = [event[:3] for event in backend.events]
        self.assertEqual(events,[("infer","main:latest","auto"),("infer","main:latest","auto"),
                                 ("unload","main:latest"),("infer","audit:latest","auto"),
                                 ("unload","audit:latest"),("infer","main:latest","auto")])
        session.release()
        self.assertEqual(backend.loaded,{"embedding:latest":100})

    def test_forced_cpu_unloads_a_gpu_resident_copy_of_the_same_model(self):
        backend = Backend(); backend.loaded["audit:latest"] = 1000
        session = OllamaModelSession(["main","audit"])
        result = chat(Client(backend,"audit",session,device="cpu"))
        self.assertEqual(backend.events[0],("unload","audit:latest"))
        self.assertEqual(backend.events[1][2:4],("cpu",900))
        self.assertEqual(result["_runtime"]["device"],"cpu")
        self.assertEqual(backend.loaded["audit:latest"],0)

    def test_cuda_oom_retries_once_on_cpu_and_remembers_the_model(self):
        backend = Backend(); backend.fail_gpu.add("audit:latest")
        session = OllamaModelSession(["main","audit"])
        client = Client(backend,"audit",session,cpu_fallback=True)
        original = {"model":"audit","messages":[],"options":dict(OPTIONS)}
        result = client.request("/api/chat",original)
        self.assertEqual([event[:3] for event in backend.events],[("infer","audit:latest","auto"),
                         ("unload","audit:latest"),("infer","audit:latest","cpu")])
        self.assertEqual(result["_runtime"]["attempts"],2)
        self.assertTrue(result["_runtime"]["cpu_fallback"])
        self.assertNotIn("num_gpu",original["options"])
        self.assertNotIn("num_gpu",OPTIONS)
        result = chat(Client(backend,"audit",session,cpu_fallback=True))
        self.assertEqual(result["_runtime"]["attempts"],1)
        self.assertEqual(backend.events[-1][2],"cpu")

    def test_text_and_image_logs_count_the_actual_oom_retry(self):
        backend = Backend(); backend.fail_gpu.add("audit:latest")
        client = Client(backend,"audit",OllamaModelSession(["audit"]),cpu_fallback=True)
        result, log = {"model_calls":0}, {}
        call_json(client,([{"role":"user","content":"question"}],{"type":"object"}),result,log)
        self.assertEqual(result["model_calls"],2)
        self.assertEqual(log["runtime"]["device"],"cpu")
        backend = Backend(); backend.fail_gpu.add("main:latest")
        result, log = {"model_calls":0}, {}
        inspect_json(Client(backend,"main",cpu_fallback=True),b"image",("inspect",{"type":"object"}),result,log)
        self.assertEqual(result["model_calls"],2)
        self.assertEqual(backend.events[-1][4]["messages"][0]["images"],["aW1hZ2U="])

    def test_unrelated_errors_and_cpu_failures_are_not_retried(self):
        for device,error in (("auto","Ollama HTTP 404: model not found"),("auto","Ollama request timed out"),
                             ("cpu","CUDA error: out of memory")):
            with self.subTest(device=device,error=error):
                backend = Backend(); backend.error = error
                client = Client(backend,"audit",device=device,cpu_fallback=True)
                with self.assertRaises(RuntimeError):
                    chat(client)
                self.assertEqual(len(backend.events),1)

    def test_unused_session_makes_no_network_calls(self):
        backend = Backend()
        session = OllamaModelSession(["main","audit"])
        Client(backend,"main",session)
        session.release()
        self.assertEqual(backend.events,[])


if __name__ == "__main__":
    unittest.main()
