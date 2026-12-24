"""Ways to ask Patram 1.5 a question about a page image.

  hf      - load bharatgenai/Patram1.5-7B with transformers (GPU, >= ~20 GB for BF16,
            or --quant 4bit on a 16 GB T4)
  openai  - a running vLLM server (the model card's launch_vllm.sh) or any
            OpenAI-compatible endpoint serving Patram
  replay  - answer only from a recorded cache (reproduce a published run offline)
  sim     - a noisy *simulator* that reads the ground truth. For developing and
            unit-testing the pipeline on a laptop. Never report its numbers as
            Patram results.

Every backend can be wrapped in CachedBackend, which records each prompt and
response (and its latency) to a JSONL file, so an evaluation can be re-scored
exactly without a GPU.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import threading
import time
from pathlib import Path

DEFAULT_MODEL = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")


class Backend:
    name = "base"

    def ask(self, image_path: str, prompt: str, meta: dict) -> str:
        raise NotImplementedError


# ----------------------------------------------------------------- HF local
class HFBackend(Backend):
    def __init__(self, model_id: str = DEFAULT_MODEL, quant: str | None = None,
                 max_new_tokens: int = 1536, max_side: int = 1600):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = f"hf:{model_id}" + (f":{quant}" if quant else "")
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.max_side = max_side
        token = os.environ.get("HF_TOKEN")
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, token=token)
        self.dtype = self._compute_dtype(torch)
        kwargs = dict(trust_remote_code=True, token=token, torch_dtype=self.dtype)
        if quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            # Quantise only the language decoder: the vision encoder (which does the
            # actual reading) stays in 16-bit. bitsandbytes stores weights as uint8,
            # so model.dtype is not a usable compute dtype - we track self.dtype.
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=quant == "4bit", load_in_8bit=quant == "8bit",
                bnb_4bit_compute_dtype=self.dtype, bnb_4bit_quant_type="nf4",
                llm_int8_skip_modules=["vision_tower", "lm_head"])
            kwargs["device_map"] = "auto"
        else:
            kwargs["device_map"] = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs).eval()
        self.device = next(p.device for p in self.model.parameters())

    @staticmethod
    def _compute_dtype(torch):
        forced = os.environ.get("URAIKAL_DTYPE")  # e.g. bfloat16 / float16 / float32
        if forced:
            return getattr(torch, forced)
        if not torch.cuda.is_available():
            return torch.float32
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16  # T4 (sm75) has no fast bf16

    def _load(self, image_path):
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        s = self.max_side / max(img.size)
        if s < 1:
            img = img.resize((int(img.width * s), int(img.height * s)))
        return img

    def ask(self, image_path, prompt, meta):
        img = self._load(image_path)
        messages = [{"role": "user", "content": [{"type": "image", "image": img},
                                                 {"type": "text", "text": prompt}]}]
        try:
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt")
        except Exception:
            # processors whose chat template does not load images themselves
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = self.processor(text=[text], images=[img], return_tensors="pt")
        # move to GPU; only floating tensors (pixels) take the compute dtype,
        # integer tensors (token ids, masks, image grid indices) keep theirs
        inputs = {k: (v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device))
                  if isinstance(v, self.torch.Tensor) else v
                  for k, v in dict(inputs).items()}
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True).strip()


# --------------------------------------------------------- OpenAI / vLLM
class OpenAIBackend(Backend):
    def __init__(self, url: str = "http://localhost:8000", model: str = "patram",
                 api_key: str | None = None, max_tokens: int = 1536, timeout: int = 300):
        self.url = url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("PATRAM_API_KEY", "EMPTY")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.name = f"openai:{model}"

    def ask(self, image_path, prompt, meta):
        import requests
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode()
        body = {
            "model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt}]}],
        }
        r = requests.post(f"{self.url}/v1/chat/completions", json=body, timeout=self.timeout,
                          headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------- cache
def _file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CacheMiss(RuntimeError):
    pass


class CachedBackend(Backend):
    """Records every call to a JSONL file and answers repeats from it.
    replay_only=True never calls the inner backend (offline reproduction)."""

    def __init__(self, inner: Backend | None, cache_path: Path, model_tag: str | None = None,
                 replay_only: bool = False):
        self.inner = inner
        self.path = Path(cache_path)
        self.replay_only = replay_only
        self.model_tag = model_tag or (inner.name if inner else "replay")
        self.name = f"cached({self.model_tag})"
        self._lock = threading.Lock()
        self._sha: dict[str, str] = {}
        self.entries: dict[str, dict] = {}
        self.stats = {"calls": 0, "live": 0, "latency_s": 0.0}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    self.entries[e["key"]] = e

    def _key(self, image_path, prompt):
        if image_path not in self._sha:
            self._sha[image_path] = _file_sha(image_path)
        raw = f"{self.model_tag}\n{self._sha[image_path]}\n{prompt}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def ask(self, image_path, prompt, meta):
        key = self._key(image_path, prompt)
        self.stats["calls"] += 1
        if key in self.entries:
            e = self.entries[key]
            self.stats["latency_s"] += e.get("latency_s", 0.0)
            return e["response"]
        if self.replay_only or self.inner is None:
            raise CacheMiss(f"no recorded response for {image_path} / {meta.get('mode')} "
                            f"(model {self.model_tag})")
        t0 = time.perf_counter()
        resp = self.inner.ask(image_path, prompt, meta)
        dt = time.perf_counter() - t0
        e = {"key": key, "model": self.model_tag, "image": Path(image_path).as_posix(),
             "mode": meta.get("mode"), "doc_type": meta.get("doc_type"), "field": meta.get("field"),
             "response": resp, "latency_s": round(dt, 3)}
        with self._lock:
            self.entries[key] = e
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        self.stats["live"] += 1
        self.stats["latency_s"] += dt
        return resp


# ------------------------------------------------------------- simulator
_CONFUSE = {"0": "O8D", "O": "0D", "1": "I7L", "I": "1L", "5": "S6", "S": "58", "8": "B3", "B": "8",
            "6": "G5", "G": "6", "2": "Z7", "Z": "2", "7": "1", "3": "8", "4": "A", "9": "g"}


class SimBackend(Backend):
    """Pretends to be a document reader by looking at gt.json next to the
    image and corrupting values. Errors are mostly independent between
    prompts (so re-reading helps) but a share is *correlated* - the same
    misread every time - so no verification trick can be perfect."""

    def __init__(self, noise: float = 0.06, abstain: float = 0.02, correlated: float = 0.015, seed: int = 0):
        self.noise, self.abstain, self.correlated, self.seed = noise, abstain, correlated, seed
        self.name = f"sim(n={noise},a={abstain},c={correlated})"
        self._gt: dict[str, dict] = {}

    def _case(self, image_path):
        d = str(Path(image_path).parent)
        if d not in self._gt:
            self._gt[d] = json.loads((Path(d) / "gt.json").read_text(encoding="utf-8"))
        return self._gt[d]

    def _scale(self, difficulty):
        return {"clean": 0.3, "moderate": 1.0, "hard": 2.5}.get(difficulty, 1.0)

    def _corrupt_str(self, rng, s: str) -> str:
        idx = [i for i, ch in enumerate(s) if ch.upper() in _CONFUSE]
        if not idx:
            return s + "1"
        i = rng.choice(idx)
        return s[:i] + rng.choice(_CONFUSE[s[i].upper()]) + s[i + 1:]

    def _value(self, v, key, image_path, prompt, scale):
        # seed on case/file name only, so results do not depend on where data lives
        image_path = f"{Path(image_path).parent.name}/{Path(image_path).name}"
        if v is None:
            return None
        if isinstance(v, list):
            return [{k: self._value(x, f"{key}.{n}.{k}", image_path, prompt, scale) for k, x in row.items()}
                    for n, row in enumerate(v)]
        corr = random.Random(f"{self.seed}|{image_path}|{key}|corr")
        if corr.random() < self.correlated * scale:
            return self._corrupt_str(corr, str(v))
        rng = random.Random(f"{self.seed}|{image_path}|{key}|{prompt}")
        r = rng.random()
        if r < self.abstain * scale:
            return None
        if r < (self.abstain + self.noise) * scale:
            return self._corrupt_str(rng, str(v))
        return v

    def ask(self, image_path, prompt, meta):
        case = self._case(image_path)
        doc = case["docs"][meta["doc_type"]]
        scale = self._scale(case.get("difficulty"))
        if meta["mode"] in ("A", "B"):
            out = {k: self._value(doc.get(k), f"{meta['doc_type']}.{k}", image_path, prompt, scale)
                   for k in meta["keys"]}
            return "```json\n" + json.dumps(out) + "\n```"
        if meta["mode"] in ("C", "D"):
            f = meta["field"]
            v = self._value(doc.get(f), f"{meta['doc_type']}.{f}", image_path, prompt, scale)
            if v is None:
                return "UNREADABLE"
            return " ".join(str(v).replace(" ", "")) if meta["mode"] == "D" else str(v)
        if meta["mode"] == "V":
            # pessimistic: the verifier is fooled by exactly the same persistent
            # misreads as the reader (correlated errors stay correlated)
            f = meta["field"]
            v = self._value(doc.get(f), f"{meta['doc_type']}.{f}", image_path, prompt, scale)
            if v is None:
                return "UNREADABLE"
            from .schema import FIELDS, normalise, values_equal
            t = FIELDS[meta["doc_type"]][f][1]
            return "YES" if values_equal(t, normalise(t, v), meta["value"]) else str(v)
        raise ValueError(meta["mode"])


# --------------------------------------------------------------- factory
def make_backend(kind: str, *, cache: Path | None = None, model: str = DEFAULT_MODEL,
                 quant: str | None = None, url: str = "http://localhost:8000",
                 served_name: str = "patram", sim_noise: float = 0.06) -> Backend:
    if kind == "replay":
        if cache is None:
            raise ValueError("--backend replay needs a cache file")
        tag = _infer_tag(cache)
        return CachedBackend(None, cache, model_tag=tag, replay_only=True)
    if kind == "hf":
        inner = HFBackend(model, quant=quant)
    elif kind == "openai":
        inner = OpenAIBackend(url, served_name)
    elif kind == "sim":
        inner = SimBackend(noise=sim_noise)
    else:
        raise ValueError(kind)
    return CachedBackend(inner, cache, model_tag=inner.name) if cache else inner


def _infer_tag(cache: Path) -> str:
    for line in Path(cache).read_text(encoding="utf-8").splitlines():
        if line.strip():
            return json.loads(line)["model"]
    raise ValueError(f"empty cache {cache}")
