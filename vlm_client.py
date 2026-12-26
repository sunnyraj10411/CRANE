"""One way to ask any vision-language model a question, whichever provider serves it.

The rest of the code only calls

    client = VLMClient(profile)              # a profile from vlm_config.json
    text = client.ask(system, user_parts)    # user_parts: list of str and image paths

and gets the reply text back. What differs between providers lives here:

  openai_compatible   llama.cpp server, vLLM, SGLang, Ollama, OpenAI, DeepInfra, Qwen Cloud
  anthropic           Claude (Anthropic's Messages API)

API keys are read from an environment variable named in the profile (never stored in a
file). Every request and reply is logged, and identical requests are answered from a
cache on disk, so re-running an experiment costs nothing.

Only the Python standard library (plus OpenCV for resizing images) is used.
"""
import base64, hashlib, json, os, time, ssl
import urllib.error, urllib.request

import cv2


class VLMError(RuntimeError):
    pass


def image_jpeg_b64(path_or_img, width):
    """The image as base64 JPEG, resized to `width` pixels wide (fewer image tokens)."""
    img = cv2.imread(path_or_img) if isinstance(path_or_img, str) else path_or_img
    if img is None:
        raise VLMError(f"cannot read image {path_or_img}")
    h, w = img.shape[:2]
    if width and w > width:
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


class VLMClient:
    def __init__(self, profile, cache_dir=None, replay_only=False):
        self.p = profile
        self.cache_dir = cache_dir
        self.replay_only = replay_only
        self.last_finish = None        # why the model stopped ("length" = ran out of max_tokens)
        self.calls = 0                 # requests actually sent to the model
        self.cached = 0                # answered from the cache
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    # ------------------------------------------------------------------ public
    def ask(self, system, parts):
        """parts: list of strings (text) and ("image", path_or_array) tuples, in order."""
        width = self.p.get("image_width", 512)
        content = []
        for part in parts:
            if isinstance(part, tuple) and part[0] == "image":
                content.append(("image", image_jpeg_b64(part[1], width)))
            else:
                content.append(("text", str(part)))
        if self.p["provider"] == "anthropic":
            url, headers, body = self._anthropic(system, content)
        elif self.p["provider"] == "openai_compatible":
            url, headers, body = self._openai(system, content)
        else:
            raise VLMError(f"unknown provider {self.p['provider']!r}")

        key = hashlib.sha256(json.dumps([url, body], sort_keys=True).encode()).hexdigest()[:24]
        cached = self._cache_get(key)
        if cached is not None:
            self.cached += 1
            return cached
        if self.replay_only:
            raise VLMError("replay only: this request is not in the cache")
        text = self._post(url, headers, body)
        self.calls += 1
        if "{" in text:                          # keep only replies that can be used
            self._cache_put(key, text)
        return text

    # ------------------------------------------------------------------ providers
    def _key(self):
        env = self.p.get("api_key_env")
        if not env:
            return "none"                      # local servers accept any key
        k = os.environ.get(env)
        if not k:
            raise VLMError(f"set the environment variable {env} (the API key) first")
        return k

    def _openai(self, system, content):
        user = []
        for kind, v in content:
            if kind == "image":
                user.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{v}"}})
            else:
                user.append({"type": "text", "text": v})
        body = {"model": self.p["model"],
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": self.p.get("max_tokens", 2000)}
        body.update(self.p.get("extra", {}))       # e.g. reasoning_effort, temperature
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key()}"}
        return self.p["base_url"].rstrip("/") + "/chat/completions", headers, body

    def _anthropic(self, system, content):
        user = []
        for kind, v in content:
            if kind == "image":
                user.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": v}})
            else:
                user.append({"type": "text", "text": v})
        body = {"model": self.p["model"], "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": self.p.get("max_tokens", 2000)}
        body.update(self.p.get("extra", {}))
        headers = {"Content-Type": "application/json", "x-api-key": self._key(),
                   "anthropic-version": "2023-06-01"}
        return self.p.get("base_url", "https://api.anthropic.com/v1").rstrip("/") + "/messages", headers, body

    def _post(self, url, headers, body):
        data = json.dumps(body).encode()
        last = None
        for attempt in range(10):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.p.get("timeout_s", 180)) as r:
                    out = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:500].decode(errors='replace')}"
                if e.code < 500 and e.code != 429:
                    raise VLMError(last)
            except (urllib.error.URLError, TimeoutError, ssl.SSLError) as e:
                last = f"network/TLS error on attempt {attempt + 1}: {e}"
                print(f"VLM request failed: {last}; retrying...")
                #last = f"cannot reach {url}: {e}"
            time.sleep(2 * (attempt + 1))
        else:
            raise VLMError(last)
        if self.p["provider"] == "anthropic":
            self.last_finish = out.get("stop_reason")
            return "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        ch = out["choices"][0]
        msg = ch.get("message", {})
        self.last_finish = ch.get("finish_reason")
        text = msg.get("content") or ""
        thinking = msg.get("reasoning_content") or ""
        if "{" not in text and "{" in thinking:
            # the answer ended up in the thinking part (or the reply was cut off after it)
            text = thinking.split("</think>")[-1] if "</think>" in thinking else thinking
        return text

    # ------------------------------------------------------------------ cache
    def _cache_get(self, key):
        if not self.cache_dir:
            return None
        f = os.path.join(self.cache_dir, key + ".json")
        return json.load(open(f))["text"] if os.path.exists(f) else None

    def _cache_put(self, key, text):
        if self.cache_dir:
            json.dump({"model": self.p["model"], "text": text},
                      open(os.path.join(self.cache_dir, key + ".json"), "w"))


def parse_json_reply(text):
    """The first complete JSON object in the reply (models sometimes add words or ```
    fences around it). Raises ValueError if there is none."""
    t = text.strip()
    if "</think>" in t:                          # some servers return the thinking too
        t = t.split("</think>")[-1]
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object in the reply")
