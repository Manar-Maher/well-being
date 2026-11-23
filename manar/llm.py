"""Talk to qwen3:4b through ollama and get a JSON dict back."""
import json
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


def fill(template, **values):
    # str.format would break on the JSON braces inside the prompts, so replace only our keys
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


class Qwen:
    def __init__(self, cfg):
        self.url = cfg["url"].rstrip("/") + "/api/generate"
        self.name = cfg["name"]
        self.timeout = cfg["timeout_s"]
        # qwen3:4b only comes as a thinking model; *-instruct models never think
        self.close_think = "instruct" not in self.name
        # never send localhost calls through a system proxy
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.last_stats = {}

    def ask_json(self, system, user, temperature=0.0, max_tokens=400):
        # qwen3:4b ignores /no_think and think=false and reasons for ~80s per call.
        # Writing the chat prompt ourselves with an already-closed, empty <think> block
        # makes it answer straight away (~4s). "format": "json" forces valid JSON.
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
                  f"<|im_start|>user\n{user}<|im_end|>\n"
                  f"<|im_start|>assistant\n")
        if self.close_think:
            prompt += "<think>\n\n</think>\n\n"
        body = {"model": self.name, "prompt": prompt, "raw": True, "stream": False, "format": "json",
                "options": {"temperature": temperature, "num_predict": max_tokens}}
        req = urllib.request.Request(self.url, json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as err:
            raise LLMError(f"can't reach ollama at {self.url}, is it running? ({err})") from err
        answer = result["response"]
        # where the time went (ollama reports nanoseconds); shown by cli.py --debug
        ns = 1e9
        self.last_stats = {
            "total_s": round(result.get("total_duration", 0) / ns, 2),
            "load_s": round(result.get("load_duration", 0) / ns, 2),
            "prompt_tokens": result.get("prompt_eval_count", 0),
            "prompt_s": round(result.get("prompt_eval_duration", 0) / ns, 2),
            "answer_tokens": result.get("eval_count", 0),
            "answer_s": round(result.get("eval_duration", 0) / ns, 2),
        }
        try:
            data = json.loads(answer)
        except json.JSONDecodeError as err:
            raise LLMError(f"qwen did not return JSON: {answer[:200]!r}") from err
        if not isinstance(data, dict):
            raise LLMError(f"qwen returned {type(data).__name__}, not a JSON object")
        return data
