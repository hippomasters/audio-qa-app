"""A LangChain ChatOllama whose ollama client is replaced by a recorder (no server needed)."""
from audioqa import lc


class Recorder:
    """Stands in for the ollama client inside ChatOllama: records each request, streams `text` back."""

    def __init__(self, text):
        self.text, self.calls = text, []

    def chat(self, **kw):
        self.calls.append(kw)
        yield {"model": kw["model"], "message": {"role": "assistant", "content": self.text[:5]}, "done": False}
        yield {"model": kw["model"], "message": {"role": "assistant", "content": self.text[5:]}, "done": False}
        yield {"model": kw["model"], "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
               "prompt_eval_count": 11, "eval_count": 7}


def fake_chat(text, **kw):
    chat = lc.make_chat("qwen3.5:9b", "http://127.0.0.1:1", **kw)
    rec = Recorder(text)
    object.__setattr__(chat, "_client", rec)
    return chat, rec
