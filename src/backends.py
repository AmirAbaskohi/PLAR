"""Model backends. Each backend maps a batch of requests and a reasoning budget
to a list of {"thinking", "answer", "think_tokens"} dicts.

A request is either {"text": str, "image": PIL.Image | None, "env": Env} (puzzles)
or {"messages": [...], "answer_prefix": str, "answer_tokens": int, "env": Env}
(multi-turn tasks), where each message is
{"role": ..., "content": str | [{"type": "text", "text": ...} | {"type": "image", "image": PIL.Image}]}.
"""
import base64
import io
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

from envs import oracle_action

def to_messages(req):
    """Normalize either request form to a chat message list."""
    if "messages" in req:
        return [dict(m) for m in req["messages"]]
    content = ([{"type": "image", "image": req["image"]}] if req["image"] is not None else [])
    return [{"role": "user", "content": content + [{"type": "text", "text": req["text"]}]}]


PROMPTED_THINK_HINT = (
    "\n\nBefore answering, think step by step inside <think> </think> tags, "
    "then give the final line."
)


class VLLMBackend:
    """Local model with hard budget forcing (s1-style).

    Phase 1 generates at most `budget` thinking tokens and stops at the
    think-close tag. If the budget runs out, the thought is cut and the tag is
    appended. Phase 2 is prefilled with "Action:" and may only write a few
    tokens, so no reasoning can leak into the answer (thinking models otherwise
    keep reasoning after an empty thought, which would make budget 0 not zero).
    Budget 0 inserts an empty thought (thinking models) or no thought at all
    (prompted models).
    """

    def __init__(self, cfg):
        from transformers import AutoProcessor

        self.cfg = cfg
        self.mode = cfg.get("thinking", "native")  # native | prompted
        self.open = cfg.get("think_open", "<think>")
        self.close = cfg.get("think_close", "</think>")
        self.proc = AutoProcessor.from_pretrained(cfg["hf_id"], trust_remote_code=True)
        self.llm = self._make_llm()

    def _make_llm(self):
        from vllm import LLM

        cfg = self.cfg
        mm = {} if cfg.get("text_only") else {"limit_mm_per_prompt": cfg.get("limit_mm_per_prompt", {"image": 1})}
        return LLM(
            model=cfg["hf_id"],
            tensor_parallel_size=cfg.get("tp", 1),
            max_model_len=cfg.get("max_model_len", 24576),
            gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.9),
            trust_remote_code=True,
            seed=0,
            **mm,
            **cfg.get("llm_kwargs", {}),
        )

    def _generate(self, inputs, params, retries=3):
        """vLLM 0.11 + Qwen3-VL intermittently dies with "Error during masked
        scatter operation" on image batches that work on a second try. Restart
        the engine and retry the batch instead of losing the whole run."""
        for attempt in range(retries):
            try:
                return self.llm.generate(inputs, params)
            except Exception as e:
                if attempt == retries - 1:
                    raise
                print(f"!! vLLM failed ({type(e).__name__}: {str(e)[:120]}); "
                      f"restarting engine (retry {attempt + 1}/{retries - 1})", flush=True)
                self._restart()

    def _restart(self):
        import gc

        import torch

        try:
            self.llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        del self.llm
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(15)
        self.llm = self._make_llm()

    def _prefix(self, req, budget):
        msgs, images = [], []
        for m in to_messages(req):
            content = m["content"]
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part["type"] == "image":
                        images.append(part["image"])
                        parts.append({"type": "image"})
                    else:
                        parts.append({"type": "text", "text": part["text"]})
                content = parts
            msgs.append({"role": m["role"], "content": content})
        if self.cfg.get("text_only"):  # text LLMs (e.g. Qwen3) expect plain-string content
            if images:
                raise ValueError(f"{self.cfg['hf_id']} is text-only; run it with --obs text")
            msgs = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str)
                     else "\n".join(p["text"] for p in m["content"])} for m in msgs]
        if self.mode == "prompted" and budget > 0:
            last = msgs[-1]["content"]
            if isinstance(last, list):
                last.append({"type": "text", "text": PROMPTED_THINK_HINT})
            else:
                msgs[-1]["content"] = last + PROMPTED_THINK_HINT
        prompt = self.proc.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            **self.cfg.get("chat_template_kwargs", {}),
        )
        opened = prompt.rstrip().endswith(self.open)
        if opened:
            prompt = prompt.rstrip() + "\n"
        if budget == 0:
            if self.mode == "native" or opened:  # empty thought
                prompt += ("" if opened else self.open + "\n") + "\n" + self.close + "\n\n"
            return prompt, images
        return prompt + ("" if opened else self.open + "\n"), images

    def _params(self, max_tokens, stop=None):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=self.cfg.get("temperature", 0.6),
            top_p=self.cfg.get("top_p", 0.95),
            max_tokens=max_tokens,
            stop=stop,
            skip_special_tokens=False,
        )

    @staticmethod
    def _inputs(prompts, images):
        out = []
        for p, imgs in zip(prompts, images):
            if not imgs:
                out.append({"prompt": p})
            else:
                out.append({"prompt": p, "multi_modal_data": {"image": imgs[0] if len(imgs) == 1 else imgs}})
        return out

    def decide(self, reqs, budget):
        budget = int(budget)
        built = [self._prefix(r, budget) for r in reqs]
        prompts, images = [p for p, _ in built], [i for _, i in built]
        thoughts, n_think = [""] * len(reqs), [0] * len(reqs)
        if budget > 0:
            outs = self._generate(self._inputs(prompts, images), self._params(budget, stop=[self.close]))
            for i, o in enumerate(outs):
                c = o.outputs[0]
                thoughts[i], n_think[i] = c.text, len(c.token_ids)
                cut = c.finish_reason == "length"
                tail = "\n\nI have to commit to an answer now.\n" if cut else ""
                prompts[i] = prompts[i] + c.text + tail + self.close + "\n\n"
        prefixes = [r.get("answer_prefix", "Action:") for r in reqs]
        params = [self._params(r.get("answer_tokens", self.cfg.get("answer_tokens", 12))) for r in reqs]
        outs = self._generate(self._inputs([p + x for p, x in zip(prompts, prefixes)], images), params)
        return [
            {"thinking": thoughts[i], "answer": prefixes[i] + o.outputs[0].text, "think_tokens": n_think[i]}
            for i, o in enumerate(outs)
        ]


class OpenAIBackend:
    """OpenAI-compatible API (e.g. Kimi K3 on api.moonshot.ai).

    APIs rarely expose an exact thinking budget, so `budget` is a level name
    from cfg["levels"], whose dict is passed as extra request arguments
    (e.g. {"reasoning_effort": "low"}). Thinking tokens come from usage.
    """

    def __init__(self, cfg):
        from openai import OpenAI

        self.cfg = cfg
        self.client = OpenAI(base_url=cfg["base_url"], api_key=os.environ[cfg["api_key_env"]])

    @staticmethod
    def _api_messages(req):
        out = []
        for m in to_messages(req):
            content = m["content"]
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part["type"] == "image":
                        buf = io.BytesIO()
                        part["image"].save(buf, format="PNG")
                        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
                        parts.append({"type": "image_url", "image_url": {"url": url}})
                    else:
                        parts.append({"type": "text", "text": part["text"]})
                content = parts
            out.append({"role": m["role"], "content": content})
        return out

    def _one(self, req, budget):
        messages = self._api_messages(req)
        kwargs = dict(self.cfg["levels"][budget])
        for attempt in range(5):
            try:
                r = self.client.chat.completions.create(
                    model=self.cfg["model"], messages=messages, **kwargs
                )
                break
            except Exception as e:  # rate limits, transient errors
                if attempt == 4:
                    return {"thinking": "", "answer": f"API error: {e}", "think_tokens": 0}
                time.sleep(2 ** attempt * 5)
        msg = r.choices[0].message
        thinking = getattr(msg, "reasoning_content", None) or ""
        details = getattr(r.usage, "completion_tokens_details", None)
        n = getattr(details, "reasoning_tokens", None) if details else None
        return {"thinking": thinking, "answer": msg.content or "", "think_tokens": n if n is not None else len(thinking) // 4}

    def decide(self, reqs, budget):
        with ThreadPoolExecutor(self.cfg.get("concurrency", 8)) as ex:
            return list(ex.map(lambda r: self._one(r, budget), reqs))


class MockBackend:
    """oracle = optimal moves, random = random moves. For testing the loop without a GPU."""

    def __init__(self, cfg):
        self.policy = cfg.get("policy", "oracle")
        self.rng = random.Random(0)

    def decide(self, reqs, budget):
        out = []
        for r in reqs:
            env = r["env"]
            if hasattr(env, "oracle_reply"):  # multiple-choice environments
                a = env.oracle_reply() if self.policy == "oracle" else (
                    '<<FINAL>> {"steps_summary":"random","selected_option":"%d","errors":[]}' % self.rng.randint(1, 4))
            elif self.policy == "oracle":
                a = oracle_action(env)
            elif hasattr(env, "all_actions"):  # newer puzzles
                a = "Action: " + self.rng.choice(env.all_actions())
            else:
                a = "Action: " + {
                    "Sokoban": lambda: self.rng.choice(["UP", "DOWN", "LEFT", "RIGHT"]),
                    "Sliding puzzle": lambda: f"MOVE {self.rng.randint(1, env.n * env.n - 1)}",
                    "Lights Out": lambda: f"PRESS {self.rng.randint(1, env.n)} {self.rng.randint(1, env.n)}",
                }[env.name]()
            out.append({"thinking": "", "answer": a, "think_tokens": 0})
        return out


def make_backend(cfg):
    if cfg["backend"] == "latent":  # trained PLAR checkpoint (needs torch + peft, not vLLM)
        from latent import LatentBackend

        return LatentBackend(cfg)
    return {"vllm": VLLMBackend, "openai": OpenAIBackend, "mock": MockBackend}[cfg["backend"]](cfg)
