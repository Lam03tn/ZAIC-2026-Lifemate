"""LifeMate inference: /data/<split> -> /result/submission.jsonl, one sample at a time.

ASR = PhoWhisper-large (transformers, beam 4, decoder prompt = the sample's vocabulary, vocab.py) + Gipformer (icefall, its own env
/work/gipenv, gip_worker.py subprocess). LLM = Qwen3.5-4B (vLLM server on localhost), agent = lifemate/: thinking on, both transcripts in
the prompt, arg_policy.json for optional read params. After the first read, PhoWhisper re-hears the final turn with the 12 tool-result
names closest to its first text; the user turn is replaced when the text changes.
Time guard: a sample stops at BUDGET_S (ASR included) and each LLM step's max_tokens shrinks to what the time left allows (TOK_S).
"""
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DATA_ROOT", "/data"))
RESULT = Path(os.environ.get("RESULT_DIR", "/result"))
GIP_PY = os.environ.get("GIP_PY", "/work/gipenv/bin/python")
SEED, PORT = 42, int(os.environ.get("VLLM_PORT", 8000))
BUDGET_S = 29.0  # a sample over 30 s scores 0: stop at 29 s and keep the calls made so far
TOK_S = 60.0  # rough decode speed on an A30
# vLLM start modes, tried in order until the server comes up: 0 = with Qwen3.5's multi-token head (drafts 2 tokens, greedy-verified);
# 1 = without it; 2 = no torch.compile / CUDA graphs, Triton kernels for the GDN prefill and attention, no FlashInfer sampler / autotune,
# no vision encoder; 3 = 2 with 20% less memory. RTX 50xx (sm_120) starts at 2.
MTP = ["--speculative-config", '{"method": "mtp", "num_speculative_tokens": 2}']
# FlashInfer's autotune picks kernels per start, so results differ from run to run: off
NOAT = ["--no-enable-flashinfer-autotune"]
SAFE = ["--enforce-eager", "--gdn-prefill-backend", "triton", "--attention-backend", "TRITON_ATTN", "--no-enable-flashinfer-autotune",
        "--language-model-only"]
VLLM_TRIES = [(MTP + NOAT, {}), (NOAT, {}), (SAFE, {"VLLM_USE_FLASHINFER_SAMPLER": "0"}), (SAFE, {"VLLM_USE_FLASHINFER_SAMPLER": "0"})]
ROOT_CAUSE = re.compile(r"ERROR|Error|error:|Exception|CUDA error|sm_\d|not supported|out of memory")
REPASS_MIN_S = 5.0  # the second ASR pass runs only when this much of the sample budget is left
ASR_RESERVE_GIB = 8.5  # left free for PhoWhisper-large fp16 (6.7 GB) and Gipformer (1.4 GB)

sys.path.insert(0, str(CODE))
os.environ.update(AI_BASE_URL=f"http://127.0.0.1:{PORT}/v1", API_KEY="local", LLM_TIMEOUT_S="60",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
                  VLLM_HOST_IP="127.0.0.1", GLOO_SOCKET_IFNAME="lo")  # no network at inference: loopback only, no hostname lookup
from lifemate.agent import TEXTS, run_sample  # noqa: E402
from lifemate.llm import complete  # noqa: E402
from vocab import closeness, fit, names, vocab_items  # noqa: E402

T = TEXTS["vi"]
NOTE = T["asr"] + T["asr2"]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


class Models:
    def __init__(self) -> None:
        t0 = time.perf_counter()
        free, total = torch.cuda.mem_get_info()
        util = round((free / 2**30 - ASR_RESERVE_GIB) / (total / 2**30), 3)
        print(f"GPU {torch.cuda.get_device_name()}: free {free / 2**30:.1f} / {total / 2**30:.1f} GiB -> vLLM util {util}", flush=True)
        vllm = Path(sys.executable).parent / "vllm"
        first = 2 if torch.cuda.get_device_capability()[0] >= 12 else 0  # sm_120 (RTX 50xx): modes 0 and 1 do not start there
        for k, (extra, env) in enumerate(VLLM_TRIES[first:], first):  # the later modes only when vLLM dies at startup
            log = Path("/tmp/vllm.log")
            if log.exists():
                log.rename(f"/tmp/vllm_try{k - 1}.log")
            self.llm = subprocess.Popen([str(vllm), "serve", str(CODE / "models/llm"), "--served-model-name", "zaic", "--max-model-len", "16384",
                                         "--host", "127.0.0.1", "--port", str(PORT), "--seed", "0", "--enable-prefix-caching",
                                         "--gpu-memory-utilization", str(round(util * (0.8 if k == 3 else 1), 3)), "--max-num-seqs", "8"] + extra,
                                        stdout=open(log, "w"), stderr=subprocess.STDOUT, env={**os.environ, **env})
            while self.llm.poll() is None:  # vLLM first, alone: its memory profiling must not see the ASR models load at the same time
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
                    break
                except OSError:
                    time.sleep(5)
            if self.llm.poll() is None:
                print(f"vLLM up (try {k}: {' '.join(extra) or 'default flags'})", flush=True)
                break
            # one plain line when a later mode can still come up
            print(f"vLLM try {k} did not start; trying the next start mode (log kept in /tmp/vllm_try{k}.log)", flush=True)
            time.sleep(15)  # let the dead engine's processes give the GPU memory back before the next try
        else:
            lines = open(log, encoding="utf-8", errors="replace").readlines()
            cause = [l for l in lines if ROOT_CAUSE.search(l) and "initialization failed" not in l][-30:]  # the exception is at the END
            sys.stderr.write("vLLM root-cause lines:\n" + "".join(cause) + "--- last lines:\n" + "".join(lines[-15:]))
            raise RuntimeError("vLLM exited on every try (root-cause lines above)")
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.proc = WhisperProcessor.from_pretrained(CODE / "models/pho", language="vi", task="transcribe")
        self.pho = WhisperForConditionalGeneration.from_pretrained(CODE / "models/pho", dtype=torch.float16).cuda().eval()
        self.pho.generation_config.forced_decoder_ids = None
        self.gip = subprocess.Popen([GIP_PY, str(CODE / "gip_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.gip.stdout.readline().strip() == "READY", "gip worker failed (see stderr)"
        print(f"load model: {int((time.perf_counter() - t0) * 1000)} ms", flush=True)

    def transcribe_pho(self, wavs: list[np.ndarray], prompts: list[str]) -> list[str]:
        """One clip at a time: fp16, language vi, beam 4, prompt_ids = the clip's vocabulary; a prompt echoed before
        <|startoftranscript|> is cut."""
        sot, out = self.proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>"), []
        for wav, prompt in zip(wavs, prompts):
            f = self.proc.feature_extractor([wav], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            with torch.inference_mode():
                ids = self.pho.generate(f.input_features.to("cuda", torch.float16), attention_mask=f.attention_mask.to("cuda"), do_sample=False,
                                        num_beams=4, max_new_tokens=220, language="vi", task="transcribe", use_cache=True,
                                        prompt_ids=torch.tensor(self.proc.get_prompt_ids(prompt), device="cuda"))
            r = ids[0].tolist()
            r = r[len(r) - r[::-1].index(sot):] if sot in r else r
            out.append(self.proc.batch_decode([r], skip_special_tokens=True)[0].strip())
        return out

    def transcribe_gip(self, paths: list[str]) -> list[str]:
        self.gip.stdin.write(json.dumps(paths) + "\n")
        self.gip.stdin.flush()
        return [t.capitalize() for t in json.loads(self.gip.stdout.readline())]  # Gipformer writes upper case

    def close(self) -> None:
        for p in (self.gip, self.llm):
            p.terminate()


def load() -> Models:
    return Models()


def find_split() -> str:
    return next(p.name for p in ROOT.iterdir() if (p / f"{p.name}_tools_catalog.json").exists())


def read_cases(split: str) -> list[dict]:
    return [json.loads(l) for l in open(ROOT / split / f"{split}.jsonl", encoding="utf-8") if l.strip()]


def catalog(split: str) -> tuple[dict, dict]:
    """-> (tool name -> tool, app id -> app): the tools for the agent, the apps' names for the ASR vocabulary."""
    apps = json.load(open(ROOT / split / f"{split}_tools_catalog.json", encoding="utf-8"))["apps"]
    return {t["name"]: t for app in apps for t in app["tools"]}, {app["id"]: app for app in apps}


DROP = {k: set(v) for k, v in json.load(open(CODE / "arg_policy.json", encoding="utf-8")).items()}


def budgeted(t0: float):
    def llm(prompt: str, model: str, max_tokens: int = 512, **kw) -> dict:
        left = BUDGET_S - (time.perf_counter() - t0)
        if left < 1:
            raise TimeoutError("sample budget spent")
        return complete(prompt, model, max_tokens=max(1, int(min(max_tokens, left * TOK_S))), **kw)
    return partial(llm, env="AI", temperature=0, seed=0)


def run_agent(item: dict, env, tools: dict, apps: dict, m: Models, split: str, t0: float) -> None:
    """ASR of the sample's user turns -> the agent loop (calls go to env). Errors leave env with whatever was called."""
    paths = list(dict.fromkeys([h["audio"] for h in item["history"] if h.get("role") == "user" and h.get("audio")] + [item["audio"]]))
    wavs = [sf.read(ROOT / split / p, dtype="float32")[0] for p in paths]
    pho = dict(zip(paths, m.transcribe_pho(wavs, [fit(vocab_items(item, tools, apps, p), m.proc) for p in paths])))
    gip = dict(zip(paths, m.transcribe_gip([str(ROOT / split / p) for p in paths])))
    text = lambda a: T["hyp"].format(1, pho[a]) + "\n" + T["hyp"].format(2, gip[a])
    hist = [text(h["audio"]) for h in item["history"] if h["role"] == "user"]
    clip = item["audio"]

    def repass(results: list[dict]) -> str | None:  # second ASR pass with the names the tools returned
        top = sorted(names(results), key=lambda s: -closeness(s, pho[clip]))[:12]
        if not top or BUDGET_S - (time.perf_counter() - t0) < REPASS_MIN_S:
            return None
        p2 = m.transcribe_pho([wavs[paths.index(clip)]], [fit(vocab_items(item, tools, apps, clip) + top[::-1], m.proc)])[0]
        return None if p2 == pho[clip] else T["hyp"].format(1, p2) + "\n" + T["hyp"].format(2, gip[clip])

    run_sample(item, env, tools, text(clip), hist, budgeted(t0), "zaic", "q35think", "", True, "", DROP,
               BUDGET_S - (time.perf_counter() - t0), NOTE, 2048, False, False, True, lang="vi",
               no_repeat=True,  # an identical repeated read is answered with its first result
               repass=repass)


def predict_one(item: dict, m: Models, split: str, tools: dict, apps: dict) -> dict:
    """One sample -> its submission line; shared by predict() and predict_notebook.ipynb."""
    from zaic_tools import ToolEnv
    t1 = time.perf_counter()
    env = ToolEnv(split, item["id"], root=ROOT)  # exactly one ToolEnv per sample
    try:
        run_agent(item, env, tools, apps, m, split, t1)
    except TimeoutError:  # the BUDGET_S sample budget: expected, the calls made so far stand
        print(f"{item['id']}: sample budget spent, calls so far kept", file=sys.stderr, flush=True)
    except Exception as e:  # noqa: BLE001 - a failed sample still gets its line (the calls made so far)
        print(f"{item['id']}: {e!r}", file=sys.stderr, flush=True)
    ms = int((time.perf_counter() - t1) * 1000)
    return {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash(), "time": ms}


def predict(cases: list[dict], m: Models, split: str, out: Path) -> None:
    (tools, apps), t_all = catalog(split), time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in cases:
            f.write(json.dumps(predict_one(item, m, split, tools, apps), ensure_ascii=False) + "\n")
            f.flush()
    total = int((time.perf_counter() - t_all) * 1000)
    print(f"predict: {len(cases)} mẫu, {total} ms, trung bình {total // max(len(cases), 1)} ms/mẫu", flush=True)


def main() -> None:
    seed_everything()
    m = load()
    split = find_split()
    sys.path.insert(0, str(ROOT / split))  # zaic_tools of the mounted split, never a copy in the image
    try:
        predict(read_cases(split), m, split, RESULT / "submission.jsonl")
    finally:
        m.close()


if __name__ == "__main__":
    main()
