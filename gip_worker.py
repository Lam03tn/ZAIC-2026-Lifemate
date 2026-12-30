"""Gipformer (zipformer RNN-T, icefall) as a persistent subprocess of predict.py, run by /work/gipenv/bin/python (torch 2.8 + k2).
Protocol on stdout: "READY" once, then per stdin line (JSON list of wav paths) one JSON list of transcripts (upper case, as trained).
kaldifeat fbank 80 bins on GPU, greedy RNN-T search.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ICE, MD = CODE / "gip/icefall", CODE / "models/gip"
out, sys.stdout = sys.stdout, sys.stderr  # icefall imports may print: keep stdout for the protocol
sys.path += [str(ICE), str(ICE / "egs/librispeech/ASR/zipformer")]

import kaldifeat  # noqa: E402
import sentencepiece as spm  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import train  # noqa: E402
from beam_search import greedy_search_batch  # noqa: E402
from torch.nn.utils.rnn import pad_sequence  # noqa: E402
from train import add_model_arguments, get_model, get_params  # noqa: E402

train.get_env_info = lambda: {}  # logging metadata only; it resolves the hostname, which fails offline
torch.manual_seed(int(os.environ.get("SEED", 42)))
dev = torch.device("cuda")
params = get_params()
p = argparse.ArgumentParser()
add_model_arguments(p)
p.add_argument("--context-size", type=int, default=2)
params.update(vars(p.parse_args([])))
params.update(blank_id=0, unk_id=2, vocab_size=sum(1 for l in open(MD / "tokens.txt", encoding="utf-8") if l.strip()))
model = get_model(params)
ck = torch.load(MD / "model.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck.get("model", ck), strict=False)
model.to(dev).eval()
sp = spm.SentencePieceProcessor(model_file=str(MD / "bpe.model"))
opts = kaldifeat.FbankOptions()
opts.device, opts.frame_opts.dither, opts.frame_opts.snip_edges, opts.frame_opts.samp_freq = dev, 0, False, 16000
opts.mel_opts.num_bins, opts.mel_opts.high_freq = 80, -400
fbank = kaldifeat.Fbank(opts)

print("READY", file=out, flush=True)
for line in sys.stdin:
    paths = json.loads(line)
    with torch.inference_mode():
        f = fbank([torch.from_numpy(sf.read(q, dtype="float32")[0]).to(dev) for q in paths])
        x = pad_sequence(f, batch_first=True, padding_value=math.log(1e-10))
        enc, enc_lens = model.forward_encoder(x, torch.tensor([len(t) for t in f], device=dev))
        texts = sp.decode(greedy_search_batch(model=model, encoder_out=enc, encoder_out_lens=enc_lens))
    print(json.dumps(texts, ensure_ascii=False), file=out, flush=True)
