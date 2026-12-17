# Reproduce the eight-GPU math run

[English](REPRODUCE.md) | [简体中文](REPRODUCE.zh-CN.md)

On an evaluation-only node, go straight to [offline evaluation](#offline-evaluation).

On the training node, follow the [project setup](README.md) to install RLinf and download the model and Boba once. In each Bash shell at the Hub root, [register the extension](README.md#register-and-check-on-cpu), [set the GPU and training paths](README.md#gpu-and-training-paths) and [define `GSPO_RUN`](README.md#training-and-checkpoint-recovery). If you already have the filtered `train.jsonl`, skip to [200 rollouts](#train-for-200-rollouts) or the separate [recovery check](#train-and-resume).

## Filter the Boba training set

All training examples come from [`AReaL-boba-106k.jsonl`](README.md#download-the-model-and-data-once). Download [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and [AIME 2024](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024) below. The filter uses only their 530 problem statements to remove exact and near matches from Boba.

```bash
hf download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset \
  --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --local-dir "$GSPO_WORK/data"
hf download Maxwell-Jia/AIME_2024 aime_2024_problems.parquet --repo-type dataset \
  --revision 8d88b2876a82a080e2f172cc9b25d0d9d2cb4792 --local-dir "$GSPO_WORK/data"
```

The filter preserves Boba's original prompts and row order. It normalizes problem text only for comparison. For near matches, it computes Dice similarity over sets of 9-character substrings with a threshold of 0.80. This check applies to Boba problems with at least 30 distinct substrings.

Run this block to rebuild `train.jsonl` and verify its SHA-256. It overwrites `$GSPO_TRAIN_JSONL`.

```bash
python - <<'PY'
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

out = Path(os.environ["GSPO_TRAIN_JSONL"])
data = out.parent

def key(s):
    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r"\\(?:left|right)(?![a-zA-Z])|\\[,;! ]|\$|\\[()[\]]", "", s)
    return re.sub(r"\s+", "", s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")).rstrip(".")

def grams(s):
    s = s.lower()
    return {s[i:i+9] for i in range(len(s) - 8)}

hold = {key(json.loads(line)["problem"]) for line in (data / "test.jsonl").open()}
hold.update(key(x["Problem"]) for x in pq.read_table(data / "aime_2024_problems.parquet").to_pylist())
assert len(hold) == 530
index = defaultdict(list)
sizes = {}
for q in hold:
    parts = grams(q)
    sizes[q] = len(parts)
    for part in parts:
        index[part].append(q)

def overlaps(q):
    if q in hold:
        return True
    parts = grams(q)
    if len(parts) < 30:
        return False
    hits = Counter(t for part in parts for t in index.get(part, ()))
    return any(10 * n >= 4 * (len(parts) + sizes[t]) for t, n in hits.items())

seen, ids, rows = set(), set(), []
for line in (data / "AReaL-boba-106k.jsonl").open():
    x = json.loads(line)
    q = key(x["prompt"].split("<｜User｜>")[-1].rsplit("Please reason step by step", 1)[0])
    if q in seen or x["query_id"] in ids or x["solutions"][0].strip() in ("", r"\boxed{}"):
        continue
    if not overlaps(q):
        seen.add(q)
        ids.add(x["query_id"])
        rows.append(x)

tok = AutoTokenizer.from_pretrained(os.environ["GSPO_MODEL_PATH"], use_fast=False, local_files_only=True)
with out.open("w", encoding="utf-8") as f:
    for start in range(0, len(rows), 512):
        batch = rows[start:start+512]
        tokens = tok([x["prompt"] for x in batch], truncation=False, padding=False)["input_ids"]
        for row, seq in zip(batch, tokens):
            if len(seq) <= 1024:
                print(json.dumps(row, ensure_ascii=False), file=f)
digest = hashlib.sha256(out.read_bytes()).hexdigest()
assert digest == "df83a1edf38950d355209bd6b0ff9cf3c4e2c019ef7602a4d62431ab2e6089c7", digest
print(sum(1 for _ in out.open()), digest)
PY
```

Of 106,109 rows, the filter excluded 8 exact and 19 near matches to held-out problems, 15,537 duplicates, 688 empty answers and 60 prompts over 1,024 tokens. Expect **89,797** rows.

## Train for 200 rollouts

Use a dedicated node with 8 A800 80 GB GPUs. The `actor,rollout,reward: all` placement shares all visible GPUs across the three components. Allow about 120 GiB for four checkpoints. Check the config and record the printed `run200` path.

```bash
run200=$(mktemp -d "$GSPO_WORK/long-XXXXXX")
echo "run200=$run200" >&2
GSPO_200=("${GSPO_RUN[@]}" "runner.output_dir=$run200"
  runner.max_steps=200 runner.save_interval=50 runner.resume_dir=null)
"${GSPO_200[@]}" --cfg job --resolve
```

Check for `max_steps: 200`, `save_interval: 50` and `resume_dir: null`. Start training in the same shell.

```bash
(
  set -eu
  for path in "$GSPO_MODEL_PATH/config.json" "$GSPO_TRAIN_JSONL"; do
    test -s "$path" || { echo "Missing or empty file: $path" >&2; exit 1; }
  done
  "${GSPO_200[@]}"
)
```

After step 200, check for `data/data.pt` and `actor/model_state_dict/full_weights.pt` under `$run200/gspo-token-math-fsdp/checkpoints/global_step_200`.

## Export step 200 to BF16

Use the RLinf environment to convert the full FSDP weights on CPU and copy the original model config and tokenizer. In a new shell, set `run200` to the training directory you recorded.

```bash
python - "${run200:?}" "${GSPO_MODEL_PATH:?}" <<'PY'
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

run, model = map(Path, sys.argv[1:])
ckpt = run / "gspo-token-math-fsdp/checkpoints/global_step_200"
state = torch.load(ckpt / "actor/model_state_dict/full_weights.pt",
                   map_location="cpu", weights_only=True, mmap=True)
weights = {k: v.bfloat16().contiguous() for k, v in state.items()}
assert len(weights) == 339 and all(torch.isfinite(t).all() for t in weights.values())
out = run / "step200-bf16"
out.mkdir()
for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json"):
    shutil.copyfile(model / name, out / name)
save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
print(out, len(weights))
PY
```

Expect a `model.safetensors` file with 339 tensors in `$run200/step200-bf16`.

## Offline evaluation

In each evaluation shell, set `GSPO_WORK` to a writable directory, `GSPO_MODEL_PATH` to the original model directory and `run200` to the directory containing `step200-bf16`. Make sure both models are accessible on that node.

Run this block once per `GSPO_WORK` directory to install the [LLMEvalKit evaluation dependencies](https://github.com/RLinf/LLMEvalKit/tree/c0148580dbe46bc7dc82bef57e4f3f3062ead17e/evaluation) with Git and uv. It uses the bundled AIME 2024 questions and downloads MATH-500 with `eval-venv/bin/hf` if the local file is missing or empty.

```bash
(
  set -eu
  kit="${GSPO_WORK:?}/LLMEvalKit"
  git clone https://github.com/RLinf/LLMEvalKit.git "$kit"
  git -C "$kit" checkout --detach c0148580dbe46bc7dc82bef57e4f3f3062ead17e
  uv venv --python 3.10 "$GSPO_WORK/eval-venv"
  uv --no-config pip install --python "$GSPO_WORK/eval-venv/bin/python" \
    vllm==0.11.0 transformers==4.57.1 datasets==3.6.0 rlinf-latex2sympy2==1.9.0 \
    word2number==1.1 Pebble==5.1.3 timeout-decorator==0.5.0 numpy==2.2.0 \
    openai==2.6.1 mistral-common==1.8.5 xgrammar==0.1.25 'setuptools<81'
  mkdir -p "$GSPO_WORK/data" "$GSPO_WORK/eval-data/"{aime24,math}
  if ! test -s "$GSPO_WORK/data/test.jsonl"; then
    "$GSPO_WORK/eval-venv/bin/hf" download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset \
      --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --local-dir "$GSPO_WORK/data"
  fi
  cp "$kit/evaluation/data/aime24/test.jsonl" "$GSPO_WORK/eval-data/aime24/"
  cp "$GSPO_WORK/data/test.jsonl" "$GSPO_WORK/eval-data/math/"
)
```

Each process runs one question shard on one GPU. In each shell, set `CUDA_VISIBLE_DEVICES` to the comma-separated list of GPUs allocated to you, then define this function.

```bash
evaluate_checkpoint() (
  set -eu
  for path in "$2/config.json" "${GSPO_WORK:?}/eval-data/$1/test.jsonl"; do
    test -s "$path" || { echo "Missing or empty file: $path" >&2; exit 1; }
  done
  IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:?}"
  case "$1" in
    aime24) k=32; bounds=(0 4 8 12 16 20 24 27 30) ;;
    math)   k=8;  bounds=(0 125 250 375 500) ;;
    *) exit 2 ;;
  esac
  count=$((${#bounds[@]} - 1))
  test "${#gpus[@]}" -ge "$count" || { echo "Need $count visible GPUs" >&2; exit 1; }
  out=$(mktemp -d "$GSPO_WORK/$1-XXXXXX")
  echo "$2 -> $out"
  py="$GSPO_WORK/eval-venv/bin/python"
  export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
  pids=()
  for ((i=0; i<count; i++)); do
    mkdir "$out/$i"
    CUDA_VISIBLE_DEVICES="${gpus[i]}" "$py" "$GSPO_WORK/LLMEvalKit/evaluation/math_eval.py" \
      --model_name_or_path "$2" --data_names "$1" --data_dir "$GSPO_WORK/eval-data" \
      --output_dir "$out/$i" --split test --prompt_type r1-distilled-qwen \
      --num_test_sample -1 --seed 0 --temperature 0.6 --top_p 0.95 --n_sampling "$k" \
      --start "${bounds[i]}" --end "${bounds[i+1]}" --max_tokens_per_call 32768 \
      --use_vllm --save_outputs > "$out/$i/eval.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
  if ((status)); then echo "Check $out/*/eval.log" >&2; exit "$status"; fi
  "$py" - "$out" "$k" "${bounds[-1]}" <<'PY'
import json
import sys
from pathlib import Path

rows = [json.loads(line) for f in Path(sys.argv[1]).glob("*/*/*.jsonl") for line in f.open()]
assert sorted(r["idx"] for r in rows) == list(range(int(sys.argv[3])))
assert all(len(r["score"]) == int(sys.argv[2]) for r in rows)
scores = [s for r in rows for s in r["score"]]
print(f"Avg@{sys.argv[2]} = {sum(scores)}/{len(scores)} = {sum(scores)/len(scores):.2%}")
PY
)
```

Run the pair for your benchmark. Each call writes scores to a fresh directory. Avg@k includes all responses.

For AIME 2024, we used 8 A800 GPUs. Expect 960 responses per model.

```bash
evaluate_checkpoint aime24 "${GSPO_MODEL_PATH:?}"
evaluate_checkpoint aime24 "${run200:?}/step200-bf16"
```

For MATH-500, we used 4 A100 GPUs. Expect 4,000 responses per model.

```bash
evaluate_checkpoint math "${GSPO_MODEL_PATH:?}"
evaluate_checkpoint math "${run200:?}/step200-bf16"
```

## Train and resume

This separate recovery check uses the same eight-GPU setup and training split. Allow about 60 GiB for two checkpoints. Train for ten rollouts and record the printed `run` path.

```bash
run=$(mktemp -d "${GSPO_WORK:?}/ten-XXXXXX")
echo "run=$run"
"${GSPO_RUN[@]}" "runner.output_dir=${run:?}" \
  runner.max_steps=10 runner.save_interval=10 runner.resume_dir=null
```

If you switch shells, repeat the [setup at the top of this page](#reproduce-the-eight-gpu-math-run) to register the extension, set the paths and define `GSPO_RUN`. Then set `run` to the directory you recorded.

After the launcher exits successfully, verify that the actor and data state exist. Launch a separate process in a fresh output directory. `runner.max_steps` counts total rollouts, so 11 runs one more rollout.

```bash
ckpt="${run:?}/gspo-token-math-fsdp/checkpoints/global_step_10" &&
  test -s "$ckpt/data/data.pt" &&
  test -s "$ckpt/actor/dcp_checkpoint/.metadata" &&
  resume=$(mktemp -d "${GSPO_WORK:?}/resume-XXXXXX") &&
  "${GSPO_RUN[@]}" "runner.output_dir=$resume" \
  runner.max_steps=11 runner.save_interval=1 "runner.resume_dir=$ckpt"
```

Look for `Setting global step to 10` followed by `Step limit given by max_steps=11 reached`. The second checkpoint is under `"$resume/gspo-token-math-fsdp/checkpoints/global_step_11"`.

### Recovery results

| Measurement                           | Ten rollouts | Resumed rollout |
| ------------------------------------- | -----------: | --------------: |
| Responses                             |        1,280 |             128 |
| Updates with nonzero gradient         |      20 / 20 |           2 / 2 |
| Mean clip fraction, first minibatch   |           0% |              0% |
| Mean clip fraction, second minibatch  |       10.94% |          11.77% |
| Adam step across 339 parameter states |           20 |              22 |

RLinf at `b5527871` returns before logging the final rollout to TensorBoard. The stock launcher logs 18 of the first 20 updates and no scalars for the single resumed rollout. Use the log messages and step 11 checkpoint to verify recovery. We also captured metrics in the driver before it returned. All 261 overlapping scalars agreed with TensorBoard within tolerance.

The resumed batch matched all 16 indices from the saved data loader. All 339 model tensors changed between checkpoints. This verifies continued optimization.
