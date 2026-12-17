# 复现八卡数学推理训练

[English](REPRODUCE.md) | [简体中文](REPRODUCE.zh-CN.md)

仅做评测的节点可直接跳到[离线评测](#离线评测)。

在训练节点上，按[项目说明](README.zh-CN.md)安装环境并下载模型和 Boba。每次新开 Bash 终端，都从 Hub 根目录依次[注册扩展](README.zh-CN.md#注册扩展与-cpu-测试)、[设置 GPU 测试与训练路径](README.zh-CN.md#gpu-测试与训练路径)、[定义 `GSPO_RUN`](README.zh-CN.md#训练与断点恢复)。已有筛选后的 `train.jsonl` 可直接[训练 200 轮](#训练-200-轮)或单独[验证断点恢复](#训练与恢复)。

## 筛选 Boba 训练集

训练样本全部来自 [`AReaL-boba-106k.jsonl`](README.zh-CN.md#首次下载模型和数据)。以下命令下载 [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) 和 [AIME 2024](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024)，仅用这 530 道评测题的题面筛除 Boba 中的相同或近似题目。

```bash
hf download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset \
  --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --local-dir "$GSPO_WORK/data"
hf download Maxwell-Jia/AIME_2024 aime_2024_problems.parquet --repo-type dataset \
  --revision 8d88b2876a82a080e2f172cc9b25d0d9d2cb4792 --local-dir "$GSPO_WORK/data"
```

脚本保留 Boba 的原始提示和行序，只在比对时规范化题面。近似匹配时，脚本将题面切成长度为 9 的字符片段，去重后计算 Dice 相似度，阈值为 0.80。Boba 题面至少要有 30 个不同片段才做近似匹配。

运行下列命令重新生成 `train.jsonl` 并核对 SHA-256。脚本会覆盖 `$GSPO_TRAIN_JSONL`。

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

原始数据有 106,109 行。筛选排除了与评测题完全匹配的 8 行、高度相似的 19 行、重复的 15,537 行、答案为空的 688 行和提示超过 1,024 个 token 的 60 行。预期保留 **89,797** 行。

## 训练 200 轮

请独占一个配备 8 张 A800 80 GB 的节点。`actor,rollout,reward: all` 让三个组件共用全部可见 GPU。为 4 份检查点预留约 120 GiB。先检查配置，记下输出的 `run200` 路径。

```bash
run200=$(mktemp -d "$GSPO_WORK/long-XXXXXX")
echo "run200=$run200" >&2
GSPO_200=("${GSPO_RUN[@]}" "runner.output_dir=$run200"
  runner.max_steps=200 runner.save_interval=50 runner.resume_dir=null)
"${GSPO_200[@]}" --cfg job --resolve
```

确认 `max_steps: 200`、`save_interval: 50` 和 `resume_dir: null` 后，在同一个终端启动训练。

```bash
(
  set -eu
  for path in "$GSPO_MODEL_PATH/config.json" "$GSPO_TRAIN_JSONL"; do
    test -s "$path" || { echo "Missing or empty file: $path" >&2; exit 1; }
  done
  "${GSPO_200[@]}"
)
```

第 200 轮结束后，检查 `$run200/gspo-token-math-fsdp/checkpoints/global_step_200` 下的 `data/data.pt` 和 `actor/model_state_dict/full_weights.pt`。

## 导出第 200 轮的 BF16 权重

在 RLinf 环境中用 CPU 转换 FSDP 保存的完整权重，并复制原模型的配置和分词器。若已换终端，先将 `run200` 设为训练时记录的目录。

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

脚本应在 `$run200/step200-bf16` 下写入包含 339 个张量的 `model.safetensors`。

## 离线评测

每次新开评测终端，先把 `GSPO_WORK` 设为可写的工作目录，`GSPO_MODEL_PATH` 设为原始模型目录，`run200` 设为包含 `step200-bf16` 的目录。换节点后，确保两个模型目录在本机都可读。

每个 `GSPO_WORK` 目录只需运行一次以下命令，用 Git 和 uv 安装 [LLMEvalKit 的评测依赖](https://github.com/RLinf/LLMEvalKit/tree/c0148580dbe46bc7dc82bef57e4f3f3062ead17e/evaluation)。AIME 2024 使用套件自带的题目。若本地的 MATH-500 文件缺失或为空，脚本会用 `eval-venv/bin/hf` 下载。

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

每个进程用一张卡处理一组题目。在每个终端中，将 `CUDA_VISIBLE_DEVICES` 设为分配给你的 GPU 列表，用逗号分隔，再定义以下函数。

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

按评测集选择下方对应的一组命令。每次调用都会将判分记录写入新目录，Avg@k 计入所有回答。

AIME 2024 使用 8 张 A800，每个模型应生成 960 条回答。

```bash
evaluate_checkpoint aime24 "${GSPO_MODEL_PATH:?}"
evaluate_checkpoint aime24 "${run200:?}/step200-bf16"
```

MATH-500 使用 4 张 A100，每个模型应生成 4,000 条回答。

```bash
evaluate_checkpoint math "${GSPO_MODEL_PATH:?}"
evaluate_checkpoint math "${run200:?}/step200-bf16"
```

## 训练与恢复

这是独立的断点恢复验证。使用相同的八卡配置和训练集，为两份检查点预留约 60 GiB。先运行 10 轮，记下输出的 `run` 路径。

```bash
run=$(mktemp -d "${GSPO_WORK:?}/ten-XXXXXX")
echo "run=$run"
"${GSPO_RUN[@]}" "runner.output_dir=${run:?}" \
  runner.max_steps=10 runner.save_interval=10 runner.resume_dir=null
```

若换了终端，先按[页首说明](#复现八卡数学推理训练)重新注册扩展、设置路径并定义 `GSPO_RUN`，再将 `run` 设为刚才记录的目录。

训练正常退出后，检查 actor 和数据读取状态。另起进程恢复训练，结果写入新目录。`runner.max_steps` 表示累计轮数，设为 11 即再跑一轮。

```bash
ckpt="${run:?}/gspo-token-math-fsdp/checkpoints/global_step_10" &&
  test -s "$ckpt/data/data.pt" &&
  test -s "$ckpt/actor/dcp_checkpoint/.metadata" &&
  resume=$(mktemp -d "${GSPO_WORK:?}/resume-XXXXXX") &&
  "${GSPO_RUN[@]}" "runner.output_dir=$resume" \
  runner.max_steps=11 runner.save_interval=1 "runner.resume_dir=$ckpt"
```

日志应先出现 `Setting global step to 10`，随后出现 `Step limit given by max_steps=11 reached`。恢复后的检查点位于 `"$resume/gspo-token-math-fsdp/checkpoints/global_step_11"`。

### 恢复结果

| 指标                       | 前 10 轮 | 恢复后 1 轮 |
| -------------------------- | -------: | ----------: |
| 回答数                     |    1,280 |         128 |
| 梯度非零的更新次数         |  20 / 20 |       2 / 2 |
| 第一个小批次的平均裁剪比例 |       0% |          0% |
| 第二个小批次的平均裁剪比例 |   10.94% |      11.77% |
| 339 个参数状态的 Adam 步数 |       20 |          22 |

RLinf `b5527871` 在最后一轮写入 TensorBoard 前就返回了。使用原生启动器时，前 20 次更新中有 18 次写入 TensorBoard。续训只跑一轮，因此没有写入新的标量，请用日志和第 11 轮的检查点确认恢复成功。实测时在驱动进程返回前额外记录了指标，与 TensorBoard 重叠的 261 个标量均在容差内一致。

恢复后首批 16 个训练样本的行号均与检查点中的数据读取状态吻合。对比两份检查点，全部 339 个模型张量均发生变化，说明续训后优化器继续更新了权重。
