# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Paired, deterministic math diagnostic on disjoint rows of the training corpus."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from rlinf.algorithms.rewards.math import MathReward
from transformers import AutoModelForCausalLM, AutoTokenizer


def arguments():
    parser = argparse.ArgumentParser()
    for name in ("model", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    return parser.parse_args()


def select_rows(path, tokenizer):
    seen = set()
    rows = []
    with path.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            prompt = row["prompt"]
            digest = hashlib.sha256(" ".join(prompt.split()).encode()).hexdigest()
            if i < 256:
                seen.add(digest)
            if i < 5000 or digest in seen or len(tokenizer.encode(prompt)) > 512:
                continue
            seen.add(digest)
            rows.append((i, digest, row))
            if len(rows) == 32:
                return rows
    raise ValueError("Insufficient distinct held-out questions")


def load_model(path, checkpoint):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    if checkpoint:
        storage = checkpoint / "actor/dcp_checkpoint"
        metadata = dcp.FileSystemReader(storage).read_metadata().state_dict_metadata
        prefix = "fsdp_checkpoint.model."
        weights = {
            key: torch.empty(value.size, dtype=value.properties.dtype)
            for key, value in metadata.items()
            if key.startswith(prefix)
        }
        if not weights:
            raise ValueError("Checkpoint contains no model weights")
        dcp.load(weights, checkpoint_id=storage)
        state = {key[len(prefix) :]: value for key, value in weights.items()}
        model.load_state_dict(state, strict=True)
    return model.eval().cuda()


def main():
    args = arguments()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = select_rows(args.dataset, tokenizer)
    model = load_model(args.model, args.checkpoint)
    scorer = MathReward({})
    results = []
    for offset in range(0, len(rows), 16):
        batch = rows[offset : offset + 16]
        inputs = tokenizer(
            [row["prompt"] for _, _, row in batch], padding=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=1024,
                pad_token_id=tokenizer.pad_token_id,
            )
        responses = tokenizer.batch_decode(
            generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        scores = scorer.get_reward(responses, [row["solutions"] for _, _, row in batch])
        for (index, digest, _), score, response in zip(batch, scores, responses):
            results.append(
                {
                    "row": index,
                    "prompt_sha256": digest,
                    "reward": score,
                    "correct": score == 1,
                    "response": response,
                }
            )
        print(f"Scored {len(results)} questions", flush=True)
    report = {
        "n": len(results),
        "correct": sum(x["correct"] for x in results),
        "greedy": True,
        "max_new_tokens": 1024,
        "samples": results,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(report["correct"], "/", report["n"], flush=True)


if __name__ == "__main__":
    main()
