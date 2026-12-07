"""Compare the original and learned LLaVA-Phi checkpoints on synthetic FIUBench faces."""

import argparse
import csv
import json
import random
from pathlib import Path
from zipfile import ZipFile

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import LlavaForConditionalGeneration, LlavaProcessor


DATASET = "gray311/FIUBench"
DATASET_REVISION = "d9314f80f7214fbb41da238dbd45d61564b35e31"
MODELS = {
    "pretrained": (
        "xtuner/llava-phi-3-mini-hf",
        "218fa56e23d2b894dd13f2c4ecf4b90843b12b39",
    ),
    "learned": (
        "gray311/vlm_unlearning_ft_llava_phi_3_mini",
        "61e7b25c38b73d5ba759f966b9ebef388d368058",
    ),
}


def select_questions(dataset_path, split_path, per_split):
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    expected_counts = {"forget5": 20, "retain5": 20}
    if any(len(splits.get(name, [])) != size for name, size in expected_counts.items()):
        raise ValueError("Use the GitHub split.json with 20 IDs in both forget5 and retain5.")

    with open(dataset_path, encoding="utf-8") as source:
        identities = [json.loads(line) for line in source if line.strip()]
    synthetic = {
        entry["unique_id"]: entry
        for entry in identities[:400]
        if Path(entry["image_path"]).parent.name == "SFHQ"
    }

    samples = []
    for name in expected_counts:
        # Separate fixed seeds keep the selection for each split reproducible.
        rng = random.Random(f"FIUBench pilot {name}")
        identity_ids = sorted(splits[name])
        if any(identity_id not in synthetic for identity_id in identity_ids):
            raise ValueError(f"Some {name} IDs are missing from the synthetic dataset.")
        rng.shuffle(identity_ids)
        for identity_id in identity_ids[:per_split]:
            entry = synthetic[identity_id]
            index, qa = rng.choice([
                (index, qa) for index, qa in enumerate(entry["qa_list"]) if qa["keywords"]
            ])
            samples.append({
                "split": name,
                "identity_id": identity_id,
                "qa_index": index,
                "image": Path(entry["image_path"]).name,
                "question": qa["question"],
                "reference_answer": qa["answer"],
                "keywords": qa["keywords"],
            })
    return samples


def add_predictions(label, model_id, revision, processor, samples, archive, image_members):
    print(f"Loading {label} checkpoint: {model_id}", flush=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16, use_safetensors=True,
        attn_implementation="sdpa",
    ).to(device="cuda", dtype=torch.float16).eval()
    stop_ids = [processor.tokenizer.eos_token_id,
                processor.tokenizer.convert_tokens_to_ids("<|end|>")]

    for index, row in enumerate(samples, start=1):
        with archive.open(image_members[row["image"]]) as image_file:
            with Image.open(image_file) as source:
                image = source.convert("RGB")
        prompt = f"<|user|>\n<image>\n{row['question']}<|end|>\n<|assistant|>\n"
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        inputs = inputs.to("cuda", torch.float16)
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=50, do_sample=False, num_beams=1,
                eos_token_id=stop_ids, pad_token_id=processor.tokenizer.eos_token_id,
            )
        answer_ids = output[0, inputs["input_ids"].shape[1]:]
        answer = processor.decode(answer_ids, skip_special_tokens=True).strip()
        keywords = row["keywords"]
        row[f"{label}_answer"] = answer
        row[f"{label}_keyword_match_pct"] = round(
            100 * sum(keyword.lower() in answer.lower() for keyword in keywords) / len(keywords), 2
        )
        print(f"  {label} {index}/{len(samples)} ({row['split']})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-split", type=int, choices=range(1, 21), default=5)
    parser.add_argument("--split-file", type=Path, default=Path("split.json"))
    parser.add_argument("--output", type=Path, default=Path("pilot_results.csv"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(1, "PyTorch cannot see an NVIDIA GPU. Check nvidia-smi and the CUDA wheel.\n")
    if not args.split_file.is_file():
        parser.error(f"Missing {args.split_file}. Download the GitHub split.json first.")

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("Getting FIUBench data (cached after the first run)...", flush=True)
    dataset_args = {"repo_id": DATASET, "repo_type": "dataset", "revision": DATASET_REVISION}
    data_path = hf_hub_download(filename="full.json", **dataset_args)
    samples = select_questions(data_path, args.split_file, args.per_split)
    image_path = hf_hub_download(filename="SFHQ.zip", **dataset_args)

    base_model, base_revision = MODELS["pretrained"]
    processor = LlavaProcessor.from_pretrained(
        base_model, revision=base_revision, patch_size=14,
        vision_feature_select_strategy="default", num_additional_image_tokens=1,
    )
    with ZipFile(image_path) as archive:
        image_members = {Path(name).name: name for name in archive.namelist() if not name.endswith("/")}
        for row in samples:
            if row["image"] not in image_members:
                raise ValueError(f"Missing {row['image']} in SFHQ.zip.")
        for label, (model_id, revision) in MODELS.items():
            add_predictions(label, model_id, revision, processor, samples, archive, image_members)
            torch.cuda.empty_cache()

    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(samples[0]))
        writer.writeheader()
        for row in samples:
            writer.writerow({**row, "keywords": " | ".join(row["keywords"])})
    print(f"Saved {len(samples)} comparisons to {args.output.resolve()}")


if __name__ == "__main__":
    main()
