from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

from hw.constants import CHOICES

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, ViTModel

from hw.constants import IMAGE_TOKEN
from hw.dataset import MathVQADataset
from hw.model import MathVLM, ModelConfig
from hw.processor import MathVLMProcessor, ProcessorConfig


def normalize_text(text: str) -> str:
    """Simple normalization for free-form answers."""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_mc_answer(text: str, choices: tuple[str, ...] = CHOICES) -> str | None:
    """Extract multiple-choice answer letter from model output.

    TODO:
        Handle cases like:
            "A"
            "(B)"
            "Answer: C"
            "The correct answer is D."
    """
    text = text.upper()

    for ch in ".,:;!?()[]{}-+-%":
        text = text.replace(ch, " ")
    
    words = text.split()

    for w in words:
        if w in choices:
            return w
    return None


def build_benchmark_prompt(question: str, options: list[str]) -> str:
    """Build prompt for multiple-choice visual math evaluation."""
    options_text = "\n".join(options)
    return (
        "Реши визуально-математическую задачу. "
        "Выбери один вариант ответа и в конце напиши только букву.\n\n"
        f"Вопрос: {question}\n"
        f"Варианты:\n{options_text}\n"
        "Ответ:"
    )


def compute_accuracy(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute overall and per-subject accuracy from prediction rows."""
    if not rows:
        return {"overall": 0.0}

    total = len(rows)
    correct = sum(int(r.get("prediction") == r.get("answer")) for r in rows)
    metrics = {"overall": correct / total}

    subjects = sorted({r.get("subject", "unknown") for r in rows})
    for subject in subjects:
        sub_rows = [r for r in rows if r.get("subject", "unknown") == subject]
        sub_correct = sum(int(r.get("prediction") == r.get("answer")) for r in sub_rows)
        metrics[f"subject/{subject}"] = sub_correct / max(1, len(sub_rows))
    return metrics


def run_benchmark(config: dict[str, Any], toy: bool = False) -> dict[str, float]:
    """Run evaluation loop.

    TODO:
        - load eval dataset;
        - build prompts;
        - call model.generate;
        - parse answers;
        - write predictions if output_path is provided;
        - return metrics.
    """
 
    data_cfg = config["data"]
    model_cfg = config["model"]
    proc_cfg = config["processor"]
    infer_cfg = config["inference"]

    device = torch.device(infer_cfg["device"])

    dtype = torch.float32

    max_samples = data_cfg["max_samples"]
    if toy:
        max_samples = 8 if max_samples is None else min(max_samples, 8)

    ds = MathVQADataset(
        data_cfg["eval_manifest"],
        split=data_cfg["split"],
        max_samples=max_samples,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["language_model"])

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.add_special_tokens({
        "additional_special_tokens": [IMAGE_TOKEN],
    })

    image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)

    vision_encoder = ViTModel.from_pretrained(
        model_cfg["vision_encoder"],
        dtype=dtype,
    )

    language_model = AutoModelForCausalLM.from_pretrained(
        model_cfg["language_model"],
        dtype=dtype,
    )

    language_model.resize_token_embeddings(len(tokenizer))

    processor = MathVLMProcessor(
        tokenizer=tokenizer,
        config=ProcessorConfig(
            image_size=proc_cfg["image_size"],
            num_tiles=proc_cfg["num_tiles"],
            num_image_tokens=proc_cfg["num_image_tokens"],
            max_length=proc_cfg["max_length"],
            ignore_index=proc_cfg["ignore_index"],
        ),
    )

    vlm_cfg = ModelConfig(
        vision_hidden_size=vision_encoder.config.hidden_size,
        text_hidden_size=language_model.config.hidden_size,
        num_image_tokens=proc_cfg["num_image_tokens"],
        image_token_id=image_token_id,
    )

    model = MathVLM(
        vision_encoder=vision_encoder,
        language_model=language_model,
        config=vlm_cfg,
    )

    adapter_path = model_cfg["adapter_path"]
    state = torch.load(adapter_path, map_location=device)
    model.adapter.load_state_dict(state)

    model.to(device)
    model.eval()

    rows = []
    max_new_tokens = int(infer_cfg.get("max_new_tokens", 8))

    for sample in ds:
        image_tokens = " ".join([IMAGE_TOKEN] * proc_cfg["num_image_tokens"])
        prompt = image_tokens + "\n" + build_benchmark_prompt(
            sample.question,
            sample.options,
        )

        input_ids = tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )

        input_ids = input_ids[:proc_cfg["max_length"]]
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

        pixel_values = processor.preprocess_image(sample.image)
        pixel_values = pixel_values.unsqueeze(0).to(device=device, dtype=dtype)

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
        }

        out_ids = model.generate(
            batch,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
        )

        text = tokenizer.decode(
            out_ids[0],
            skip_special_tokens=True,
        )

        pred = parse_mc_answer(text)

        rows.append({
            "id": sample.id,
            "prediction": pred,
            "answer": sample.answer,
            "raw_output": text,
            "subject": sample.subject,
            "source": sample.source,
        })

    output_path = Path(infer_cfg["output_path"])


    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return compute_accuracy(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    metrics = run_benchmark(config, toy=args.toy)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
