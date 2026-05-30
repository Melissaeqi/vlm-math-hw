from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, ViTModel

from hw.constants import IMAGE_TOKEN
from hw.dataset import MathVQADataset
from hw.model import MathVLM, ModelConfig
from hw.processor import MathVLMProcessor, ProcessorConfig


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_step(model: torch.nn.Module, batch: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer) -> float:
    """Run one optimization step and return scalar loss.

    TODO:
        - model.train();
        - forward;
        - ensure finite loss;
        - backward;
        - optimizer.step();
        - optimizer.zero_grad();
    """
    model.train()
    optimizer.zero_grad()
    
    out = model(batch)
    
    loss = out["loss"]
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    return float(loss.item())
        


def run_training(config: dict[str, Any], fast_train: bool = False) -> None:
    """Main training entry point.

    TODO:
        - instantiate dataset, processor, model;
        - create DataLoader;
        - support max_steps and fast_train;
        - save adapter/checkpoint if configured.
    """

    data_cfg = config["data"]
    model_cfg = config["model"]
    proc_cfg = config["processor"]
    trainer_cfg = config["trainer"]

    device = torch.device(trainer_cfg["device"])

    dtype = torch.float32

    max_samples = data_cfg.get("max_samples")
    
    if fast_train:
        max_samples = min(max_samples, 8)

    ds = MathVQADataset(
        data_cfg["train_manifest"],
        split=data_cfg.get("split", "train"),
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
        torch_dtype=dtype,
    )

    language_model = AutoModelForCausalLM.from_pretrained(
        model_cfg["language_model"],
        torch_dtype=dtype,
    )

    language_model.resize_token_embeddings(len(tokenizer))

    processor = MathVLMProcessor(
        tokenizer=tokenizer,
        config=ProcessorConfig(
            image_size=proc_cfg.get("image_size", 224),
            num_tiles=proc_cfg.get("num_tiles", 1),
            tile_overlap=proc_cfg.get("tile_overlap", 0.0),
            num_image_tokens=proc_cfg.get("num_image_tokens", 49),
            max_length=proc_cfg.get("max_length", 384),
            ignore_index=proc_cfg.get("ignore_index", -100),
        ),
    )

    vlm_cfg = ModelConfig(
        vision_hidden_size=vision_encoder.config.hidden_size,
        text_hidden_size=language_model.config.hidden_size,
        num_image_tokens=proc_cfg.get("num_image_tokens", 49),
        image_token_id=image_token_id,
    )

    model = MathVLM(
        vision_encoder=vision_encoder,
        language_model=language_model,
        config=vlm_cfg,
    )

    if model_cfg.get("freeze_vision", True):
        for p in model.vision_encoder.parameters():
            p.requires_grad = False

    if model_cfg.get("freeze_llm", True):
        for p in model.language_model.parameters():
            p.requires_grad = False

    model.to(device)

    loader = DataLoader(
        ds,
        batch_size=trainer_cfg.get("local_batch_size", 1),
        shuffle=True,
        num_workers=trainer_cfg.get("num_workers", 0),
        collate_fn=lambda samples: processor.collate([
            {**processor.tokenize_sample(sample),
            "pixel_values": processor.preprocess_image(sample.image)}
            for sample in samples]),
    )

    params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        params,
        lr=trainer_cfg.get("learning_rate", 5e-4),
        weight_decay=trainer_cfg.get("weight_decay", 0.0),
    )

    max_steps = int(trainer_cfg.get("max_steps", 3))
    if fast_train:
        max_steps = min(max_steps, 3)

    epochs = int(trainer_cfg.get("num_train_epochs", 1))
    step = 0

    for _ in range(epochs):
        for batch in loader:
            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            batch["input_ids"] = batch["input_ids"]
            batch["attention_mask"] = batch["attention_mask"]
            batch["labels"] = batch["labels"]
            batch["pixel_values"] = batch["pixel_values"]

            loss = train_one_step(model, batch, optimizer)

            step += 1
            print("step:", step, "loss:", loss)

            if step >= max_steps:
                break
        
        if step >= max_steps:
            break
        
    save_path = trainer_cfg["save_checkpoint_path"]

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.adapter.state_dict(), save_path)
    
        


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fast-train", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config.get("seed", 42)))
    run_training(config, fast_train=args.fast_train)



if __name__ == "__main__":
    main()
