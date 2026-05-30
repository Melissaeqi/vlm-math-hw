from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
import numpy as np

from hw.constants import IMAGE_END_TOKEN, IMAGE_START_TOKEN, IMAGE_TOKEN, IGNORE_INDEX
from hw.dataset import MathVQASample


@dataclass
class ProcessorConfig:
    image_size: int = 224
    num_tiles: int = 1
    tile_overlap: float = 0.0
    num_image_tokens: int = 49
    max_length: int = 512
    ignore_index: int = IGNORE_INDEX


class MathVLMProcessor:
    """Builds model inputs from MathVQASample.

    The processor owns all text/image preprocessing that must be deterministic
    across train and inference.
    """

    def __init__(self, tokenizer: Any, config: ProcessorConfig | None = None) -> None:
        self.tokenizer = tokenizer
        self.config = config or ProcessorConfig()

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Convert image to tensor with shape [num_tiles, 3, image_size, image_size].

        TODO:
            - convert to RGB;
            - resize/crop/pad;
            - split into tiles if num_tiles > 1;
            - normalize to float tensor.
        """
        s = self.config.image_size
        n = self.config.num_tiles

        image = image.convert("RGB")

        k = int(np.ceil(np.sqrt(n)))
        image = image.resize((s * k, s * k))

        tiles = []

        for i in range(k):
            for j in range(k):
                if len(tiles) == n:
                    break

                tile = image.crop((j * s, i * s, (j + 1) * s, (i + 1) * s))
                x = np.array(tile)
                x = torch.tensor(x, dtype=torch.float32)
                x = x.permute(2, 0, 1) / 255.0
                tiles.append(x)

            if len(tiles) == n:
                break

        return torch.stack(tiles)

        

    def build_prompt(self, sample: MathVQASample, include_answer: bool) -> str:
        """Build a text prompt with visual special tokens and options.

        For training, include_answer=True should append the assistant answer.
        For inference, include_answer=False should stop before the answer.
        """
        image_tokens = " ".join([IMAGE_TOKEN] * self.config.num_image_tokens)
        options = "\n".join(sample.options)

        prompt = (
            image_tokens
            + "\nQuestion: "
            + sample.question
            + "\nOptions:\n"
            + options
            + "\nAnswer:"
        )

        if include_answer:
            prompt += " " + sample.answer

        return prompt

    def tokenize_sample(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        """Return input_ids, attention_mask and labels for one sample.

        labels must be IGNORE_INDEX for prompt tokens and real token ids only
        for the assistant answer.
        """
        prompt = self.build_prompt(sample, include_answer=False)

        answer = " " + sample.answer

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)

        answer_ids += [self.tokenizer.eos_token_id]
        
        input_ids = prompt_ids + answer_ids
        labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids

        input_ids = input_ids[:self.config.max_length]
        labels = labels[:self.config.max_length]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }
        

    def __call__(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        item = self.tokenize_sample(sample)
        item["pixel_values"] = self.preprocess_image(sample.image)
        return item

    def collate(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Pad text fields and stack pixel_values.

        TODO:
            - pad input_ids with tokenizer.pad_token_id;
            - pad attention_mask with 0;
            - pad labels with ignore_index;
            - stack pixel_values into [B, T, 3, H, W].
        """
        
        m = max(x["input_ids"].shape[0] for x in batch)

        ids = []
        masks = []
        labels = []
        pixels = []

        pad_id = self.tokenizer.pad_token_id

        for x in batch:
            n = m - x["input_ids"].shape[0]

            ids.append(torch.cat([
                x["input_ids"],
                torch.full((n,), pad_id),
            ]))

            masks.append(torch.cat([
                x["attention_mask"],
                torch.zeros(n,),
            ]))

            labels.append(torch.cat([
                x["labels"],
                torch.full((n,), IGNORE_INDEX),
            ]))

            pixels.append(x["pixel_values"])

        return {
            "input_ids": torch.stack(ids),
            "attention_mask": torch.stack(masks),
            "labels": torch.stack(labels),
            "pixel_values": torch.stack(pixels),
        }
