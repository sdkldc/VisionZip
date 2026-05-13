#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch


def split_to_even_chunks(indices, lengths, num_chunks):
    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks
    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]
    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")
    return chunks


def get_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [
        indices[i : i + megabatch_size].tolist()
        for i in range(0, len(lengths), megabatch_size)
    ]
    megabatches = [
        sorted(megabatch, key=lambda i: lengths[i], reverse=True)
        for megabatch in megabatches
    ]
    megabatches = [
        split_to_even_chunks(megabatch, lengths, world_size)
        for megabatch in megabatches
    ]
    return [i for megabatch in megabatches for batch in megabatch for i in batch]


def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    assert all(length != 0 for length in lengths), "Should not have zero length."
    if all(length > 0 for length in lengths) or all(length < 0 for length in lengths):
        return get_length_grouped_indices(
            lengths, batch_size, world_size, generator=generator
        )

    mm_indices, mm_lengths = zip(
        *[(i, length) for i, length in enumerate(lengths) if length > 0]
    )
    lang_indices, lang_lengths = zip(
        *[(i, -length) for i, length in enumerate(lengths) if length < 0]
    )

    # Mirrors LLaVA: inner modality shuffles use generator=None.
    mm_shuffle = [
        mm_indices[i]
        for i in get_length_grouped_indices(
            mm_lengths, batch_size, world_size, generator=None
        )
    ]
    lang_shuffle = [
        lang_indices[i]
        for i in get_length_grouped_indices(
            lang_lengths, batch_size, world_size, generator=None
        )
    ]
    megabatch_size = world_size * batch_size
    mm_megabatches = [
        mm_shuffle[i : i + megabatch_size]
        for i in range(0, len(mm_shuffle), megabatch_size)
    ]
    lang_megabatches = [
        lang_shuffle[i : i + megabatch_size]
        for i in range(0, len(lang_shuffle), megabatch_size)
    ]

    additional_batch = mm_megabatches[-1] + lang_megabatches[-1]
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]

    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))

    return [i for megabatch in megabatches for i in megabatch]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        default="/home/deokhyeon/Documents/LLaVA/playground/data/llava_v1_5_mix665k.json",
    )
    parser.add_argument(
        "--dst",
        default="/tmp/llava_v1_5_mix66k.finetune_order_seed42.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--fraction", type=float, default=0.1)
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    print(f"loading {src}", flush=True)
    with src.open() as f:
        data = json.load(f)
    print(f"loaded samples={len(data)}", flush=True)

    lengths = []
    for sample in data:
        cur_len = sum(len(conv["value"].split()) for conv in sample["conversations"])
        cur_len = cur_len if "image" in sample else -cur_len
        lengths.append(cur_len)

    torch.manual_seed(args.seed)
    order = get_modality_length_grouped_indices(
        lengths,
        batch_size=args.batch_size,
        world_size=args.world_size * args.gradient_accumulation_steps,
        generator=None,
    )
    num_subset = int(len(data) * args.fraction)
    subset = [data[i] for i in order[:num_subset]]

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w") as f:
        json.dump(subset, f)

    print(f"wrote {dst}", flush=True)
    print(f"subset samples={len(subset)}", flush=True)
    print(f"first original indices={order[:10]}", flush=True)
    print(f"first subset ids={[sample.get('id') for sample in subset[:5]]}", flush=True)


if __name__ == "__main__":
    main()
