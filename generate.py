"""Autocomplete text sequences using a trained GPT model.

Loads a checkpoint and tokenizer, then either completes a single prompt
supplied via ``--prompt`` or enters an interactive REPL that reads prompts
from stdin and streams the completion back to stdout.

Generation strategy
-------------------
Tokens are sampled autoregressively from the model's output distribution with
optional temperature scaling and top-k nucleus filtering:

* **Temperature** (``--temperature``):  values < 1 sharpen the distribution
  (more conservative / repetitive); values > 1 flatten it (more creative /
  random).  Temperature = 1.0 is unmodified softmax sampling.
* **Top-k** (``--top-k``):  only the *k* most probable next tokens are kept;
  the rest are masked to -inf before sampling.  Setting k = 1 is equivalent
  to greedy (argmax) decoding.
* **Max new tokens** (``--max-new-tokens``):  caps generation length.

Generation stops early if the model emits the ``<|endoftext|>`` token.

Usage
-----
Single-shot completion::

    docker compose run --rm generator --prompt "The climbing route"

Interactive REPL (default)::

    docker compose run --rm -it generator

With a specific checkpoint::

    docker compose run --rm -it generator \\
        --checkpoint gpt2_small/ckpt_step_0001000.pt \\
        --temperature 0.8 --top-k 40
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import torch
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

_EOT_TOKEN: str = "<|endoftext|>"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ckpt_group = p.add_mutually_exclusive_group(required=True)
    ckpt_group.add_argument(
        "--checkpoint",
        metavar="PATH",
        help="Path to a specific checkpoint file produced by the Trainer.",
    )
    ckpt_group.add_argument(
        "--latest",
        action="store_true",
        help=(
            "Automatically select the checkpoint with the highest step number "
            "from the checkpoint_dir specified in training_config.yaml."
        ),
    )

    p.add_argument(
        "--model-config",
        default="src/configs/gpt2_small.yaml",
        metavar="PATH",
        help=(
            "YAML file following the GPTModelConfig schema. "
            "(default: %(default)s)"
        ),
    )
    p.add_argument(
        "--training-config",
        default="src/configs/training_config.yaml",
        metavar="PATH",
        help=(
            "YAML file following the TrainingConfig schema. "
            "(default: %(default)s)"
        ),
    )
    p.add_argument(
        "--prompt",
        metavar="TEXT",
        default=None,
        help=(
            "Text to complete.  When omitted the script enters an interactive "
            "REPL, reading one prompt per line from stdin."
        ),
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        metavar="N",
        help="Maximum number of new tokens to generate. (default: %(default)s)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        metavar="T",
        help=(
            "Sampling temperature.  < 1 is more conservative, > 1 is more "
            "random.  (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=50,
        metavar="K",
        help=(
            "Keep only the top-K most probable tokens before sampling.  "
            "K = 1 is greedy decoding.  (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--device",
        default=None,
        metavar="DEVICE",
        help=(
            "PyTorch device string (e.g. cuda, cpu, mps). "
            "Defaults to the device in training_config.yaml."
        ),
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------

def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA not available; falling back to CPU.")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        log.warning("MPS not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def _find_latest_checkpoint(checkpoint_dir: pathlib.Path) -> pathlib.Path:
    """Return the checkpoint file with the highest step number.

    Expects files named ``ckpt_step_XXXXXXX.pt`` as written by the Trainer.

    Raises:
        SystemExit: If no checkpoint files are found.
    """
    candidates = sorted(checkpoint_dir.glob("ckpt_step_*.pt"))
    if not candidates:
        log.error(
            "No checkpoint files (ckpt_step_*.pt) found in %s.", checkpoint_dir)
        sys.exit(1)

    def _step(p: pathlib.Path) -> int:
        try:
            return int(p.stem.split("_")[-1])
        except ValueError:
            return -1

    latest = max(candidates, key=_step)
    log.info(
        "Found %d checkpoint(s); selecting latest: %s",
        len(candidates), latest.name,
    )
    return latest


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(
        model: torch.nn.Module,
        token_ids: list[int],
        max_new_tokens: int,
        context_length: int,
        device: torch.device,
        temperature: float = 1.0,
        top_k: int = 50,
        eot_id: int | None = None,
) -> list[int]:
    """Autoregressively sample new tokens given a prompt token sequence.

    Args:
        model: The GPT model (already in eval mode on *device*).
        token_ids: Encoded prompt tokens.
        max_new_tokens: Hard cap on the number of generated tokens.
        context_length: Model's maximum sequence length; the running window is
            truncated from the left when it would exceed this.
        device: Device for inference.
        temperature: Sampling temperature (1.0 = no scaling).
        top_k: Number of top tokens to sample from (1 = greedy).
        eot_id: Token id for ``<|endoftext|>``; generation stops when emitted.

    Returns:
        List of *only* the newly generated token ids (not including the prompt).
    """
    model.eval()
    generated: list[int] = []

    running = list(token_ids)

    for _ in range(max_new_tokens):
        # Truncate to the rightmost context_length tokens.
        window = running[-context_length:]
        inp = torch.tensor([window], dtype=torch.long, device=device)

        logits = model(inp)
        # Take the logits for the very last position only.
        next_logits = logits[0, -1, :]

        if temperature != 1.0:
            next_logits = next_logits / temperature

        if top_k > 1:
            # Zero out everything outside the top-k.
            top_values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            threshold = top_values[-1]
            next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

        if top_k == 1:
            next_token = int(next_logits.argmax())
        else:
            probs = F.softmax(next_logits, dim=-1)
            next_token = int(torch.multinomial(probs, num_samples=1))

        generated.append(next_token)
        running.append(next_token)

        if eot_id is not None and next_token == eot_id:
            break

    return generated


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    from training.trainer import (
        TrainingConfig,
        load_yaml_config,
        resolve_checkpoint_dir,
    )
    from components.gpt_model import GPTModelConfig, GPTModel
    from components import hybrid_flash_multihead_attention
    from tokenization.tokenizer import Tokenizer

    # ------------------------------------------------------------------
    # Configs
    # ------------------------------------------------------------------
    model_cfg: GPTModelConfig = load_yaml_config(args.model_config, GPTModelConfig)
    training_cfg: TrainingConfig = load_yaml_config(
        args.training_config, TrainingConfig)

    if training_cfg.attention_impl == "flash":
        std = model_cfg.transformer_block_config.mha_config
        model_cfg.transformer_block_config.mha_config = (
            hybrid_flash_multihead_attention.FlashAttentionConfig(
                d_in=std.d_in,
                d_out=std.d_out,
                context_length=std.context_length,
                dropout=std.dropout,
                num_heads=std.num_heads,
                block_size=training_cfg.flash_block_size,
                qkv_bias=std.qkv_bias,
            )
        )

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    device = _resolve_device(args.device or training_cfg.device)
    log.info("Device: %s", device)

    # ------------------------------------------------------------------
    # Model + checkpoint
    # ------------------------------------------------------------------
    model = GPTModel(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model parameters: %s", f"{n_params:,}")

    if args.latest:
        ckpt_path = _find_latest_checkpoint(
            resolve_checkpoint_dir(training_cfg.checkpoint_dir))
    else:
        ckpt_path = pathlib.Path(args.checkpoint)
        if not ckpt_path.exists():
            log.error("Checkpoint not found: %s", ckpt_path)
            sys.exit(1)

    log.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    step = ckpt.get("step", -1)
    log.info("Checkpoint loaded (training step %d)", step)

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    data_dir = pathlib.Path(training_cfg.data_dir)
    tokenizer_path = data_dir / "tokenizer.pkl"
    if not tokenizer_path.exists():
        log.error(
            "Tokenizer not found at %s.  Run training first to build it.",
            tokenizer_path,
        )
        sys.exit(1)

    tokenizer = Tokenizer.load(tokenizer_path)
    log.info("Tokenizer loaded (vocab_size=%d)", tokenizer.vocab_size)

    context_length = model_cfg.context_length

    # Resolve the end-of-text token id so generation can stop on it.
    eot_id: int | None = None
    try:
        eot_ids = tokenizer.encode(_EOT_TOKEN, special_token_texts=(_EOT_TOKEN,))
        if eot_ids:
            eot_id = eot_ids[0]
    except Exception:
        pass

    def _complete(prompt: str) -> str:
        token_ids = tokenizer.encode(prompt, special_token_texts=(_EOT_TOKEN,))
        if not token_ids:
            return ""

        # Warn if the prompt already fills the context window.
        if len(token_ids) >= context_length:
            log.warning(
                "Prompt is %d tokens, which meets or exceeds the model's "
                "context length of %d.  It will be truncated from the left.",
                len(token_ids), context_length,
            )

        new_ids = generate(
            model=model,
            token_ids=token_ids,
            max_new_tokens=args.max_new_tokens,
            context_length=context_length,
            device=device,
            temperature=args.temperature,
            top_k=args.top_k,
            eot_id=eot_id,
        )
        return tokenizer.decode(new_ids)

    # ------------------------------------------------------------------
    # Single-shot or interactive REPL
    # ------------------------------------------------------------------
    if args.prompt is not None:
        completion = _complete(args.prompt)
        print(args.prompt + completion)
        return

    # Interactive REPL
    print(f"GPT autocomplete  |  step {step}  |  {context_length}-token context")
    print(f"Temperature {args.temperature:.2f}  |  top-k {args.top_k}  |  max {args.max_new_tokens} new tokens")
    print("Type a prompt and press Enter.  Ctrl-D or Ctrl-C to quit.\n")

    try:
        while True:
            try:
                prompt = input(">>> ")
            except EOFError:
                print()
                break

            if not prompt.strip():
                continue

            completion = _complete(prompt)
            print(prompt + completion)
            print()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
