<p align="center">
  <img src="assets/banner.svg" width="100%"/>
</p>

# LLM Fine-Tuning Lab

LoRA/PEFT fine-tunes for **code generation** and **terminal agents** — execution-verified training data, EvalPlus-grade evaluation, and open results (including failures).

> Weights live on Hugging Face (large); this repo carries code, configs, and result data.

## Code generation

| Repo | Base | Data | Result |
|---|---|---|---|
| [qwen3-4b-code-finetuned](https://huggingface.co/prometheus04/qwen3-4b-code-finetuned) | Qwen3-4B | 10K rStar-Coder execution-verified traces (LoRA r=32, rsLoRA, 1.62% trainable) | **HumanEval 68.9% (+6.9)** · HumanEval+ 64.0% · MBPP 58.2% · MBPP+ 50.8% (EvalPlus greedy, decontaminated) |
| vibethinker-1.5b-rstar-coder | VibeThinker-1.5B | 80K rStar-Coder Python samples (LoRA r=16) | trained on A100 at **$3–4 total** |
| deepseek-coder-1.3b-finetuned | DeepSeek-Coder-1.3B | full fine-tune | — |
| deepseek-coder-lora-magicoder-21pct | DeepSeek-Coder-6.7B | LoRA (unsloth/trl) | Magicoder 21% |
| starcoder2-3b-lm-head-mbpp-42pct | StarCoder2-3B | LoRA + LM head | MBPP 42% |

## Terminal agents

| Repo | Base | Approach | Result |
|---|---|---|---|
| Qwen3-4B-TerminalBench | Qwen3-4B | Unsloth SFT | TB2 evaluation |
| [qwen3-4b-thinking-microagent](https://huggingface.co/prometheus04/qwen3-4b-thinking-microagent) | Qwen3-4B-Thinking-2507 | LoRA SFT on MicroAgent traces (packing + FlashAttention-2, ~$5 on Vast.ai) | pipeline docs + scripts |
| [tb2-eval artifacts](https://huggingface.co/datasets/prometheus04/qwen3-4b-thinking-microagent-v1-tb2-eval) | — | 89-task Terminal-Bench 2.0 run | **pass 1/89 (1.12%) — full per-task logs + POSTMORTEM published** |

The 1.12% TB2 result is published honestly with per-task artifacts and a failure taxonomy (knowledge ceiling, bash execution, loop detection) — the data that drove the next training-data iteration.

## Repo layout

```
qwen3-4b-code-finetuned/      LoRA config + training args + eval
deepseek-coder-1.3b-finetuned/
deepseek-coder-lora-magicoder-21pct/
starcoder2-3b-lm-head-mbpp-42pct/
vibethinker-1.5b-rstar-coder/
Qwen3-4B-TerminalBench/
```

## Author

Swajay Nandanwade — Master of AI, Monash University
