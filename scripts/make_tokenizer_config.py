#!/usr/bin/env python3
"""Write tokenizer_config.json (chat template + think tags) for the Tekken v15 model."""
import argparse
import json
import os

CHAT_TEMPLATE = """{%- set system_prompt = '' -%}
{%- set loop_messages = messages -%}
{%- if messages and messages[0]['role'] == 'system' -%}
  {%- set system_prompt = messages[0]['content'] -%}
  {%- set loop_messages = messages[1:] -%}
{%- endif -%}
{{- '<s>' -}}
{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]' -}}
{%- if system_prompt -%}
{{- '[SYSTEM_PROMPT]' + system_prompt + '[/SYSTEM_PROMPT]' -}}
{%- endif -%}
{%- for message in loop_messages -%}
  {%- if message['role'] == 'user' -%}
    {{- '[INST]' + message['content'] + '[/INST]' -}}
  {%- elif message['role'] == 'assistant' -%}
    {{- message['content'] + '</s>' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {%- if enable_thinking is defined and not enable_thinking -%}
  {%- else -%}
    {{- '[THINK][/THINK]' -}}
  {%- endif -%}
{%- endif -%}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    args = ap.parse_args()
    cfg = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "add_bos_token": False,
        "pad_token": "<pad>",
        "chat_template": CHAT_TEMPLATE,
        "think_tags": {"open": "[THINK]", "close": "[/THINK]"},
    }
    os.makedirs(args.model_dir, exist_ok=True)
    out = os.path.join(args.model_dir, "tokenizer_config.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
