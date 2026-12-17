#!/usr/bin/env python3
"""Patch EasyR1 FSDPVLLMShardingManager._collect_lora_weights for peft >= 0.20."""
import os
from pathlib import Path

TARGET = Path(os.environ.get("EASYR1_DIR", str(Path.home() / "chat-llm" / "EasyR1"))) / "verl/workers/sharding_manager/fsdp_vllm.py"

OLD = """            peft_prefix = name.replace("_fsdp_wrapped_module.base_model.model.", "base_model.model.")
            layer_weights = get_model_state_dict(submodule)
            layer_lora_weights = get_peft_model_state_dict(peft_model, state_dict=layer_weights)
            for lora_module_name, lora_weight in layer_lora_weights.items():
                key = f"{peft_prefix}.{lora_module_name}"
                if isinstance(lora_weight, DTensor):
                    lora_weights[key] = lora_weight.full_tensor().detach().cpu()
                else:
                    lora_weights[key] = lora_weight.detach().cpu()

            submodule._is_root = False
            if self.use_param_offload:
                offload_fsdp_submodule(submodule)

            torch.cuda.empty_cache()

        return lora_weights"""

NEW = """            peft_prefix = name.replace("_fsdp_wrapped_module.", "")
            layer_weights = get_model_state_dict(submodule)
            # peft >= 0.20 filters state_dict keys against full peft_model names,
            # so prefix submodule keys with peft_prefix before get_peft_model_state_dict.
            prefixed_layer_weights = {
                (k if k.startswith(peft_prefix) else f"{peft_prefix}.{k}"): v
                for k, v in layer_weights.items()
            }
            layer_lora_weights = get_peft_model_state_dict(peft_model, state_dict=prefixed_layer_weights)
            for lora_module_name, lora_weight in layer_lora_weights.items():
                key = (
                    lora_module_name
                    if lora_module_name.startswith(peft_prefix)
                    else f"{peft_prefix}.{lora_module_name}"
                )
                if isinstance(lora_weight, DTensor):
                    lora_weights[key] = lora_weight.full_tensor().detach().cpu()
                else:
                    lora_weights[key] = lora_weight.detach().cpu()

            submodule._is_root = False
            if self.use_param_offload:
                offload_fsdp_submodule(submodule)

            torch.cuda.empty_cache()

        if len(lora_weights) == 0:
            raise RuntimeError("Collected 0 LoRA weights in FSDPVLLMShardingManager._collect_lora_weights")
        b_max = max(
            (v.float().abs().max().item() for k, v in lora_weights.items() if "lora_B" in k),
            default=0.0,
        )
        print(f"Collected {len(lora_weights)} LoRA tensors for vLLM sync (lora_B max_abs={b_max:.3e})", flush=True)
        return lora_weights"""


def main() -> None:
    text = TARGET.read_text(encoding="utf-8")
    if "Collected 0 LoRA weights in FSDPVLLMShardingManager._collect_lora_weights" in text:
        print("already patched")
        return
    if OLD not in text:
        raise SystemExit("OLD block not found in fsdp_vllm.py")
    TARGET.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
    print("patched", TARGET)


if __name__ == "__main__":
    main()
