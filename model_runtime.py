"""Single-process Qwen3 runner on the pinned nano-vLLM engine."""

import torch
import torch.distributed as dist
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.context import reset_context
from nanovllm.utils.loader import load_model


class ReplicaRunner(ModelRunner):
    """One model on one visible GPU, eager dispatch and a bounded page pool."""

    def __init__(self, config, device, pages):
        self.config, self.rank, self.world_size = config, 0, 1
        self.block_size, self.enforce_eager = config.kvcache_block_size, True
        self.sampler = lambda logits, temperatures: logits.argmax(dim=-1)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
        hf = config.hf_config
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(hf.dtype)
            with torch.device("cuda"):
                self.model = Qwen3ForCausalLM(hf)
                load_model(self.model, config.model)
                self.warmup_model()
                self.kv_cache = torch.empty(2, hf.num_hidden_layers, pages, self.block_size,
                                            hf.num_key_value_heads, hf.head_dim)
                layers = [m for m in self.model.modules() if hasattr(m, "k_cache")]
                if len(layers) != hf.num_hidden_layers:
                    raise ValueError("unexpected Qwen3 attention layout")
                for index, layer in enumerate(layers):
                    layer.k_cache, layer.v_cache = self.kv_cache[:, index].unbind()
        finally:
            torch.set_default_dtype(previous)


def prefill(runner, tokens, pages):
    seq = Sequence(list(tokens))
    seq.block_table = pages[:seq.num_blocks]
    seq.num_scheduled_tokens = len(seq)
    inputs, positions = runner.prepare_prefill([seq])
    try:
        return runner.run_model(inputs, positions, True)[0].float()
    finally:
        reset_context()
