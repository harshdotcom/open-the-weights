"""Turn a Minnow folder into one GGUF file that llama.cpp can run.

    python to_gguf.py minnow-chat minnow-chat.gguf
"""
import json
import sys
from pathlib import Path
import gguf
from safetensors.numpy import load_file

HERE = Path(__file__).parent
NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
         "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm",
         "post_attention_layernorm": "ffn_norm"}


def pairs_apart(w, heads):
    """llama.cpp stores the pairs that RoPE turns side by side, so the rows change places."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, -1).swapaxes(1, 2).reshape(w.shape)


def convert(folder, out):
    c = json.loads((HERE / folder / "config.json").read_text())
    tok = json.loads((HERE / "tokenizer.json").read_text())["model"]
    g = gguf.GGUFWriter(out, "llama")
    g.add_name(folder)
    g.add_block_count(c["num_hidden_layers"])
    g.add_context_length(c["max_position_embeddings"])
    g.add_embedding_length(c["hidden_size"])
    g.add_feed_forward_length(c["intermediate_size"])
    g.add_head_count(c["num_attention_heads"])
    g.add_head_count_kv(c["num_key_value_heads"])
    g.add_rope_dimension_count(c["head_dim"])
    g.add_rope_freq_base(c["rope_theta"])
    g.add_layer_norm_rms_eps(c["rms_norm_eps"])
    g.add_vocab_size(c["vocab_size"])
    # the tokenizer travels inside the same file
    words = sorted(tok["vocab"], key=tok["vocab"].get)
    g.add_tokenizer_model("gpt2")
    g.add_tokenizer_pre("gpt-2")
    g.add_token_list(words)
    g.add_token_types([gguf.TokenType.CONTROL] * 3 + [gguf.TokenType.NORMAL] * (len(words) - 3))
    g.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in tok["merges"]])
    g.add_bos_token_id(0)
    g.add_eos_token_id(0)
    g.add_add_bos_token(False)
    for name, w in load_file(HERE / folder / "model.safetensors").items():
        name = name.removeprefix("model.").removesuffix(".weight")
        if name == "embed_tokens":
            new = "token_embd.weight"
        elif name == "norm":
            new = "output_norm.weight"
        else:
            _, block, part = name.split(".", 2)
            new = f"blk.{block}.{NAMES[part]}.weight"
            if part.endswith("q_proj"):
                w = pairs_apart(w, c["num_attention_heads"])
            if part.endswith("k_proj"):
                w = pairs_apart(w, c["num_key_value_heads"])
        g.add_tensor(new, w)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
    print(sys.argv[2], Path(sys.argv[2]).stat().st_size, "bytes")
