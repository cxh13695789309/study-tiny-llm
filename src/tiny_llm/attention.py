import mlx.core as mx
from .basics import softmax, linear
import math

def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    factor = mx.rsqrt(query.shape[-1]) if scale is None else scale
    scores = factor * (query @ key.swapaxes(-2,-1))
    if mask is not None:
        scores = scores + mask
    output = softmax(scores, -1) @ value
    return output

class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        self.D = hidden_size//num_heads
        self.H = num_heads
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo 
        
    def __call__(
        self,
        query: mx.array, #B,L,D
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        B,L,_ = query.shape
        sacle = mx.rsqrt(self.D)
        q_proj = linear(query, self.wq).reshape(B, L, self.H, self.D).swapaxes(1,2) # B,H,L,self.D 
        k_proj = linear(key, self.wk).reshape(B, L, self.H, self.D).swapaxes(1,2)
        v_proj = linear(value, self.wv).reshape(B, L, self.H, self.D).swapaxes(1,2)
        attention = scaled_dot_product_attention_simple(q_proj, k_proj, v_proj, sacle, mask).swapaxes(1,2).reshape(B,L,-1)
        out_put = linear(attention, self.wo)
        return out_put
    
def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    pass


def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    pass


def paged_attention(
    query: mx.array,
    key_pages: mx.array,
    value_pages: mx.array,
    block_table: mx.array,
    context_lens: mx.array,
    page_size: int,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Attend to paged K/V storage without reconstructing a dense cache.

    Week 3 Day 4 owns the correctness-first decode and long-prefill paths for
    both float32 and BF16. Day 5 optimizes the same public boundary.
    """
    pass
