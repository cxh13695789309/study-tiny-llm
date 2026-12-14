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
        self.Q = wq
        self.K = wk
        self.V = wv
        self.O = wo 
        
    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        B,L = query.shape[0],query.shape[1]
        Q = linear(query, self.Q).reshape(B,L,self.H,self.D).swapaxes(1,2) # shape = (B,H,L,D)
        K = linear(key, self.K).reshape(B,L,self.H,self.D).swapaxes(1,2) # shape = (B,H,L,D)
        V = linear(value, self.V).reshape(B,L,self.H,self.D).swapaxes(1,2) # shape = (B,H,L,D)
        scale = mx.rsqrt(self.D)
        attention = scaled_dot_product_attention_simple(Q, K, V, scale, mask).transpose(0,2,1,3).reshape(B,L,-1) # shape = (B,H,L,D)
        output = linear(attention, self.O)
        return output
    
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
