# PyTorch 2.7 SDPA (FlashAttention-2, cuDNN, memory-efficient) at the pair attention's shapes - the reference flashGrid2R
# was sized against (dev/af3.md). Run with a CUDA torch, e.g. ~/venv_boltz/bin/python THIS
import torch, sys, warnings
warnings.filterwarnings("ignore")
from torch.nn.attention import sdpa_kernel, SDPBackend
torch.backends.cuda.matmul.allow_tf32 = False
for n, H, D in [(261,4,32),(522,4,32),(783,4,32),(261,8,32),(261,16,32)]:
    q = torch.randn(n, H, n, D, device='cuda', dtype=torch.half)
    k = torch.randn_like(q); v = torch.randn_like(q)
    bias = torch.randn(1, H, n, n, device='cuda', dtype=torch.half).expand(n, H, n, n)
    flop = 4.0 * n * H * n * n * D
    for name, be in [('mem-efficient', SDPBackend.EFFICIENT_ATTENTION), ('flash (no bias)', SDPBackend.FLASH_ATTENTION), ('cudnn', SDPBackend.CUDNN_ATTENTION)]:
        try:
            with sdpa_kernel(be):
                m = None if 'flash' in name else bias
                f = lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m)
                for _ in range(3): f()
                torch.cuda.synchronize(); s = torch.cuda.Event(True); e = torch.cuda.Event(True)
                s.record()
                for _ in range(20): f()
                e.record(); torch.cuda.synchronize(); t = s.elapsed_time(e) / 20 * 1000
            print(f"n {n} H {H} D {D} {name:16s} {t:8.1f} us {flop/t/1e6:6.0f} TFLOP/s")
        except Exception as ex: print(f"n {n} H {H} {name}: {type(ex).__name__}")
