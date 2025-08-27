import torch
from nunchaku._C import ops
from safetensors import safe_open

with safe_open("../svd_fp4_checkpoint/svdq-fp4_r32-flux.1-dev.safetensors", framework="pt", device="cpu") as f:
    qweight = f.get_tensor("single_transformer_blocks.0.mlp_fc1.qweight").to("cuda").contiguous()
    print("qweight")
    print(qweight.shape)
    print(qweight.dtype)
    lora_up = f.get_tensor("single_transformer_blocks.0.mlp_fc1.lora_up").to("cuda").contiguous()
    print("lora_up")
    print(lora_up.shape)
    print(lora_up.dtype)
    lora_down = f.get_tensor("single_transformer_blocks.0.mlp_fc1.lora_down").to("cuda").contiguous()
    print("lora_down")
    print(lora_down.shape)
    print(lora_down.dtype)
    smooth = f.get_tensor("single_transformer_blocks.0.mlp_fc1.smooth").to("cuda").contiguous()
    print("smooth")
    print(smooth.shape)
    print(smooth.dtype)
    wscales = f.get_tensor("single_transformer_blocks.0.mlp_fc1.wscales").to("cuda").contiguous()
    print("wscales")
    print(wscales.shape)
    print(wscales.dtype)
    wtscale = f.get_tensor("single_transformer_blocks.0.mlp_fc1.wtscale").to("cuda").contiguous()
    print("wtscale")
    wtscale = wtscale.item()
    print(wtscale)
    bias = f.get_tensor("single_transformer_blocks.0.mlp_fc1.bias").to("cuda").contiguous()
    print("bias")
    print(bias.shape)
    print(bias.dtype)
    print(bias)
 

table = torch.load("test_case.pt")
bf16_weight = table["weight"].to("cuda").detach()
bf16_bias = table["bias"].to("cuda").detach()
print(bf16_bias)

x = torch.randn(1, 4096, 3072, dtype=torch.bfloat16).to("cuda").contiguous()

output = torch.matmul(x, bf16_weight.transpose(0, 1)) + bf16_bias

print(output.shape)
print(output.dtype)
print(output)


# 
# lora_down = torch.randn(3072, 32, dtype=torch.bfloat16).to("cuda").contiguous()
# lora_up = torch.randn(12288, 32, dtype=torch.bfloat16).to("cuda").contiguous()
# smooth = torch.randn(3072, dtype=torch.bfloat16).to("cuda").contiguous()
# qweight = torch.randint(-128, 127, (12288, 1536), dtype=torch.int8).to("cuda").contiguous()
# wscales = torch.ones(192, 12288, dtype=torch.float8_e4m3fn).to("cuda").contiguous()
# bias = torch.randn(12288, dtype=torch.bfloat16).to("cuda").contiguous()
# wtscale = 0.1 # float32 
lora_scales = [1.0] * (lora_up.shape[1] // 16)


act = torch.zeros(4096, 1536, dtype=torch.int8).to("cuda").contiguous()
ascales = torch.zeros(192, 4096, dtype=torch.float8_e4m3fn).to("cuda").contiguous()
lora_act = torch.zeros(4096, 32, dtype=torch.float32).to("cuda").contiguous()
out = torch.zeros(4096, 12288, dtype=torch.bfloat16).to("cuda").contiguous()


ops.quantize_w4a4_act_fuse_lora(x, act, ascales, lora_down, lora_act, smooth, False, True)

ops.gemm_w4a4(act,  #packed act [M, K / 2]
            qweight,  #packed act [N, K / 2]
            out,  #linear     [M, N]
            None,  #packed act [M, N / 2]
            ascales,  #packed as  [K / 64, M]
            wscales,  #packed ws  [K / 64, N]
            None,  #packed as  [N / 64, M]
            None,  #linear     [M / PoolSize, N]
            lora_act,  #packed lora_act [M, R]
            lora_up,  #packed lora_wgt [N, R]
            None,  #packed lora_wgt [N, R]
            None,  #packed lora_act [M, R]
            None,  #norm_q     [HEAD_DIM]
            None,  #norm_k   [HEAD_DIM]
            None,  #rotary_emb    [M, HEAD_DIM / 2, 2, 2]
            bias,  #packed ws   [N]
            None,  #smooth_factor  packed ws  [N], for quantization of the next layer
            None,  #out_vk   [B, num_heads, head_dim + 1, head_dim]
            None,  #out_linearattn   [B, (M), N / 3]
            False,  #act_unsigned
            lora_scales,
            False,  #fuse_silu
            True,  #fp4
            wtscale,
            None,  #wcscales
            None,  #out_q packed attention [B, H, M, D]
            None,  #out_k packed attention [B, H, M, D]
            None,  #out_v packed attention [B, H, M, D]
            0)

print(out)

print("max diff", torch.abs(output - out).mean())
print("max output", torch.abs(output).mean())


print("finished")









