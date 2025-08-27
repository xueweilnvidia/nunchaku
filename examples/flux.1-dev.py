import torch
from diffusers import FluxPipeline

from nunchaku import NunchakuFluxTransformer2dModel
from nunchaku.utils import get_precision


# prompt_list = [
#         "A cat holding a sign that says hello world",
#         "An elegant, art deco-style cat with sleek, geometric fur patterns reclining next to a polished sign that reads 'MIT HAN Lab' in bold, stylized typography. The sign, framed in gold and silver, exudes a sophisticated, 1920s flair, with ambient light casting a warm glow around it.",
#         "Pirate ship trapped in a cosmic maelstrom nebula, rendered in cosmic beach whirlpool engine, volumetric lighting, spectacular, ambient lights, light pollution, cinematic atmosphere, art nouveau style, illustration art artwork by SenseiJaye, intricate detail.",
#         "a smiling frog sitting on a tortoise, the tortoise is wearing a red top hat and swimming in a river, in a forest, 3D style, animated style, childrens movie style, the frog has a gold tooth",
#         "Three transparent glass bottles on a wooden table. The one on the left has red liquid and the number 1. The one in the middle has blue liquid and the number 2. The one on the right has green liquid and the number 3",
#         "a photographic quality image of a bustling city street during a rainy evening with a yellow taxi cab parked at the curb with its headlights on, reflecting off the wet pavement. A woman in a red coat is standing under a bright green umbrella, looking at her smartphone. On the left, there is a coffee shop with a neon sign that reads 'Café Mocha' in blue letters. The shop has large windows, through which people can be seen enjoying their drinks. Streetlights illuminate the area, casting a warm glow over the scene, while raindrops create a misty effect in the air. In the background, a tall building with a large digital clock displays the time as 8:45 PM.",
#         "A photo of a Eurasian lynx in a sunlit forest, with tufted ears and a spotted coat. The lynx should be sharply focused, gazing into the distance, while the background is softly blurred for depth. Use cinematic lighting with soft rays filtering through the trees, and capture the scene with a shallow depth of field for a natural, peaceful atmosphere. 8K resolution, highly detailed, photorealistic, cinematic lighting, ultra-HD.",
#         "Cozy bedroom with vintage wooden furniture and a large circular window covered in lush green vines, opening to a misty forest. Soft, ambient lighting highlights the bed with crumpled blankets, a bookshelf, and a desk. The atmosphere is serene and natural. 8K resolution, highly detailed, photorealistic, cinematic lighting, ultra-HD.",
#         "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. She wears a black leather jacket, a long red dress, and black boots, and carries a black purse. She wears sunglasses and red lipstick. She walks confidently and casually. The street is damp and reflective, creating a mirror effect of the colorful lights. Many pedestrians walk about.",
#         "A worker that looks like a mixture of cow and horse is working hard to type code.",
#     ]

precision = get_precision()  # auto-detect your precision is 'int4' or 'fp4' based on your GPU
# precision = "fp4"
transformer = NunchakuFluxTransformer2dModel.from_pretrained(
    f"../svd_fp4_checkpoint/svdq-{precision}_r32-flux.1-dev.safetensors"
)
transformer.to("cuda")

# Generate transformer inputs with specified shapes and data types
batch_size = 1
seq_len = 4096
hidden_dim = 64
encoder_seq_len = 512
encoder_hidden_dim = 4096
pooled_dim = 768
img_seq_len = 4096
img_feature_dim = 3
txt_seq_len = 512
txt_feature_dim = 3

# Create input tensors
hidden_states = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.bfloat16).to("cuda")
encoder_hidden_states = torch.randn(batch_size, encoder_seq_len, encoder_hidden_dim, dtype=torch.bfloat16).to("cuda")
pooled_projections = torch.randn(batch_size, pooled_dim, dtype=torch.bfloat16).to("cuda")
timestep = torch.randn(batch_size, dtype=torch.bfloat16).to("cuda")
img_ids = torch.randn(img_seq_len, img_feature_dim, dtype=torch.bfloat16).to("cuda")
txt_ids = torch.randn(txt_seq_len, txt_feature_dim, dtype=torch.bfloat16).to("cuda")
guidance = torch.randn(batch_size, dtype=torch.float32).to("cuda")

# Print shapes and data types for verification
print("Transformer Inputs:")
print(f"hidden_states: {hidden_states.shape}, dtype: {hidden_states.dtype}")
print(f"encoder_hidden_states: {encoder_hidden_states.shape}, dtype: {encoder_hidden_states.dtype}")
print(f"pooled_projections: {pooled_projections.shape}, dtype: {pooled_projections.dtype}")
print(f"timestep: {timestep.shape}, dtype: {timestep.dtype}")
print(f"img_ids: {img_ids.shape}, dtype: {img_ids.dtype}")
print(f"txt_ids: {txt_ids.shape}, dtype: {txt_ids.dtype}")
print(f"guidance: {guidance.shape}, dtype: {guidance.dtype}")



output = transformer(
    hidden_states=hidden_states,
    encoder_hidden_states=encoder_hidden_states,
    pooled_projections=pooled_projections,
    timestep=timestep,
    img_ids=img_ids,
    txt_ids=txt_ids,
    guidance=guidance,
)

# pipeline = FluxPipeline.from_pretrained(
#     "../Flux.1-dev", transformer=transformer, torch_dtype=torch.bfloat16
# )
# pipeline.enable_model_cpu_offload()

# # for i, prompt in enumerate(prompt_list):
# image = pipeline("A cat holding a sign that says hello world", num_inference_steps=50, guidance_scale=0, generator=torch.Generator("cpu").manual_seed(0)).images[0]
# image.save(f"svd_fp4_{precision}.png")
