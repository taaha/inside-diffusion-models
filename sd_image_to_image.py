from diffusers import StableDiffusionImg2ImgPipeline
import torch
from PIL import Image

# Load the pipeline
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "sd-legacy/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load your input image
init_image = Image.open("astronaut_rides_horse.png").convert("RGB")

# Generate with both image and prompt
result = pipe(
    prompt="A beautiful landscape with mountains",
    image=init_image,
    strength=0.75,  # How much to transform the image (0-1)
    guidance_scale=7.5,
    num_inference_steps=2
).images[0]

# save the result
result.save("result.png")