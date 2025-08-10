from diffusers import StableDiffusionImg2ImgPipeline
import torch
from PIL import Image
from torch.autograd import Variable
from diffusers.utils.torch_utils import randn_tensor

# Load the pipeline
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "sd-legacy/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Load your input image
# init_image = Image.open("astronaut_rides_horse.png").convert("RGB")
init_image = Variable(torch.randn(1, 3, 224, 224))

# init_image = randn_tensor((1, 3, 224, 224), generator=torch.Generator(device="cuda"), device="cuda", dtype=torch.float16)
init_image = (init_image - init_image.min()) / (init_image.max() - init_image.min())  # scale to [0, 1]

# pipe.safety_checker = lambda images, clip_input: (images, False)
pipe.requires_safety_checker=False  # does NOT work!
pipe.safety_checker=None  # working


# Generate with both image and prompt
result = pipe(
    prompt="An astronaut riding a horse",
    image=init_image,
    strength=0.1,  # How much to transform the image (0-1)
    guidance_scale=10,
    num_inference_steps=50,
    requires_safety_checker=False
).images[0]

# save the result
result.save("result.png")