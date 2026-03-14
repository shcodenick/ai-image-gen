import torch
import argparse
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

# --- Model Registry ---
STYLES = {
    "default": {
        "model_id": "runwayml/stable-diffusion-v1-5",
        "pipeline": StableDiffusionPipeline,
        "description": "Stable Diffusion v1.5",
    },
    "flux": {
        "model_id": "black-forest-labs/FLUX.1-schnell",
        "pipeline": StableDiffusionPipeline,  # diffusers auto-maps FLUX internally
        "description": "FLUX.1 Schnell (state-of-the-art, fast)",
    },
    "realistic": {
        "model_id": "SG161222/Realistic_Vision_V6.0_B1_noVAE",
        "pipeline": StableDiffusionPipeline,
        "description": "Realistic Vision v6 (photorealism)",
    },
    "artistic": {
        "model_id": "Lykon/dreamshaper-8",
        "pipeline": StableDiffusionPipeline,
        "description": "Dreamshaper 8 (artistic / painterly)",
    },
    "hq": {
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "pipeline": StableDiffusionXLPipeline,
        "description": "Stable Diffusion XL (high quality)",
    },
}

# --- Argument Parsing ---
parser = argparse.ArgumentParser(description="Generate images using Hugging Face diffusion models.")
parser.add_argument("--prompt",  type=str, default="a futuristic city at sunset, photorealistic, 4k", help="Text prompt for image generation")
parser.add_argument("--style",   type=str, default="default", choices=STYLES.keys(), help="Model style to use (default: stable diffusion)")
parser.add_argument("--output",  type=str, default="output.png", help="Output file name (default: output.png)")
parser.add_argument("--steps",   type=int, default=30,   help="Number of inference steps (default: 30)")
parser.add_argument("--scale",   type=float, default=7.5, help="Guidance scale (default: 7.5)")
parser.add_argument("--width",   type=int, default=512,  help="Image width in pixels (default: 512)")
parser.add_argument("--height",  type=int, default=512,  help="Image height in pixels (default: 512)")
parser.add_argument("--seed",    type=int, default=None, help="Random seed for reproducibility (optional)")
args = parser.parse_args()

# --- Setup ---
style   = STYLES[args.style]
device  = "cuda" if torch.cuda.is_available() else "cpu"
dtype   = torch.float16 if device == "cuda" else torch.float32

print(f"Style     : {args.style} — {style['description']}")
print(f"Model     : {style['model_id']}")
print(f"Device    : {device}")
print(f"Prompt    : {args.prompt}")

# --- Load Pipeline ---
pipe = style["pipeline"].from_pretrained(
    style["model_id"],
    torch_dtype=dtype,
    safety_checker=None if hasattr(style["pipeline"], "safety_checker") else None,
)
pipe = pipe.to(device)

if device == "cuda":
    pipe.enable_attention_slicing()

# --- Generate ---
generator = torch.Generator(device).manual_seed(args.seed) if args.seed is not None else None

image = pipe(
    prompt=args.prompt,
    num_inference_steps=args.steps,
    guidance_scale=args.scale,
    width=args.width,
    height=args.height,
    generator=generator,
).images[0]

image.save(args.output)
print(f"\nImage saved to: {args.output}")
