#!/usr/bin/env python3
"""
Example script demonstrating how to use forward hooks with Stable Diffusion models.
This shows how to monitor specific layers and extract activations during inference.
"""

import torch
import torch.nn as nn
from stable_diffusion_inference import StableDiffusionInference
import numpy as np

def custom_hook_fn(module, input, output):
    """
    Custom hook function that processes the activations.
    You can modify this function to analyze or modify the activations.
    """
    print(f"Custom hook called for {type(module).__name__}")
    print(f"  Input shape: {[x.shape if hasattr(x, 'shape') else 'N/A' for x in input]}")
    print(f"  Output shape: {output.shape if hasattr(output, 'shape') else 'N/A'}")
    
    # Example: Calculate activation statistics
    if hasattr(output, 'shape'):
        print(f"  Output mean: {output.mean().item():.4f}")
        print(f"  Output std: {output.std().item():.4f}")
    
    return output

def attention_hook_fn(module, input, output):
    """
    Special hook for attention layers to monitor attention patterns.
    """
    print(f"Attention hook: {type(module).__name__}")
    if hasattr(output, 'shape'):
        print(f"  Attention output shape: {output.shape}")
    return output

def main():
    """Example of using custom hooks with Stable Diffusion."""
    
    # Initialize the inference class
    sd_inference = StableDiffusionInference(
        model_id="runwayml/stable-diffusion-v1-5",
        device="auto"
    )
    
    # Load the model
    print("Loading model...")
    sd_inference.load_model(use_scheduler=True)
    
    # Set up custom hooks on specific components
    print("\nSetting up custom hooks...")
    
    # Hook the text encoder
    sd_inference.hook_manager.register_hook(
        sd_inference.pipeline.text_encoder,
        "text_encoder_custom",
        hook_fn=custom_hook_fn
    )
    
    # Hook specific UNet components
    for name, module in sd_inference.pipeline.unet.named_modules():
        if "attn" in name and "to_q" in name:  # Query projection in attention
            sd_inference.hook_manager.register_hook(
                module,
                f"unet_attention_{name}",
                hook_fn=attention_hook_fn
            )
        elif "conv" in name and "conv2" in name:  # Some conv layers
            sd_inference.hook_manager.register_hook(
                module,
                f"unet_conv_{name}",
                hook_fn=custom_hook_fn
            )
    
    # Generate an image with hooks active
    print("\nGenerating image with hooks...")
    image, activations = sd_inference.generate_image(
        prompt="A cat sitting on a chair, photorealistic",
        negative_prompt="blurry, low quality",
        num_inference_steps=10,  # Reduced for faster demo
        guidance_scale=7.5,
        seed=123
    )
    
    # Save the image
    sd_inference.save_image(image, "hooked_generation.png")
    
    # Analyze the activations
    print(f"\nCollected activations from {len(activations)} hooks:")
    for hook_name, activation_data in activations.items():
        if 'output' in activation_data and hasattr(activation_data['output'], 'shape'):
            shape = activation_data['output'].shape
            mean_val = activation_data['output'].mean().item()
            print(f"  {hook_name}: shape={shape}, mean={mean_val:.4f}")
    
    # Example: Extract specific activation data
    if 'text_encoder_custom' in activations:
        text_encoder_output = activations['text_encoder_custom']['output']
        print(f"\nText encoder output shape: {text_encoder_output.shape}")
        print(f"Text encoder output mean: {text_encoder_output.mean().item():.4f}")
    
    # Remove hooks when done
    print("\nCleaning up hooks...")
    sd_inference.hook_manager.remove_all_hooks()
    
    print("Done! Check 'hooked_generation.png' for the generated image.")

if __name__ == "__main__":
    main() 