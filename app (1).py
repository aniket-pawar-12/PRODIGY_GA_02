import os
import gradio as gr
import io
from PIL import Image
from huggingface_hub import InferenceClient

# 1. Securely initialize the official Hugging Face Client
HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

# We are using Stable Diffusion XL (a much higher quality model)
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

def generate_image(prompt, negative_prompt, steps, guidance_scale):
    if not prompt.strip():
        return None
        
    try:
        # The SDK cleanly wraps the network request and manages the connection smoothly
        image = client.text_to_image(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=min(int(steps), 40),
            guidance_scale=float(guidance_scale),
            model=MODEL_ID
        )
        return image
        
    except Exception as e:
        error_msg = str(e)
        # Check if the model is just sleeping on Hugging Face's end
        if "503" in error_msg or "loading" in error_msg.lower():
            raise gr.Error("The AI model is currently waking up on the cloud server. Please wait 15 seconds and try clicking generate again!")
        else:
            raise gr.Error(f"Generation failed: {error_msg[:150]}")

# Web UI Layout
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎨 Secure AI Image Generator")
    gr.Markdown("Your personal permanent image generator backend powered by Hugging Face APIs.")
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(label="Prompt", placeholder="A beautiful sunset over futuristic cyberpunk mountains...", lines=3)
            neg_prompt_input = gr.Textbox(label="Negative Prompt", placeholder="blurry, low resolution, ugly", lines=1)
            
            with gr.Accordion("Advanced Settings", open=False):
                steps_slider = gr.Slider(minimum=10, maximum=40, value=25, step=1, label="Inference Steps")
                guidance_slider = gr.Slider(minimum=1.0, maximum=15.0, value=7.5, step=0.5, label="Guidance Scale")
                
            submit_btn = gr.Button("Generate Image", variant="primary")
            
        with gr.Column():
            image_output = gr.Image(label="Generated Result", type="pil")

    submit_btn.click(
        fn=generate_image, 
        inputs=[prompt_input, neg_prompt_input, steps_slider, guidance_slider], 
        outputs=image_output
    )

demo.launch()