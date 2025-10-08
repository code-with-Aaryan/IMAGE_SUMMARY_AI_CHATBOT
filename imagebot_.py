import gradio as gr
import ollama
from PIL import Image
import io
import base64
import os
import datetime

# ========== 1. Convert PIL image to Base64 ==========
def pil_to_base64(img):
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode()

# ========== 2. Analyze Image using Ollama + LLaVA ==========
def analyze_image(image, prompt="What is in this image? Provide a summary."):
    if image is None:
        return "⚠️ Please upload an image."

    try:
        # Convert image to base64
        image_b64 = pil_to_base64(image)

        # Send to Ollama
        response = ollama.chat(
            model='llava:7b',
            messages=[
                {"role": "user", "content": prompt, "images": [image_b64]}
            ]
        )

        # Extract content from response
        content = response['message']['content']

        # Save to log history
        save_log(prompt, content)

        return content

    except Exception as e:
        return f"❌ Error: {str(e)}"

# ========== 3. Save Interaction Log ==========
def save_log(prompt, response):
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"logs/log_{timestamp}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Prompt:\n{prompt}\n\nResponse:\n{response}")

# ========== 4. Custom CSS ==========
custom_css = """
body {
    background: linear-gradient(to bottom right, #f0f4ff, #e2e8f0);
    font-family: 'Segoe UI', sans-serif;
}
#title {
    text-align: center;
    font-size: 2.5rem;
    font-weight: bold;
    margin: 20px 0;
    color: #2c3e50;
}
.gr-button {
    background-color: #4CAF50 !important;
    color: white !important;
    font-weight: bold;
    padding: 10px 20px !important;
    border-radius: 8px !important;
}
.gr-textbox, .gr-image {
    border-radius: 12px !important;
    border: 1px solid #cbd5e0 !important;
}
.output-box {
    background: #ffffff;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
}
"""

# ========== 5. Gradio App Layout ==========
with gr.Blocks(css=custom_css) as demo:
    gr.Markdown("<div id='title'>📷 AI Image Summary Chatbot (Ollama + LLaVA)</div>")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="📁 Upload an Image")
            prompt_input = gr.Textbox(
                label="📝 Prompt",
                value="What is in this image? Provide a summary.",
                lines=3,
                placeholder="Ask anything about the image..."
            )
            submit_btn = gr.Button("🚀 Generate Summary")

        with gr.Column(scale=2):
            output = gr.Textbox(
                label="📄 Image Summary Result",
                lines=15,
                interactive=False,
                elem_classes=["output-box"]
            )

    # Action binding
    submit_btn.click(fn=analyze_image, inputs=[image_input, prompt_input], outputs=output)

# ========== 6. Launch the App ==========
demo.launch()
