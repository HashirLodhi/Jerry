import gradio as gr
from transformers import pipeline
import os

# Global variable to store the pipeline
deepfake_pipe = None

def load_model():
    """Load the model once and cache it"""
    global deepfake_pipe
    if deepfake_pipe is None:
        print("Loading Deepfake Detection Model...")
        deepfake_pipe = pipeline(
            "image-classification", 
            model="prithivMLmods/Deep-Fake-Detector-v2-Model"
        )
        print("Model loaded successfully!")
    return deepfake_pipe

def predict_deepfake(image):
    """Predict if image is deepfake or real"""
    try:
        # Load model if not already loaded
        pipe = load_model()
        
        # Make prediction
        results = pipe(image)
        
        # Format results
        prediction = {result['label']: result['score'] for result in results}
        
        # Determine final verdict
        deepfake_score = prediction.get('Deepfake', 0)
        realism_score = prediction.get('Realism', 0)
        
        if deepfake_score > realism_score:
            verdict = f"🚨 DEEPFAKE DETECTED ({deepfake_score:.2%} confidence)"
            color = "red"
        else:
            verdict = f"✅ REAL IMAGE ({realism_score:.2%} confidence)"
            color = "green"
        
        return prediction, verdict
        
    except Exception as e:
        return {"Error": 1.0}, f"❌ Prediction failed: {str(e)}"

# Create the Gradio interface
with gr.Blocks(theme=gr.themes.Soft(), title="Jerry - Deepfake Detector") as demo:
    gr.Markdown(
        """
        # 🕵️ Jerry - Deepfake Detection Tool
        **Upload an image to check if it's real or AI-generated!**
        
        """
    )
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                type="filepath", 
                label="Upload Image",
                height=300
            )
            analyze_btn = gr.Button("🔍 Analyze Image", variant="primary")
        
        with gr.Column():
            results_output = gr.Label(
                label="Detection Results",
                num_top_classes=2
            )
            verdict_output = gr.Textbox(
                label="Verdict",
                interactive=False
            )
    
    # Set up the analysis function
    analyze_btn.click(
        fn=predict_deepfake,
        inputs=image_input,
        outputs=[results_output, verdict_output]
    )
    
    gr.Markdown(
        """
        ---
        **How it works:**
        - Upload any facial image
        - Jerry analyzes it and give appropriate verdict
        - Returns confidence scores for "Deepfake" vs "Realism"
        
        **Note:** The model loads only once when first used, then runs quickly for subsequent predictions!
        """
    )

# Launch the app
if __name__ == "__main__":
    print("🚀 Starting Jerry - Deepfake Detection App...")
    print("Model will load on first prediction...")
    
    demo.launch(
        share=False,
        server_name="127.0.0.1",  # Changed from 0.0.0.0 to localhost
        server_port=7860,
        show_error=True
    )