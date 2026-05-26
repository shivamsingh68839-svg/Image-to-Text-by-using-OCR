import gradio as gr
from main import ocr_image

def predict(image):
    return ocr_image(image)

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath", label="Upload Image"),
    outputs=gr.Textbox(label="Extracted Text"),
    title="AI OCR using TrOCR (Hugging Face)",
    description="Upload printed or handwritten text images",
    examples=[["dataset/test/sample1.jpg"]]
)

if __name__ == "__main__":
    iface.launch()