from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import requests
import torch
import os

# Choose model
# microsoft/trocr-base-printed     -> Good for printed text
# microsoft/trocr-base-handwritten -> Good for handwriting
MODEL_NAME = "microsoft/trocr-base-handwritten"

print("Loading model and processor...")
processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


def ocr_image(image_path):
    """Perform OCR on a single image"""
    try:
        # Load image
        image = Image.open(image_path).convert("RGB")

        # Process image
        pixel_values = processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device)

        # Generate text
        generated_ids = model.generate(
            pixel_values,
            max_length=128,  # Adjust based on text length
            num_beams=4,  # Beam search
            early_stopping=True
        )

        # Decode
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return generated_text.strip()

    except Exception as e:
        return f"Error: {str(e)}"


# ============== USAGE ==============
if __name__ == "__main__":
    # Test on single image
    image_path = "dataset/test/sample1.jpg"  # Change this
    if os.path.exists(image_path):
        text = ocr_image(image_path)
        print(f"\nImage: {image_path}")
        print(f"Extracted Text: {text}")
    else:
        print("Test image not found. Using sample from IAM...")
        # Sample image
        url = "https://fki.tic.heia-fr.ch/static/img/a01-122-02.jpg"
        image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

        generated_ids = model.generate(pixel_values, max_length=64)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        print("Sample Text:", text)