import torch
import base64
import pypdfium2 as pdfium
import io
from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
from app.config import OCR_MODEL_NAME

class OCRService:
    def __init__(self, model_name=OCR_MODEL_NAME):
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float32 if self.device == "mps" else torch.bfloat16
        
        self.model = LightOnOcrForConditionalGeneration.from_pretrained(model_name, torch_dtype=self.dtype).to(self.device)
        self.processor = LightOnOcrProcessor.from_pretrained(model_name)

        print(f"Tải thành công model {model_name}")

    def processing_data(self, path_input_file):
        content = ""

        pdf = pdfium.PdfDocument(path_input_file)
        num_pages = len(pdf)

        try:
            for i in range(num_pages):
                page = pdf[i]
                pil_image = page.render(scale=2.0).to_pil()
                page.close()

                buffer = io.BytesIO()
                pil_image.save(buffer, format="PNG")
                image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                pil_image.close()
                buffer.close()

                conversation = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "url": f"data:image/png;base64,{image_base64}"},
                        {"type": "text", "text": "Extract all text from this document and convert to markdown format."}
                    ]
                }]

                inputs = self.processor.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )

                inputs = {k: v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device) for k, v in inputs.items()}

                output_ids = self.model.generate(**inputs, max_new_tokens=1024)
                generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
                output_text = self.processor.decode(generated_ids, skip_special_tokens=True)

                content += output_text + "\n"
        finally:
            pdf.close()

        return content