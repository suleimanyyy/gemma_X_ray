import streamlit as st
from transformers import pipeline
from PIL import Image
import torch
from huggingface_hub import snapshot_download
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
from dotenv import load_dotenv




# Configure 4-bit quantization
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)




def main():
  st.set_page_config(page_title="Medical Gemma X-Ray Analyzer", layout="centered")
  st.title("🏥 Medical X-Ray Analyzer")
  st.write("Analyze X-ray images using MedGemma AI model")
  uploaded_file = st.file_uploader("Upload an X-ray image", type=["jpg", "jpeg", "png"])
  if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="uploaded_x-ray image", width="content")
  if st.button("Analyze X-Ray", type="primary"):
    with st.spinner("Analyzing image... Please wait"):
          # Configure 4-bit quantization
      quant_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.bfloat16,
      bnb_4bit_use_double_quant=True
      )


      pipe = pipeline(
      "image-text-to-text",
      model="google/medgemma-1.5-4b-it",
      torch_dtype=torch.bfloat16,
      device="auto",
      quant_config=quant_config,
      token = os.getenv('gated_token')
      )
      messages = [
          {
              "role": "system",
              "content": [{"type": "text", "text": "You are an expert radiologist."}]
          },
          {
              "role": "user",
              "content": [
                  {"type": "text", "text": "Describe this X-ray"},
                  {"type": "image", "image": image}
              ]
          }
      ]
      output = pipe(text=messages, max_new_tokens=2000)

      result = output[0]["generated_text"][-1]["content"]
      st.write(result)


if __name__ == "__main__":
  main()