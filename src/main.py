import streamlit as st
from transformers import pipeline
from PIL import Image
import torch
from huggingface_hub import snapshot_download
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
from dataclasses import dataclass
from logger import logging
from dotenv import load_dotenv


# Configure 4-bit quantization
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

@dataclass
class MyGemmaModelConfig:
    model_path:str = os.path.join('artifacts', "my_local_gemma_model")
    tokenizer_path:str = os.path.join('artifacts', "my_local_tokenizer")

class MyGemmaModel:
    logging.info("Initializing MyGemmaModel with configuration.")
    def __init__(self, config:MyGemmaModelConfig):
        self.mygemmaconfig = config


    def initiate_model_download(self):
        logging.info("Initiating model download...")
        MODEL_ID = "google/gemma-4-31B-it"

        # Load model with 4-bit quantization
        quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True)

            
        model = pipeline(
            "image-text-to-text",
            model="google/medgemma-1.5-4b-it",
            dtype=torch.bfloat16,
            device="auto",
            quant_config=quant_config,
            token = os.getenv('gated_token'))
        
        logging.info("Model downloaded successfully. Saving model and tokenizer locally...")
        os.makedirs(os.dirname(self.mygemmaconfig.model_path), exist_ok=True)
        model.save_pretrained(self.mygemmaconfig.model_path)

        tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-31B-it")
        tokenizer.save_pretrained(self.mygemmaconfig.tokenizer_path)

        logging.info("Model and tokenizer saved successfully.")
        return self.mygemmaconfig.model_path, self.mygemmaconfig.tokenizer_path


if __name__ == "__main__":
    config = MyGemmaModel(MyGemmaModelConfig)
    model_path, tokenizer_path = config.initiate_model_download()
    print(f"Model downloaded and saved at: {model_path}")
    print(f"Tokenizer downloaded and saved at: {tokenizer_path}")
