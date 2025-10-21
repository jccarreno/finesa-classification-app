import os
import logging
from utils.vectorize import BERTVectorizer
from models.document import DocumentModel
from utils.mlp_model import MLPModelHandler
from fastapi import FastAPI, Body, HTTPException
from utils.clean_text import extract_text_from_document
from dotenv import load_dotenv

# Basic logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Bert model name
load_dotenv(dotenv_path="development.env")
BERT_MODEL_NAME = 'bert-base-uncased'

# Model path
model_path = os.getenv('MODEL_PATH')
if not model_path:
    logging.error("MODEL_PATH environment variable is not set. Exiting application.")
    raise RuntimeError("MODEL_PATH is not set. Please configure it in the environment.")

# Initialize the MLP model handler for classification
mlp_model_handler = MLPModelHandler(model_save_path=model_path)

# Initialize the BERT Vectorizer
bert_vectorizer = BERTVectorizer(model_name=BERT_MODEL_NAME)

# Initialize FastAPI application
app = FastAPI()

@app.post("/classifyDoc")
async def classify_documents(document: DocumentModel = Body(...)):
    try:
        # Prepare the text data for prediction
        text = extract_text_from_document(document)

        # Vectorize the texts using BERT
        text_features = bert_vectorizer.vectorize(text)

        # Make a prediction - Use the loaded model to classify the input text.
        prediction = mlp_model_handler.predict(text_features)
        logging.info(f"Prediction completed. Predicted class: {prediction[0]}")

        return {"class": prediction[0]}
    except HTTPException as e:
        logging.error(f"Exception: {str(e)}")
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail='An unexpected error occurred. Please try again later.')