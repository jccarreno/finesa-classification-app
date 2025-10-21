import logging
from transformers import BertTokenizer, BertModel

class BERTVectorizer:
    """
    BERT-based vectorizer for generating embeddings from text.
    """
    def __init__(self, model_name):
        """
        Initializes the BERT tokenizer and model for text vectorization.

        Args:
            model_name (str): The name of the pre-trained BERT model.
        """
        logging.info("Initializing BERT Vectorizer.")
        self.device = 'cpu'

        try:
            # Load the tokenizer and model
            self.tokenizer = BertTokenizer.from_pretrained(model_name)
            self.model = BertModel.from_pretrained(model_name)
            self.model.to(self.device)

            # Add custom tokens if necessary
            self.special_tokens = ['allianz', 'bolivar', 'colpatria', 'equidad', 'hdi', 'liberty', 'mapfre',
                                   'mundial', 'previsora', 'sbs', 'seguros del estado', 'solidaria',
                                   'suramericana', 'zurich']

            self.tokenizer.add_tokens(self.special_tokens)
            self.model.resize_token_embeddings(len(self.tokenizer))

            logging.info("BERT Model and Tokenizer loaded successfully.")

        except Exception as e:
            logging.error(f"Error loading BERT model: {str(e)}")
            raise RuntimeError("Failed to load BERT model. Check model path or internet connection.")

    def vectorize(self, text):
        """
        Generates a BERT embedding for a single text.

        Args:
            text (str): The input text.

        Returns:
            np.ndarray: A single embedding with shape (1, 768).
        """
        # Tokenize and process the single text
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        # Perform inference (without gradient computation)
        outputs = self.model(**inputs)

        # Apply mean pooling to obtain a single embedding for the text
        document_embedding = outputs.last_hidden_state.mean(dim=1).detach().cpu().numpy()

        # Return the embedding as a 2D numpy array with shape (1, 768)
        return document_embedding