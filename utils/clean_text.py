import re
from unidecode import unidecode

def normalize_text(text: str) -> str:
    # Remove accents and special characters using unidecode
    text = unidecode(text)

    # Replace newlines and tabs with a single space
    text = re.sub(r'[\n\t]+', ' ', text)

    # Reemplazar espacios en blanco consecutivos con un solo espacio
    text = re.sub(r'\s+', ' ', text).strip()

    # Convert the text to lowercase
    return text.lower()

def extract_text_from_document(data):

    # Clean text for each page in the JSON data
    text_list = [normalize_text(page.text) for page in data.pages]

    # Combine all cleaned text into a single string
    text = ' '.join(text_list)

    return text
