import logging
import joblib

class MLPModelHandler:

    def __init__(self, model_save_path):
        logging.info("Loading MLP model from file.")
        try:
            self.model = joblib.load(model_save_path)
            logging.info("MLP model loaded successfully.")
        except Exception as e:
            logging.error(f"Failed to load MLP model: {str(e)}")
            raise RuntimeError("Failed to load the MLP model.")

    def predict(self, X):
        """
        Predice las clases para los datos proporcionados.

        Args:
            X (list or np.ndarray): Datos de entrada para la predicción.

        Returns:
            predictions (np.ndarray): Predicciones del modelo.
        """
        return self.model.predict(X)
