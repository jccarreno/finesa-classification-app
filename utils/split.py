from collections import Counter
from sklearn.utils import resample
from sklearn.model_selection import train_test_split

def split_balanced(text_features, labels, test_size=0.2, random_state=42):
    """
    Splits the data into training and testing sets, ensuring all classes are present in both sets.

    Args:
        text_features: Feature matrix (document × word or vector).
        labels: List of corresponding labels.
        test_size (float): Proportion of the test set.
        random_state (int): Seed for reproducibility.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    # Contar las muestras por clase
    class_counts = Counter(labels)
    unique_classes = list(class_counts.keys())

    # Crear listas para entrenar y probar
    X_train, y_train, X_test, y_test = [], [], [], []

    for cls in unique_classes:
        # Filtrar los datos de la clase actual
        cls_indices = [i for i, label in enumerate(labels) if label == cls]
        cls_features = [text_features[i] for i in cls_indices]
        cls_labels = [labels[i] for i in cls_indices]

        # Si solo hay un ejemplo, duplicarlo para que aparezca en ambos conjuntos
        if len(cls_indices) == 1:
            cls_features = resample(cls_features, n_samples=2, random_state=random_state)
            cls_labels = resample(cls_labels, n_samples=2, random_state=random_state)

        # Dividir los datos de la clase actual
        cls_X_train, cls_X_test, cls_y_train, cls_y_test = train_test_split(
            cls_features, cls_labels, test_size=test_size, random_state=random_state
        )

        # Agregar a las listas globales
        X_train.extend(cls_X_train)
        y_train.extend(cls_y_train)
        X_test.extend(cls_X_test)
        y_test.extend(cls_y_test)

    return X_train, X_test, y_train, y_test