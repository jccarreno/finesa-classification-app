from pydantic import BaseModel, Field
from typing import List, Optional

# Modelo para cada página, que contiene texto (simplificado)
class PageModel(BaseModel):
    text: str
    height: Optional[int] = None
    width: Optional[int] = None
    confidence: Optional[float] = None
    pageNumber: Optional[int] = None

# Modelo principal para la solicitud
class DocumentModel(BaseModel):
    pages: List[PageModel]  # Solo nos importa la lista de páginas
    regions: Optional[None] = None  # Puedes dejarlo como None o eliminarlo si no es relevante
