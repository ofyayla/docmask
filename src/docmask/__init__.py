"""docmask — lokal vLLM destekli PII maskeleme (PDF / DOC / DOCX)."""
from .detectors import LLMDetector, LLMError, PatternRule, RegexDetector, VLLMClient
from .engine import LeakError, PIIMasker
from .masking import Strategy
from .models import DEFAULT_ENTITIES, EntityType, MaskResult, Span
from .ocr import AzureDocumentIntelligenceOCR, OcrEngine, OcrError, OcrResult, TesseractOCR

__version__ = "0.3.4"

__all__ = [
    "PIIMasker", "VLLMClient", "Strategy", "EntityType", "DEFAULT_ENTITIES", "MaskResult", "Span",
    "LeakError", "LLMError", "TesseractOCR", "AzureDocumentIntelligenceOCR", "OcrEngine", "OcrError", "OcrResult", "LLMDetector", "RegexDetector", "PatternRule", "__version__",
]
