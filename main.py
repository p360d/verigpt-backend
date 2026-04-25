from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, HttpUrl
from typing import List, Literal, Optional
import os
import re

# =========================================================
# VeriGPT Backend MVP - FastAPI
# =========================================================
# Este backend expone tres endpoints base:
# - GET /health
# - POST /analyze
# - GET /version
#
# En esta primera versión:
# - acepta análisis de URL o texto
# - valida entrada
# - devuelve un resultado estructurado
# - deja lista la integración futura con OpenAI y motor de búsqueda
#
# Instalación sugerida:
# pip install fastapi uvicorn pydantic python-dotenv
#
# Ejecución local:
# uvicorn main:app --reload --host 0.0.0.0 --port 8000
# =========================================================

APP_NAME = "VeriGPT Backend MVP"
APP_VERSION = "0.1.0"

FRONTEND_ALLOWED_ORIGINS = os.getenv(
    "FRONTEND_ALLOWED_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://127.0.0.1:5500,http://localhost:5500,https://verigpt.proteccion360digital.com/"
).split(",")

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="Backend MVP para verificación preliminar de noticias, enlaces y contenidos sospechosos."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in FRONTEND_ALLOWED_ORIGINS],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# Modelos de entrada y salida
# =========================================================
class AnalyzeRequest(BaseModel):
    type: Literal["url", "text"] = Field(..., description="Tipo de análisis")
    content: str = Field(..., min_length=5, max_length=12000, description="URL o texto a analizar")
    context: Optional[str] = Field(None, max_length=3000, description="Contexto adicional opcional")


class SourceItem(BaseModel):
    title: str
    url: str


class AnalyzeResponse(BaseModel):
    status: Literal[
        "probably_reliable",
        "doubtful",
        "probably_false",
        "insufficient_evidence",
        "requires_additional_validation"
    ]
    confidence: Literal["high", "medium", "low"]
    summary: str
    findings: List[str]
    sources: List[SourceItem]
    recommendation: str
    disclaimer: str


# =========================================================
# Utilidades básicas
# =========================================================
def looks_like_url(value: str) -> bool:
    pattern = re.compile(
        r"^(https?:\/\/)?(([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,})(:\d+)?(\/.*)?$"
    )
    return bool(pattern.match(value.strip()))


def normalize_url(url: str) -> str:
    url = url.strip()
    if not url.startswith("http://") and not url.startswith("https://"):
        url = f"https://{url}"
    return url


def detect_basic_risk_signals(content: str, analysis_type: str) -> List[str]:
    findings = []
    text = content.lower()

    alarm_words = [
        "urgente", "impactante", "última hora", "comparte", "difunde",
        "nos ocultan", "escándalo", "fraude masivo", "confirmado", "100% real"
    ]

    if any(word in text for word in alarm_words):
        findings.append("El contenido presenta lenguaje potencialmente alarmista o sensacionalista.")

    if analysis_type == "text":
        if len(content.split()) < 12:
            findings.append("El contenido es muy breve; puede no ser suficiente para una validación sólida.")

        if "http" not in text and "www." not in text:
            findings.append("No se identifica una fuente o enlace explícito dentro del contenido analizado.")

    if analysis_type == "url":
        if re.search(r"bit\.ly|tinyurl|t\.co|goo\.gl|ow\.ly", text):
            findings.append("La URL parece utilizar un acortador; conviene validar su destino real.")

        if re.search(r"login|verify|secure|update-account|confirm", text):
            findings.append("La URL contiene patrones que podrían asociarse a páginas sensibles o de suplantación.")

    if not findings:
        findings.append("No se detectaron señales obvias en esta revisión preliminar, pero se requiere contraste adicional.")

    return findings


def build_preliminary_assessment(findings: List[str]) -> tuple[str, str, str]:
    joined = " ".join(findings).lower()

    high_risk_terms = ["acortador", "suplantación", "alarmista", "no se identifica una fuente"]
    medium_risk_terms = ["muy breve", "requiere contraste adicional"]

    if any(term in joined for term in high_risk_terms):
        return (
            "doubtful",
            "medium",
            "El contenido presenta señales que justifican una validación adicional antes de compartirlo o utilizarlo como referencia."
        )

    if any(term in joined for term in medium_risk_terms):
        return (
            "requires_additional_validation",
            "low",
            "El contenido no aporta suficiente contexto o respaldo para una conclusión confiable en esta etapa preliminar."
        )

    return (
        "insufficient_evidence",
        "low",
        "No hay evidencia suficiente para emitir un juicio sólido con esta revisión inicial."
    )


def build_mock_sources(analysis_type: str, content: str) -> List[SourceItem]:
    if analysis_type == "url":
        return [
            SourceItem(title="Fuente analizada", url=normalize_url(content)),
        ]

    return [
        SourceItem(title="Búsqueda externa pendiente de integración", url="https://example.com/source-validation"),
    ]


# =========================================================
# Punto de integración futura con OpenAI
# =========================================================
def analyze_with_llm_and_search(content: str, analysis_type: str, context: Optional[str]) -> dict:
    """
    En la siguiente fase, esta función debe:
    1. Extraer claims o afirmaciones verificables.
    2. Consultar OpenAI para análisis estructurado.
    3. Consultar un motor de búsqueda o fuentes confiables.
    4. Devolver resumen, hallazgos, fuentes y recomendación.

    Por ahora devuelve un resultado preliminar construido con reglas simples.
    """
    findings = detect_basic_risk_signals(content, analysis_type)
    status, confidence, summary = build_preliminary_assessment(findings)

    recommendation = (
        "No compartir ni tomar decisiones con base en este contenido hasta contrastarlo con una fuente oficial, medio confiable o evidencia adicional."
        if status in ["doubtful", "probably_false", "requires_additional_validation", "insufficient_evidence"]
        else "El contenido no presenta señales preliminares relevantes, pero aún conviene validar el contexto."
    )

    return {
        "status": status,
        "confidence": confidence,
        "summary": summary,
        "findings": findings,
        "sources": build_mock_sources(analysis_type, content),
        "recommendation": recommendation,
        "disclaimer": "Este resultado es automatizado y orientativo. No reemplaza verificación humana, periodística, técnica, jurídica o forense."
    }


# =========================================================
# Endpoints
# =========================================================
@app.get("/")
def root():
    return {
        "message": APP_NAME,
        "version": APP_VERSION,
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": APP_NAME,
        "version": APP_VERSION
    }


@app.get("/version")
def version():
    return {
        "name": APP_NAME,
        "version": APP_VERSION
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest):
    content = payload.content.strip()

    if payload.type == "url":
        if not looks_like_url(content):
            raise HTTPException(status_code=400, detail="El contenido enviado no tiene formato de URL válido.")
        content = normalize_url(content)

    if payload.type == "text" and len(content.split()) < 3:
        raise HTTPException(status_code=400, detail="El texto es demasiado corto para un análisis preliminar útil.")

    result = analyze_with_llm_and_search(
        content=content,
        analysis_type=payload.type,
        context=payload.context
    )

    return AnalyzeResponse(**result)


# =========================================================
# Mejoras sugeridas para la siguiente fase
# =========================================================
# 1. Integrar OpenAI API para extracción de claims y resumen explicativo.
# 2. Integrar Brave Search API o fuente equivalente.
# 3. Añadir logging estructurado.
# 4. Añadir rate limiting.
# 5. Añadir captcha o protección anti abuso.
# 6. Guardar consultas en base de datos.
# 7. Crear endpoints separados: /analyze-url y /analyze-text si lo prefieres.
# 8. Añadir sistema de scoring más robusto.
# 9. Añadir manejo de reputación de dominios y análisis de enlaces.
# 10. Preparar despliegue en Render, Railway o VPS.
