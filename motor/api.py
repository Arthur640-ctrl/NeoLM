from fastapi import FastAPI
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from models.registery import models_registery
import uuid

app = FastAPI(
    title="NeoLM API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

AVAILABLE_MODELS = models_registery.models
LOADED_MODELS = []

# Routes
@app.get("/")
def root():
    return {
        "status": "online",
        "name": "NeoLM API",
        "version": "1.0.0"
    }

@app.get("/health")
def health():
    return {
        "status": "ok"
    }

@app.get("/models")
def get_models():
    return [
        {
            "instance_id": model["instance_id"],
            "model_id": model["model_id"],
        }
        for model in LOADED_MODELS
    ]

@app.post("/model/load")
def load_model(
    model_path: str,
    tokenizer_path: str,
    model_id: str
):
    model_registration_infos = None

    for model in AVAILABLE_MODELS:
        if model["name"] == model_id:
            model_registration_infos = model
            break

    if model_registration_infos is None:
        raise HTTPException(
            status_code=404,
            detail=f"Modèle '{model_id}' introuvable dans Models_Registery."
        )

    instance_id = str(uuid.uuid4())

    try:
        # Création du modèle avec le tokenizer
        model_instance = model_registration_infos["model"](
            tokenizer_path=tokenizer_path
        )

        # Chargement du checkpoint
        model_instance.load(
            path=model_path
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Impossible de charger le modèle : {str(e)}"
        )

    LOADED_MODELS.append({
        "instance_id": instance_id,
        "model_id": model_id,
        "model": model_instance,
        "tokenizer_path": tokenizer_path,
        "model_path": model_path,
    })

    return {
        "success": True,
        "instance_id": instance_id,
        "model_id": model_id
    }

@app.post("/model/generate")
def generate(
    instance_id: str,
    steps: int,
    temperature: float,
    topk: int,
    input: str
):
    model_registration = None

    for model in LOADED_MODELS:

        if model["instance_id"] == instance_id:

            model_registration = model
            break


    # Instance inexistante
    if model_registration is None:

        raise HTTPException(
            status_code=404,
            detail=(
                f"Instance '{instance_id}' "
                "introuvable parmi les modèles chargés."
            )
        )


    model_instance = model_registration["model"]


    try:

        # Génération
        output = model_instance.generate(
            user_input=input,
            steps=steps,
            temperature=temperature,
            topk=topk
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la génération : {str(e)}"
        )


    return {
        "success": True,
        "instance_id": instance_id,
        "output": output
    }

@app.get("/model/ids")
def get_model_ids():
    return [
        model["name"]
        for model in AVAILABLE_MODELS
    ]

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8700,
    )