import os
import json
import tempfile
import base64
import logging
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from huggingface_hub import login
from dotenv import load_dotenv  # <-- CHANGE 1: Added import

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class Instance(BaseModel):
    """
    Defines the structure for a single prediction request instance.
    It expects a base64-encoded video string and an optional prompt.
    """

    video_content: str = Field(
        ...,
        description="A base64-encoded string representing the video file.",
        examples=["aW52YWxpZCB2aWRlbyBjb250ZW50..."],
    )
    prompt: Optional[str] = Field(
        None,
        description="An optional custom prompt to guide the video analysis. If not provided, a default prompt is used.",
        examples=["Analyze the key moments in this video."],
    )


class PredictionPayload(BaseModel):
    """
    This is the top-level request model that Vertex AI expects.
    It contains a list of one or more instances to be processed.
    """

    instances: List[Instance]


# --- Global Variables & Model Loading ---

app = FastAPI(
    title="AI Swing Vision API",
    description="An API for analyzing videos using the Qwen-VL Vision Language Model.",
    version="1.0.0",
)


DEFAULT_PROMPT = """

"""

# --- Model and Processor Initialization ---
MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
model = None
processor = None


@app.on_event("startup")
def load_model():
    """
    This function is called when the FastAPI application starts.
    It logs into Hugging Face and then loads the model and processor into memory.
    """
    global model, processor
    try:
        # --- START OF SECURE TOKEN HANDLING ---
        load_dotenv()  # <-- CHANGE 2: Load variables from .env file
        hf_token = os.getenv(
            "HUGGING_FACE_TOKEN"
        )  # <-- CHANGE 3: Get token from environment
        # --- END OF SECURE TOKEN HANDLING ---

        if hf_token:
            logging.info("HUGGING_FACE_TOKEN found. Logging in...")
            login(token=hf_token)
            logging.info("Successfully logged into Hugging Face.")
        else:
            logging.warning(
                "HUGGING_FACE_TOKEN environment variable not set. Proceeding without login."
            )

        # Check for GPU availability
        if not torch.cuda.is_available():
            logging.warning(
                "CUDA not available. Running on CPU. This will be very slow."
            )
            device = "cpu"
            dtype = torch.float32
        else:
            device = "auto"
            dtype = torch.bfloat16
            logging.info(
                f"CUDA is available. GPU detected: {torch.cuda.get_device_name(0)}"
            )

        logging.info(f"Loading model: {MODEL_NAME}. This may take a few minutes...")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_NAME, torch_dtype=dtype, device_map=device
        )
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        logging.info("Model and processor loaded successfully.")

    except Exception as e:
        logging.critical(f"FATAL: Could not load model. Error: {e}", exc_info=True)


# --- API Endpoints ---


@app.get(os.environ.get("AIP_HEALTH_ROUTE", "/health"), status_code=200)
def health() -> Dict[str, str]:
    """
    Health check endpoint required by Vertex AI.
    It checks if the model and processor have been loaded successfully.
    """
    if model is None or processor is None:
        raise HTTPException(
            status_code=503, detail="Model is not ready or failed to load."
        )
    return {"status": "healthy"}


@app.post(os.environ.get("AIP_PREDICT_ROUTE", "/predict"))
async def predict(payload: PredictionPayload) -> Dict[str, List[Any]]:
    """
    The main prediction endpoint for processing video analysis requests.
    """
    if model is None or processor is None:
        raise HTTPException(
            status_code=503, detail="Model is not available. Please check server logs."
        )

    try:
        instance = payload.instances[0]
    except (IndexError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid payload format. Expected 'instances' list with at least one item.",
        )

    prompt_to_use = instance.prompt if instance.prompt else DEFAULT_PROMPT
    logging.info(
        f"Using {'custom' if instance.prompt else 'default'} prompt for analysis."
    )

    video_path = None
    try:
        try:
            video_bytes = base64.b64decode(instance.video_content)
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=400, detail="Invalid base64 string for video_content."
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video_file:
            tmp_video_file.write(video_bytes)
            video_path = tmp_video_file.name

        logging.info(f"Analyzing video from temp file: {video_path}...")
        inputs = processor(
            text=prompt_to_use, videos=[video_path], return_tensors="pt"
        ).to(model.device, model.dtype)

        generated_ids = model.generate(
            **inputs, max_new_tokens=2048
        )  # Increased tokens for detailed JSON
        response_text = processor.decode(generated_ids[0], skip_special_tokens=True)
        logging.info("Successfully generated response from model.")

        try:
            json_start_index = response_text.find("```json")
            if json_start_index != -1:
                json_block = response_text[json_start_index + len("```json") :]
                json_end_index = json_block.find("```")
                json_str = json_block[:json_end_index].strip()
            else:
                json_start_index_raw = response_text.find("{")
                json_end_index_raw = response_text.rfind("}") + 1
                if json_start_index_raw == -1:
                    raise ValueError("No JSON object found in the model response.")
                json_str = response_text[json_start_index_raw:json_end_index_raw]

            parsed_json = json.loads(json_str)
        except (ValueError, json.JSONDecodeError) as json_error:
            logging.error(
                f"Failed to parse JSON from model response. Error: {json_error}"
            )
            logging.error(f"Model raw response: {response_text}")
            raise HTTPException(
                status_code=500,
                detail="Model returned a response that could not be parsed as JSON.",
            )

        return {"predictions": [parsed_json]}

    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        logging.error(
            f"An unexpected error occurred during prediction: {e}", exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
    finally:
        if video_path and os.path.exists(video_path):
            os.remove(video_path)
            logging.info(f"Cleaned up temporary file: {video_path}")
