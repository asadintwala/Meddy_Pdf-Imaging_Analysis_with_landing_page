from fastapi import FastAPI, Form, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from llm.llm_config import invoke_with_retry, memory  # ✅ Import memory from llm_config.py
from llm.llm_config import imaging_invoke_with_retry
from data_processing.parsing import extract
import logging
import shutil
import tempfile
import os, re, json
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image as PILImage
from pydantic import BaseModel
from typing import List, Dict, Any
from data_processing.image_preprocessing import (
    validate_filetype,
    load_dicom_as_pil,
    resize_for_display,
)
from data_processing.image_enhancement import preprocess_for_llm
from llm.imaging_validation import validate_and_log_imaging_output
from utils.imaging_utils import save_upload, pil_to_base64, run_blocking

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# sys.path.append(os.path.dirname(os.path.dirname(__file__)))
last_report_text = None
last_history_text = None

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "Meddy backend is live!"}

@app.post("/chat/")
async def chat_with_report(
    file: UploadFile = File(...),
    user_input: str = Form(default='Please explain this report.'),
    medical_history: str = Form("")
):
    
    global last_report_text, last_history_text

    try:
        if not user_input.strip():
            raise HTTPException(status_code=400, detail="User input cannot be empty")

        # Save file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        # Extract report text
        parsed_result = extract(tmp_path)
        report_text = "\n\n".join([page.text for page in parsed_result.pages])
        logger.info("Parsed text from uploaded PDF")

        last_report_text = report_text

        try:
            os.remove(tmp_path)
        except Exception as e:
            logger.warning(f"Failed to delete temp file: {e}")

        # Build LLM input
        final_input = (
            f"Here is a patient's medical report:\n\n{report_text}\n\n"
            f"Patient's medical history: {medical_history or 'Not provided'}\n\n"
            f"Patient's query: {user_input}"
        )

        last_history_text = medical_history
        # LLM call (memory handled inside invoke_with_retry)
        raw_response = invoke_with_retry({"input": final_input}).get("text", "")

        # 🧹 Strip markdown triple-backticks and parse JSON
        cleaned = re.sub(r"^```json|```$", "", raw_response.strip()).strip()

        try:
            structured = json.loads(cleaned)
        except Exception as e:
            logger.warning(f"Failed to parse LLM output as JSON: {e}")
            structured = {"unstructured": raw_response}

        return JSONResponse({
            "status": "success",
            # "response": raw_response,
            "structured_data": structured
        })

    except Exception as e:
        logger.error(f"Error processing chat: {e}")
        return JSONResponse({
            "status": "error",
            "error": str(e)
        }, status_code=500)

@app.post("/cardio_view")
async def cardio_view():
    global last_report_text, last_history_text

    try:
        # Get last parsed report text from memory (set in /chat/)
        if not last_report_text:
            raise HTTPException(status_code=400, detail="No report available. Upload a report first.")
        
        # 📝 Build combined input (report + history if exists)
        combined_input = f"Medical Report:\n{last_report_text}\n\n"
        if last_history_text:
            combined_input += f"Patient Medical History:\n{last_history_text}\n\n"

        # Specialist prompt for cardiology
        cardio_prompt = f"""
        You are Meddy, an AI assistant specialized in cardiology.

        **CRITICAL FIRST STEP: Check for Cardiac Relevance**
        Before analyzing, you MUST first determine if this report contains ANY cardiology-relevant parameters:
        - **Blood Tests**: Lipid profile, cholesterol, LDL, HDL, triglycerides, VLDL, cardiac enzymes (Troponin, CK-MB, NT-proBNP), electrolytes affecting heart (sodium/potassium), hemoglobin/anemia markers, etc.
        - **Imaging**: ECG, Echo, cardiac MRI, stress tests, etc.
        - **Specialized**: Heart rate, blood pressure, cardiac function tests, etc.

        Task:
        - Extract **only cardiology-relevant parameters** from the report
        - Include both **normal and abnormal values**
        - If **no cardiology-relevant parameters** are present in the report, return the JSON with:
            - greeting (with patient name if available)
            - overview: "No cardiology-relevant parameters were found in this report."
            - abnormalities: "None detected."
            - abnormalParameters: []  (empty array)
            - patient'sInsights: []  (empty array)
            - theGoodNews: "Your report does not show any cardiology-related concerns."
            - clearNextSteps: "No cardiac-specific action needed based on this report. Please continue routine check-ups as advised by your physician."
            - whenToWorry: "No immediate concerns related to heart health from this report."
            - meddysTake: "Great news! This report doesn’t flag any heart-related issues."
        - Return data strictly in the following JSON structure:

        {{
          "greeting": "Hello [Patient Name], here is the interpretation of your report from a cardiology perspective.",
          "overview": "A concise summary of cardiac health from the report.",
          "abnormalities": "A sentence introducing abnormal findings (if any).",
          "abnormalParameters": [
            {{
              "name": "Parameter name",
              "value": "Observed value",
              "range": "Reference range",
              "status": "high/low/normal",
              "description": "Cardiology-specific explanation."
            }}
          ],
          "patient'sInsights": [
            "Bullet point insights explained simply for the patient."
          ],
          "theGoodNews": "Positive cardiac-related findings (normal values).",
          "clearNextSteps": "Actionable suggestions to improve/maintain cardiac health.",
          "whenToWorry": "Red flag symptoms or when immediate consultation is required.",
          "meddysTake": "Friendly encouraging comment from Meddy."
        }}

        Medical Report + History (extract only cardiac-relevant info):
        {combined_input}
        """

        raw_response = invoke_with_retry({"input": cardio_prompt}).get("text", "")

        # Clean JSON from LLM output
        cleaned = re.sub(r"^```json|```$", "", raw_response.strip()).strip()
        try:
            structured = json.loads(cleaned)
        except Exception as e:
            logger.warning(f"Failed to parse LLM output as JSON: {e}")
            structured = {"unstructured": raw_response}

        return JSONResponse({
            "status": "success",
            "structured_data": structured
        })

    except Exception as e:
        logger.error(f"Error in cardio_view: {e}")
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)

@app.post("/followup/")
async def followup_chat(
    user_input: str = Form(...)
):
    try:
        if not user_input.strip():
            raise HTTPException(status_code=400, detail="Follow-up input cannot be empty")

        # Inject system prompt-style user input
        final_prompt = (
            "You have already analyzed and summarized the patient's medical report earlier. "
            "Now the patient is asking a follow-up question related to that summary.\n\n"

            "First, detect the intent behind the follow-up:\n"
            "- If it's a greeting like 'hello', 'hi', or 'hey': respond briefly and kindly, no summary.\n"
            "- If it's a goodbye like 'bye', 'see you', 'thanks': reply warmly and say you're here if they need anything.\n"
            "- If it's a real question (like about cholesterol or vitamin D): respond specifically based on the earlier medical report summary.\n\n"

            "📌 Important Rules:\n"
            "- DO NOT repeat the full medical summary again.\n"
            "- Keep your answers short, clear, and human. No essays.\n"
            "- Use simple, everyday language — imagine you're explaining it to someone who isn't from a medical background.\n"
            "- Refer to exact values if needed (e.g., 'your LDL was 119 mg/dL').\n"
            "- Be warm, friendly, and professional.\n"
            "- Personalize the answer if the patient's name is known.\n\n"

            f"Follow-up question from the patient: {user_input}"
        )

        response = invoke_with_retry({"input": final_prompt})

        return JSONResponse({
            "status": "success",
            "response": response.get("text", str(response))
        })

    except Exception as e:
        logger.error(f"Error in follow-up: {e}")
        return JSONResponse({
            "status": "error",
            "error": str(e)
        }, status_code=500)

# --------------------------------------------------------------------
# Response Model
# --------------------------------------------------------------------
class AnalyzeResponse(BaseModel):
    status: str
    num_files: int
    file_types: List[str]
    thumbnails: List[str]  # base64 PNGs
    llm_output: Dict[str, Any]

@app.post("/imaging/", response_model=AnalyzeResponse)
async def analyze(
    files: List[UploadFile] = File(...),
    user_input: str = Form(default="Please explain this report."),
    medical_history: str = Form("")
):
    """
    Accept multiple imaging files (max 5).
    Supports: JPG, PNG, DICOM (.dcm).
    NOW WITH ENHANCED PROMPTING AND VALIDATION!
    """
    if len(files) > 5:
        raise HTTPException(status_code=400, detail="You can upload up to 5 files at a time.")

    tmp_paths, slices, file_types = [], [], []
    total_bytes = 0

    try:
        # 1. Save + preprocess files
        for file in files:
            tmp_path = save_upload(file)
            tmp_paths.append(tmp_path)
            
            # Track total size
            try:
                total_bytes += os.path.getsize(tmp_path)
            except Exception:
                pass

            if total_bytes > 100 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="Total upload size exceeds 100MB limit.")

            file_type = validate_filetype(file.filename)
            file_types.append(file_type)

            # Load image
            if file_type == "image":
                img = await run_blocking(PILImage.open, tmp_path)
            elif file_type == "dicom":
                img = await run_blocking(load_dicom_as_pil, tmp_path)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.filename}")
            
            # ✅ NEW: Enhance image for better LLM interpretation
            enhanced_img = await run_blocking(preprocess_for_llm, img, file_type)
            slices.append(enhanced_img)

        if not slices:
            raise HTTPException(status_code=400, detail="No valid slices extracted.")

        # 2. Resize for display + base64
        thumbs = [pil_to_base64(resize_for_display(s, 400)) for s in slices]

        # 3. Build image map
        image_map = "\n".join([
            f"Image {i+1}: filename={os.path.basename(files[i].filename)}, type={file_types[i]}" 
            for i in range(len(slices))
        ])

        # ✅ NEW: Enhanced prompt with systematic guidance
        final_input_for_imaging = (
            f"CRITICAL: Follow the systematic radiograph reading protocol exactly.\n\n"
            f"=== IMAGES TO ANALYZE ===\n"
            f"{image_map}\n\n"
            f"=== PATIENT CONTEXT ===\n"
            f"Medical history: {medical_history or 'Not provided'}\n"
            f"Patient query: {user_input}\n\n"
            f"=== KEY REMINDERS ===\n"
            f"1. Look for cortical breaks before diagnosing fracture\n"
            f"2. Joint space narrowing + sclerosis + osteophytes = ARTHRITIS, not fracture\n"
            f"3. State 'No acute fracture identified' if none is present\n"
            f"4. Only report devices (casts/splints) if ACTUALLY VISIBLE in images\n"
            f"5. Complete the ABCS systematic review for ALL images\n\n"
            f"Now perform your analysis following the systematic protocol."
        )
        
        # 4. Call LLM
        logger.info(f"Sending {len(slices)} images to LLM for analysis")
        llm_output = await run_blocking(
            imaging_invoke_with_retry,
            final_input_for_imaging,
            slices,
        )

        # ✅ NEW: Validate output for consistency
        logger.info("Validating LLM output for consistency")
        validated_output = validate_and_log_imaging_output(llm_output)

        # Log validation results
        if validated_output.get("_validation", {}).get("errors"):
            logger.error(f"Validation errors found: {validated_output['_validation']['errors']}")
        
        # 5. Return response
        return {
            "status": "ok",
            "num_files": len(files),
            "file_types": file_types,
            "thumbnails": thumbs,
            "llm_output": validated_output,
        }

    except Exception as e:
        logger.exception("Imaging analysis failed")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Cleanup temp files
        for path in tmp_paths:
            try:
                shutil.rmtree(os.path.dirname(path), ignore_errors=True)
            except Exception:
                pass

@app.get('/health/', tags=["health"])
async def health_check():
    """Check the health of the API and memory connection."""
    try:
        # Optionally, ping chat_chain or memory here if needed
        test_message = "ping"
        test_response = invoke_with_retry({"input": test_message})
        if test_response and "text" in test_response:
            logger.info("Health check passed: LLM responded successfully.")
            return JSONResponse({
                "status": "healthy",
                "llm_status": "responsive",
                "message": "API is up and running 🚀"
            })
        else:
            logger.warning("LLM responded but no text found.")
            return JSONResponse({
                "status": "degraded",
                "llm_status": "unresponsive",
                "message": "API is running, but LLM didn’t return a valid response ⚠️"
            }, status_code=206)
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse({
            "status": "unhealthy",
            "llm_status": "down",
            "message": "LLM or system issue detected ❌",
            "error": str(e)
        }, status_code=500)
