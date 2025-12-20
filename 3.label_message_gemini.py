import json
from pydantic import BaseModel, Field
from typing import List, Optional
# ❗ New: Import the Gemini SDK and relevant types
from google import genai
from google.genai import types
from google.genai.errors import APIError

# --- Define the Schema (Stays the same) ---
class ClassifiedMessage(BaseModel):
    sender: str
    text: str
    label: Optional[str] = Field(
        description="The classification of the message (question, misconception, answer, other-<type>). Null if not applicable."
    )

class ClassifiedConversation(BaseModel):
    conversation_id: int
    messages: List[ClassifiedMessage]

class DatasetAnalysis(BaseModel):
    results: List[ClassifiedConversation]

# ❗ Function signature changes to use the Gemini model and client
def run_structured_output_gemini(input_file, output_file, model="gemini-2.5-pro"):
    # 1. Initialize the Gemini Client
    # The client automatically picks up the GEMINI_API_KEY environment variable.
    try:
        print("Initializing Gemini client...")
        client = genai.Client()
    except Exception as e:
        print(f"Error initializing Gemini client: {e}")
        print("Ensure the GEMINI_API_KEY environment variable is set.")
        return
    
    # 2. Load dataset (Remains the same)
    try:
        print(f"Loading input file: {input_file}")
        with open(input_file, "r") as f:
            data = json.load(f)
        print("Input file loaded successfully.")
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")
        return
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from {input_file}: {e}")
        return

    # 3. Prepare Data (Batching remains the same)
    BATCH_SIZE = 3
    sessions = data.get("sessions", [])
    convs = []
    
    print("Preparing conversations from the dataset...")
    for session in sessions:
        for q in session.get("questions", []):
            if q.get("messages"):
                # Use a combined unique ID for the conversation
                convs.append({
                    "conversation_id": len(convs) + 1, # Use a real ID here
                    "question_text": q.get("question_text", ""),
                    "messages": q["messages"]
                })

    if not convs:
        print("No conversations found to process.")
        return

    print(f"Total conversations prepared: {len(convs)}")
    # Split conversations into batches
    # ❗ Limiting to 50 batches for a reasonable example runtime
    batches = [convs[i:i + BATCH_SIZE] for i in range(0, len(convs), BATCH_SIZE)][:50] 
    all_results = []
 
    # Gemini API usage tracking is different and less direct than OpenAI's response object.
    # We will skip calculating estimated cost based on token usage in this example.
    print(f"Total conversations to process: {len(convs)} in {len(batches)} batches.")

    for batch_index, batch in enumerate(batches, 1):
        print(f"Processing batch {batch_index} of {len(batches)}...")

        conv_blocks = []
        for conv in batch:
            block = {
                # Use the generated ID
                "conversation_id": conv["conversation_id"], 
                "problem": conv["question_text"][:100],
                "messages": [
                    {"sender": m["sender"], "text": m["content"]}
                    for m in conv["messages"]
                ]
            }
            conv_blocks.append(block)

        # 4. Construct Prompt (Remains the same)
        prompt = f"""
        Analyze the following conversations from the course: {data.get("course_name", "Unknown")}.
        
        For every message sent by a 'student', assign one label:
        - question: this is a question asked by the student related to the course material.
        - misconception: a statement by the student that reflects a misunderstanding of the course content. Flag based on the next message if it corrects the misconception.
        - answer: a response provided by the student that answers a question or solves a problem.
        - other-<type>: use this for anything else (e.g., 'other-greeting', 'other-acknowledgement').
        
        Leave the label null or empty for non-student messages. The conversation_id in the output must match the input conversation_id.

        Conversations:
        {json.dumps(conv_blocks, ensure_ascii=False)}
        """

        # 5. Call Model with Structured Output (Gemini Implementation)
        try:
            print(f"Sending batch {batch_index} to the model...")
            
            # ❗ Crucial: Use the response_schema and the Pydantic class
            response = client.models.generate_content(
                model=model,
                contents=[
                    # Gemini uses a single contents field, not a list of role/content dictionaries like the chat-completion endpoint
                    "You are an educational data classifier. Your goal is to output a single JSON object that conforms precisely to the provided schema.",
                    prompt
                ],
                config=types.GenerateContentConfig(
                    response_schema=DatasetAnalysis,
                    # Ensure the response is JSON
                    response_mime_type="application/json", 
                ),
            )
            print(f"Batch {batch_index} processed successfully.")
            
        except APIError as e:
            print(f"Gemini API Error processing batch {batch_index}: {e}")
            continue
        except Exception as e:
            print(f"Error processing batch {batch_index}: {e}")
            continue

        # 6. Get Parsed Object
        # ❗ The response.text contains the raw JSON string
        try:
            # We must parse the JSON string and then validate it with the Pydantic model
            raw_json = json.loads(response.text)
            analysis_result = DatasetAnalysis.model_validate(raw_json)
            all_results.extend(analysis_result.results)
        except json.JSONDecodeError:
            print(f"Warning: Model response for batch {batch_index} was not valid JSON.")
            # Optionally log the invalid response text for debugging
        except Exception as e:
            print(f"Warning: Failed to validate Pydantic model for batch {batch_index}: {e}")

    print("---")
    print(f"All batches processed. Total results collected: {len(all_results)}")

    # 7. Save to file (Remains the same)
    print(f"Saving results to {output_file}...")
    final_result = DatasetAnalysis(results=all_results)
    with open(output_file, "w") as f:
        # Use model_dump_json for Pydantic v2
        f.write(final_result.model_dump_json(indent=2)) 
    print(f"Results saved successfully to {output_file}")
    print("---")


if __name__ == "__main__":
    # Example usage (Make sure you have a dummy 'transcript_structured.json' 
    # or replace the filename with a real one for testing)
    
    # ❗ You need to have the 'google-genai' library installed and 
    # GEMINI_API_KEY environment variable set.
    # The original file name 'transcript_structured.json' is used here, 
    # but the content must match the expected structure for the function to run.
    run_structured_output_gemini("transcript_structured.json", "gemini_output.json")
    # print("Example usage commented out. Please uncomment and ensure your input file and API key are ready to test.")