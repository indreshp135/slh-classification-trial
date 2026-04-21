import openai
import json
from pydantic import BaseModel, Field
from typing import List, Optional
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed

TOTAL_CONVOS = 200

# --- Define the Schema ---
class ClassifiedMessage(BaseModel):
    sender: str
    text: str
    label: Optional[str] = Field(
        description="The classification of the message (question, misconception, answer, other-<type>). Null if not applicable."
    )
    enhanced_text: Optional[str] = Field(
        description="Additional context that may help in classification."
    )

class ClassifiedConversation(BaseModel):
    conversation_id: int
    messages: List[ClassifiedMessage]

class DatasetAnalysis(BaseModel):
    results: List[ClassifiedConversation]


def process_batch(batch_index, batch, model, course_name):
    client = openai.OpenAI()
    print(f"Processing batch {batch_index}...")

    conv_blocks = []
    for cid, conv in enumerate(batch, 1):
        block = {
            "conversation_id": cid,
            "problem": conv["question_text"][:100],
            "messages": [
                {"sender": m["sender"], "text": m["content"]}
                for m in conv["messages"]
            ]
        }
        conv_blocks.append(block)

    prompt = f"""
    You are analyzing conversations between students and an AI tutor for the course {course_name}.
    Your task is to label each student message with exactly one label and enhance only course-related student messages.

    Label Definitions:
    - question — The student asks a content question about {course_name} concepts, problem-solving steps, formulas, domain reasoning, or interpretation of course questions.
    - misconception — The student expresses an incorrect or confused understanding of {course_name} content. You may use surrounding tutor context to infer this.
    - other-<type> — Any message that is not a course-content question or misconception (for example: logistics, scheduling, deadlines, grades, platform issues, greetings, gratitude, motivation, or unrelated chat).

    Critical Scope Rule:
    - Only assign 'question' or 'misconception' when the message is clearly about {course_name} course content.
    - If a message is purely logistical/administrative (even if phrased as a question), do NOT label it as 'question'; label it as 'other-logistics' (or another suitable other-<type>).
    - If uncertain whether a message is course-content versus logistics/admin, default to other-<type> (not question/misconception).
    - Requests for help without specific academic content (for example: "can you help me?", "I do not understand", "please explain again") must be labeled other-clarification unless course concepts are explicitly present in the same message or clearly resolvable from immediate context.

    Instructions:
    1. Label only student messages, not tutor messages.
    2. Use conversation context when determining if a message is a misconception.
    3. Avoid over-labeling; use 'question' or 'misconception' only when clearly justified by {course_name} content.
    4. Conversations are provided in chronological order.
    5. **Text Enhancement (Student Messages Only):**
       - Populate 'enhanced_text' ONLY for messages labeled 'question' or 'misconception' that are course-content related.
       - The enhanced text must expand pronouns, abbreviations, and vague references using conversation context so the statement/question is standalone and specific to the actual academic content discussed.
       - Do NOT inject boilerplate course-name text (for example: "in {course_name}") unless that wording appears in the student's original message.
       - Do NOT rewrite logistical/admin messages into course-content questions.
       - For any 'other-<type>' label (including logistics), 'enhanced_text' must be null.

    Conversations:
    {json.dumps(conv_blocks, ensure_ascii=False)}
    """

    try:
        print(f"Sending batch {batch_index} to the model...")
        completion = client.responses.parse(
            model=model,
            input=[
                {"role": "system", "content": "You are an educational data classifier."},
                {"role": "user", "content": prompt}
            ],
            text_format=DatasetAnalysis,
        )
    except Exception as e:
        return {
            "batch_index": batch_index,
            "batch": batch,
            "analysis_result": None,
            "cost": 0.0,
            "error": str(e),
        }

    cost = 0.0
    if completion.usage:
        cost = (completion.usage.output_tokens * 0.60 / 1_000_000) + \
               (completion.usage.input_tokens * 0.15 / 1_000_000)

    return {
        "batch_index": batch_index,
        "batch": batch,
        "analysis_result": completion.output_parsed,
        "cost": cost,
        "error": None,
    }

def run_structured_output(input_file, output_file, model="gpt-4o-mini", course_name="Genetics A00"):
    # 1. Load dataset
    try:
        print(f"Loading input file: {input_file}")
        with open(input_file, "r") as f:
            original_data = json.load(f)
        print("Input file loaded successfully.")
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")
        return
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from {input_file}: {e}")
        return

    # 2. Create a deep copy to preserve original structure
    output_data = copy.deepcopy(original_data)
    
    # 3. Prepare Data for processing
    BATCH_SIZE = 5
    sessions = original_data.get("sessions", [])
    convos_to_process = []
    
    print("Preparing conversations from the dataset...")
    for session_idx, session in enumerate(sessions):
        for question_idx, q in enumerate(session.get("questions", [])):
            if q.get("messages"):
                convos_to_process.append({
                    "session_idx": session_idx,
                    "question_idx": question_idx,
                    "question_text": q.get("question_text", ""),
                    "messages": q["messages"]
                })
                if len(convos_to_process) >= TOTAL_CONVOS:
                    break

    if not convos_to_process:
        print("No conversations found to process.")
        return

    print(f"Total conversations prepared: {len(convos_to_process)}")
    
    # Split conversations into batches
    batches = [convos_to_process[i:i + BATCH_SIZE] for i in range(0, len(convos_to_process), BATCH_SIZE)]
    
    total_cost = 0.0
    print(f"Total conversations to process: {len(convos_to_process)} in {len(batches)} batches.")

    # 4-5. Process batches in parallel with a small worker pool
    max_workers = min(3, len(batches))
    print(f"Running with up to {max_workers} parallel workers...")
    batch_results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_batch, batch_index, batch, model, course_name)
            for batch_index, batch in enumerate(batches, 1)
        ]
        for future in as_completed(futures):
            batch_results.append(future.result())

    # 6. Update original structure in batch order
    for result in sorted(batch_results, key=lambda x: x["batch_index"]):
        batch_index = result["batch_index"]
        batch = result["batch"]

        if result["error"]:
            print(f"Error processing batch {batch_index}: {result['error']}")
            continue

        print(f"Batch {batch_index} processed successfully.")
        analysis_result = result["analysis_result"]

        for result_conv, original_conv in zip(analysis_result.results, batch):
            session_idx = original_conv["session_idx"]
            question_idx = original_conv["question_idx"]
            
            # Add label field to each message in the original structure
            original_messages = output_data["sessions"][session_idx]["questions"][question_idx]["messages"]
            # Filter only sender student
            original_messages = [
                msg for msg in original_messages if msg["sender"].lower() == "student"
            ]
            for original_msg, classified_msg in zip(original_messages, result_conv.messages):
                original_msg["label"] = classified_msg.label
                original_msg["enhanced_text"] = classified_msg.enhanced_text

        total_cost += result["cost"]
        print(f"Batch {batch_index} processed successfully. Estimated cost: ${result['cost']:.6f}")

    print(f"All batches processed. Total estimated cost: ${total_cost:.6f}")

    # 7. Save to file (preserving original structure with added labels)
    print(f"Saving results to {output_file}...")
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"Results saved successfully to {output_file}")

if __name__ == "__main__":
    # Example usage
    run_structured_output("1.transcript_structured.json", "output.json")