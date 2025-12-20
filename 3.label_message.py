import openai
import json
from pydantic import BaseModel, Field
from typing import List, Optional
import copy

TOTAL_CONVOS = 245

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

def run_structured_output(input_file, output_file, model="gpt-4o-mini"):
    client = openai.OpenAI()
    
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

    if not convos_to_process:
        print("No conversations found to process.")
        return

    print(f"Total conversations prepared: {len(convos_to_process)}")
    
    # Split conversations into batches
    batches = [convos_to_process[i:i + BATCH_SIZE] for i in range(0, len(convos_to_process), BATCH_SIZE)]
    
    total_cost = 0.0
    print(f"Total conversations to process: {len(convos_to_process)} in {len(batches)} batches.")

    for batch_index, batch in enumerate(batches, 1):
        print(f"Processing batch {batch_index} of {len(batches)}...")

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

        # 4. Classification prompt
        prompt = f"""
    You are analyzing conversations between students and an AI tutor.
    Your task is to label each message written by a student with exactly one of the following categories and enhance the clarity of student messages.

    Label Definitions:
    - question — The student is directly asking a question related to the course material or logistical aspects.
    - misconception — The student expresses an incorrect belief or misunderstanding. You may use context from the following tutor message to determine whether the student was corrected.

    Instructions:
    1. Label only student messages, not tutor messages.
    2. Use conversation context when determining if a message is a misconception.
    3. Avoid over-labeling; use 'question' or 'misconception' only when clearly justified.
    4. Conversations are provided in chronological order.
    5. **Text Enhancement (Student Messages Only):** For every student message classified as 'question' or 'misconception', populate the 'enhanced_text' field. This enhanced text must expand all pronouns (e.g., 'it', 'that'), abbreviations, and vague references using context from the conversation, turning the student's message into a clear, standalone statement or question. For other labels, the 'enhanced_text' field should remain null.

    Conversations:
    {json.dumps(conv_blocks, ensure_ascii=False)}
    """


        # 5. Call Model with Structured Output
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
            print(f"Batch {batch_index} processed successfully.")
        except Exception as e:
            print(f"Error processing batch {batch_index}: {e}")
            continue

        # 6. Get Parsed Object and update original structure
        analysis_result = completion.output_parsed
        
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

        # Calculate costs
        if completion.usage:
            cost = (completion.usage.output_tokens * 0.60 / 1_000_000) + \
                   (completion.usage.input_tokens * 0.15 / 1_000_000)
            total_cost += cost
            print(f"Batch {batch_index} processed successfully. Estimated cost: ${cost:.6f}")

    print(f"All batches processed. Total estimated cost: ${total_cost:.6f}")

    # 7. Save to file (preserving original structure with added labels)
    print(f"Saving results to {output_file}...")
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"Results saved successfully to {output_file}")

if __name__ == "__main__":
    # Example usage
    run_structured_output("transcript_structured.json", "output.json")