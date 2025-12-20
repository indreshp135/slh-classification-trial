import json
import tiktoken

# 1. Use a valid model encoding. 
# If using a custom model, fallback to "gpt-4o" for token estimation.
def calculate_tokens(text, model="gpt-4o-mini"):
	try:
		encoding = tiktoken.encoding_for_model(model)
	except KeyError:
		encoding = tiktoken.get_encoding("o200k_base") # Fallback for GPT-4o family
	return len(encoding.encode(text))

def estimate_cost_with_tokenization(input_file, batch_size, model="gpt-4o-mini"):
	# Load dataset
	try:
		with open(input_file, "r") as f:
			data = json.load(f)
	except FileNotFoundError:
		print("Error: File not found. Please check input_file path.")
		return

	# Flatten conversations
	all_conversations = []
	for session in data.get("sessions", []): # Use .get for safety
		for q in session.get("questions", []):
			if q.get("messages"):
				all_conversations.append({
					"question_text": q.get("question_text", ""),
					"messages": q["messages"]
				})

	total_prompt_tokens = 0
	total_response_tokens = 0

	print(f"Total conversations to process: {len(all_conversations)}")

	for i in range(0, len(all_conversations), batch_size):
		batch = all_conversations[i:i+batch_size]

		# Compact conversation encoder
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

		# The Prompt
		prompt = f"""
You are a classifier. For every STUDENT message, assign one label:
- question
- misconception
- answer
- other-<type>

Return classifications using the structured JSON schema.

course_name: {data.get("course_name", "")}

conversations:
{json.dumps(conv_blocks, ensure_ascii=False)}
""".strip()

		print(f"Processing batch {i//batch_size + 1} "
			  f"({i+1}-{min(i+batch_size, len(all_conversations))} of {len(all_conversations)})")
		print(f"Prompt length (chars): {len(prompt)}")
		print(f"Prompt length (tokens): {calculate_tokens(prompt, model)}")
		print("-" * 40)
  
		# Count prompt tokens
		total_prompt_tokens += calculate_tokens(prompt, model)

		# 2. FIX: Only estimate output for STUDENT messages
		# The prompt specifically asks "For every STUDENT message..."
		est_output = []
		for cid, conv in enumerate(batch, 1):
			for midx, msg in enumerate(conv["messages"]):
				# Check if the sender is actually a student (case-insensitive)
				sender = msg.get("sender", "").lower()
				if "student" in sender or "user" in sender:
					est_output.append({
						"conversation_id": cid,
						"message_index": midx,
						"classification": "answer" # Estimate length of a typical label
					})

		# Calculate estimated output tokens
		# We add a buffer of 10 tokens per batch for JSON wrapper syntax (e.g., {"classifications": []})
		if est_output:
			batch_output_text = json.dumps(est_output)
			total_response_tokens += calculate_tokens(batch_output_text, model) + 10

	# Pricing for GPT-4o-mini
	IN_PRICE_PER_M = 0.15   # $0.15 per 1M tokens
	OUT_PRICE_PER_M = 0.60  # $0.60 per 1M tokens

	input_cost = (total_prompt_tokens / 1_000_000) * IN_PRICE_PER_M
	output_cost = (total_response_tokens / 1_000_000) * OUT_PRICE_PER_M

	return {
		"total_conversations": len(all_conversations),
		"batch_size": batch_size,
		"prompt_tokens": total_prompt_tokens,
		"response_tokens": total_response_tokens,
		"input_cost_usd": round(input_cost, 6),
		"output_cost_usd": round(output_cost, 6),
		"total_cost_usd": round(input_cost + output_cost, 6)
	}

if __name__ == "__main__":
	# Ensure this file exists or point to your actual file
	input_file = "transcript_structured.json" 
	batch_size = 5 # Increased batch size slightly for better estimation

	# Run
	cost = estimate_cost_with_tokenization(input_file, batch_size)
	if cost:
		print(json.dumps(cost, indent=2))
