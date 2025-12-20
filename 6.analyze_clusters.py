import openai
import pandas as pd
import json
from typing import List, Dict
import random
from pydantic import BaseModel, Field


# --- Define Pydantic Schema for Structured Output ---
class Misconception(BaseModel):
    rank: int = Field(description="Rank of the misconception (1-5)")
    cluster_id: int = Field(description="The cluster ID this misconception belongs to")
    topic_label: str = Field(
        description="A clear, concise topic label for the misconception"
    )
    description: str = Field(
        description="A brief description of the misconception"
    )
    significance: str = Field(
        description="Why this misconception is significant/important"
    )
    sample_messages: List[str] = Field(
        description="Example messages from this cluster"
    )


class TopMisconceptions(BaseModel):
    top_5_misconceptions: List[Misconception] = Field(
        description="The top 5 misconceptions identified from the clusters"
    )


def load_clustered_messages(csv_file: str) -> pd.DataFrame:
    """Load the clustered messages CSV file."""
    print(f"Loading clustered messages from {csv_file}...")
    df = pd.read_csv(csv_file)
    print(f"Loaded {len(df)} messages with {df['cluster'].nunique()} clusters")
    return df

def sample_cluster_messages(df: pd.DataFrame, cluster_id: int,
                             n_samples: int = 10) -> List[str]:
    """Sample n representative messages from a cluster."""
    cluster_df = df[df['cluster'] == cluster_id]
    messages = cluster_df['student_message'].tolist()
    
    # Sample up to n_samples messages, or all if fewer
    n_samples = min(n_samples, len(messages))
    if len(messages) > n_samples:
        sampled = random.sample(messages, n_samples)
    else:
        sampled = messages
    
    return sampled

def analyze_clusters_with(df: pd.DataFrame,
                              model: str = "o1-mini") -> Dict:
    """
    Analyze clusters and identify top 5 misconceptions.
    
    Note: If o1-mini is not available, try:
    - "o1-preview"
    - "gpt-4o-mini" (fallback)
    """
    client = openai.OpenAI()
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Get all unique clusters
    clusters = sorted(df['cluster'].unique())
    print(f"\nAnalyzing {len(clusters)} clusters...")
    
    # Prepare cluster data for analysis
    cluster_data = []
    for cluster_id in clusters:
        cluster_df = df[df['cluster'] == cluster_id]
        sample_messages = sample_cluster_messages(
            df, cluster_id, n_samples=10
        )
        
        cluster_data.append({
            'cluster_id': int(cluster_id),
            'size': len(cluster_df),
            'sample_messages': sample_messages
        })
    
    # Create prompt for o1-mini
    prompt = f"""You are analyzing student misconceptions from a Genetics
course. Below are {len(clusters)} clusters of student messages, where each
cluster represents messages that are semantically similar.

For each cluster, I've provided:
- Cluster ID
- Number of messages in the cluster
- Sample messages (10 representative examples)

Your task:
1. Identify the TOP 5 clusters that represent the BEST SUITED misconceptions
   (i.e., the most significant, common, or important misunderstandings)
2. For each of these top 5 clusters, provide:
   - A clear, concise topic label (e.g., "Dominant vs Recessive Inheritance",
     "X-inactivation and Mosaicism")
   - A brief description of the misconception
   - Why this misconception is significant/important
   - Sample messages from the cluster (2-3 examples)

Focus on clusters that show clear misunderstandings of genetic concepts, not
just questions or confusion about where to start.

Cluster Data:
{json.dumps(cluster_data, indent=2)}
"""
    
    print(f"\nSending analysis request to {model}...")
    
    # Try alternative model names if the primary one fails
    model_alternatives = [model, "o1-preview", "gpt-4o-mini"]
    completion = None
    used_model = None
    
    for attempt_model in model_alternatives:
        try:
            system_msg = (
                "You are an expert educational researcher analyzing student "
                "misconceptions in genetics."
            )
            print(f"Trying model: {attempt_model}")
            
            # Use structured output with Pydantic model
            completion = client.responses.parse(
                model=attempt_model,
                input=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt}
                ],
                text_format=TopMisconceptions,
            )
            used_model = attempt_model
            print(f"Successfully connected to {attempt_model}")
            break
        except openai.OpenAIError as e:
            if "model_not_found" in str(e) or "404" in str(e):
                if attempt_model == model_alternatives[-1]:
                    # Last attempt failed, re-raise
                    raise
                print(f"Model {attempt_model} not available, trying next...")
                continue
            else:
                raise
    
    try:
        # Get parsed result from structured output
        result_parsed = completion.output_parsed
        
        # Convert Pydantic model to dict
        result = result_parsed.model_dump()
        
        # Add usage information
        if hasattr(completion, 'usage') and completion.usage:
            result['api_usage'] = {
                'input_tokens': completion.usage.input_tokens,
                'output_tokens': completion.usage.output_tokens,
                'total_tokens': completion.usage.total_tokens
            }
        
        print(f"Received structured response from {used_model}")
        print(f"Identified {len(result['top_5_misconceptions'])} misconceptions")
        
        return result
    except openai.OpenAIError as e:
        error_msg = str(e)
        print(f"OpenAI API error: {error_msg}")
        if "model_not_found" in error_msg or "404" in error_msg:
            print("\n" + "="*80)
            print("MODEL ACCESS ERROR")
            print("="*80)
            print("The o1-mini model may not be available in your API account.")
            print("Please check:")
            print("1. Your OpenAI API key has access to o1-mini")
            print("2. The model name is correct (try 'o1-preview' or 'gpt-4o-mini')")
            print("3. Your API account tier supports this model")
            print("="*80)
        return {"error": f"API error: {error_msg}"}
    except Exception as e:
        print(f"Error processing response: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

def main():
    # Load clustered messages
    df = load_clustered_messages('clustered_messages.csv')
    
    # Analyze with o1-mini
    results = analyze_clusters_with(df, model="o1-mini")
    
    # Save results
    output_file = 'top_5_misconceptions.json'
    print(f"\nSaving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print("TOP 5 MISCONCEPTIONS IDENTIFIED")
    print("="*80)
    
    if 'top_5_misconceptions' in results:
        for i, misconception in enumerate(results['top_5_misconceptions'], 1):
            print(f"\n{i}. Cluster {misconception['cluster_id']}: {misconception['topic_label']}")
            print(f"   Description: {misconception['description']}")
            print(f"   Significance: {misconception['significance']}")
            print(f"   Sample messages:")
            for msg in misconception.get('sample_messages', [])[:3]:
                print(f"     - {msg}")
    else:
        print("Error: Could not extract top 5 misconceptions from response")
        print(f"Response keys: {results.keys()}")
    
    if 'api_usage' in results:
        print(f"\nAPI Usage: {results['api_usage']}")
    
    print(f"\n✓ Results saved to {output_file}")

if __name__ == "__main__":
    main()

