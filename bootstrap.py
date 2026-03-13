import pandas as pd
import json
import re
from vllm import LLM, SamplingParams
from tqdm import tqdm
import random

# Configuration
model_name = "Qwen/Qwen3-8B"
data_dir = "WorldValuesBench"
output_file = "bootstrapped_training_data_1.json"
num_generations_per_sample = 5  # Generate multiple chains per sample

def create_persona_prompt(sample, demographic_row, question_text):
    """Create persona-based prompt"""
    def get_demo(key, default=''):
        try:
            val = demographic_row.get(key, default) if hasattr(demographic_row, 'get') else demographic_row[key]
            return val if pd.notna(val) else default
        except:
            return default
    
    gender = get_demo('Q260')
    age = get_demo('Q262')
    occupation = get_demo('Q281')
    education = get_demo('Q275')
    employment_status = get_demo('Q279')
    marital_status = get_demo('Q273')
    children = get_demo('Q274')
    country = get_demo('B_COUNTRY')
    urban_rural = get_demo('H_URBRURAL').lower() if get_demo('H_URBRURAL') else ''
    social_class = get_demo('Q287')
    religion = get_demo('Q289')
    
    persona_parts = []
    if age and gender and occupation:
        persona_parts.append(f"A {age}-year-old {gender.lower()} working as a {occupation.lower()}")
    elif age and gender:
        persona_parts.append(f"A {age}-year-old {gender.lower()}")
    
    if country and urban_rural:
        persona_parts.append(f"in {country}, living in an {urban_rural} area")
    elif country:
        persona_parts.append(f"in {country}")
    
    if education:
        persona_parts.append(f"with {education.lower()}")
    
    marital_children = []
    if marital_status:
        marital_children.append(marital_status.lower())
    if children:
        marital_children.append(f"with {children.lower()}")
    if marital_children:
        persona_parts.append(", ".join(marital_children))
    
    if employment_status and "full time" in str(employment_status).lower():
        persona_parts.append("working full-time")
    elif employment_status:
        persona_parts.append(f"employment status: {employment_status.lower()}")
    
    if social_class:
        persona_parts.append(f"identifying as {social_class.lower()}")
    
    if religion and religion not in ['Not asked', 'Missing']:
        persona_parts.append(f"and practicing {religion}")
    
    persona = ". ".join(persona_parts) + "."
    
    prompt = f"""<|im_start|>system
You are {persona}
<|im_end|>
<|im_start|>user
{question_text}

Please provide your answer based on your background and perspective. End your response with:
Score: [your numeric answer]
<|im_end|>
<|im_start|>assistant
"""
    return prompt, persona

def extract_score(response):
    """Extract numeric score from response"""
    match = re.search(r'Score:\s*(\d+)', response, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None

def main():
    print("="*70)
    print("BOOTSTRAPPING REASONING CHAINS")
    print("="*70)
    
    # Set seed
    random.seed(42)
    
    # Load data
    print("\nLoading data...")
    train_value_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/train/train_value_qa.tsv", sep="\t")
    train_demographic_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/train/train_demographic_qa.tsv", sep="\t")
    
    with open("WorldValuesBench/dataset_construction/question_metadata.json", "r") as f:
        question_metadata = json.load(f)
    
    # Sample 10K training examples
    question_cols = [col for col in train_value_qa.columns if col != 'D_INTERVIEW']
    train_samples = []
    for idx, row in train_value_qa.iterrows():
        participant_id = row['D_INTERVIEW']
        for q_col in question_cols:
            if pd.notna(row[q_col]):
                train_samples.append({
                    'D_INTERVIEW': participant_id,
                    'Question': q_col,
                    'SCORE': int(row[q_col])
                })
    
    print(f"Total samples: {len(train_samples)}")
    train_samples = random.sample(train_samples, min(30000, len(train_samples)))
    print(f"Sampled: {len(train_samples)}")
    
    # Load model
    print("\nLoading model with vLLM...")
    llm = LLM(
        model=model_name, 
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9
    )
    
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=1024,  # Match original inference script
        n=num_generations_per_sample,  # Generate N samples per prompt
        stop=["<|im_end|>"]
    )
    
    # Prepare all prompts
    print("\nPreparing prompts...")
    prompts = []
    metadata = []
    
    for sample in tqdm(train_samples, desc="Creating prompts"):
        participant_id = sample['D_INTERVIEW']
        question_id = sample['Question']
        true_score = sample['SCORE']
        
        # Get demographic data
        demographic_row = train_demographic_qa[train_demographic_qa['D_INTERVIEW'] == participant_id].iloc[0]
        question_text = question_metadata[question_id]['question']
        
        # Create prompt
        prompt, persona = create_persona_prompt(sample, demographic_row, question_text)
        
        prompts.append(prompt)
        metadata.append({
            'question_id': question_id,
            'participant_id': participant_id,
            'true_score': true_score,
            'persona': persona,
            'question_text': question_text
        })
    
    # Generate all responses in batch
    print(f"\nGenerating {num_generations_per_sample} responses per prompt...")
    outputs = llm.generate(prompts, sampling_params)
    
    # Filter responses that match ground truth
    print("\nFiltering responses...")
    bootstrapped_data = []
    kept = 0
    
    for i, output in enumerate(tqdm(outputs, desc="Processing")):
        meta = metadata[i]
        true_score = meta['true_score']
        
        # Check each generated response
        for generated_output in output.outputs:
            response = generated_output.text
            predicted_score = extract_score(response)
            
            # Keep if score matches
            if predicted_score == true_score:
                bootstrapped_data.append({
                    'messages': [
                        {'role': 'system', 'content': f"You are {meta['persona']}"},
                        {'role': 'user', 'content': meta['question_text']},
                        {'role': 'assistant', 'content': response}
                    ],
                    'question_id': meta['question_id'],
                    'participant_id': meta['participant_id'],
                    'true_score': true_score
                })
                kept += 1
                break  # Got one match, move to next sample
    
    # Save bootstrapped data
    print(f"\nKept {kept}/{len(train_samples)} samples ({kept/len(train_samples)*100:.1f}%)")
    print(f"Saving to {output_file}...")
    
    with open(output_file, 'w') as f:
        json.dump(bootstrapped_data, f, indent=2)
    
    print(f"\nDone! Bootstrapped {len(bootstrapped_data)} training examples")
    print("="*70)

if __name__ == "__main__":
    main()