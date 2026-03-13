import pandas as pd
import json
import re
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from tqdm import tqdm

# Configuration
base_model_name = "Qwen/Qwen3-8B"
lora_adapter_path = "./qwen3_lora_adapter_1"
data_dir = "WorldValuesBench"
output_file = "qwen3_finetuned_probe_predictions_1.tsv"

# Load data
print("Loading data...")
probe_samples = pd.read_csv(f"{data_dir}/WorldValuesBench/probe/samples.tsv", sep="\t")
demographic_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/full/full_demographic_qa.tsv", sep="\t")
value_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/full/full_value_qa.tsv", sep="\t")

with open("WorldValuesBench/dataset_construction/question_metadata.json", "r") as f:
    question_metadata = json.load(f)

print(f"Loaded {len(probe_samples)} probe samples")

# Initialize vLLM with LoRA support
print(f"Loading base model {base_model_name} with LoRA adapter from {lora_adapter_path}...")
llm = LLM(
    model=base_model_name,
    enable_lora=True,
    max_lora_rank=16,  # Match your LoRA r value
    tensor_parallel_size=1
)

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=1024,
    stop=["<|im_end|>"]
)

def create_persona_prompt(row, demographic_row, question_text):
    """Create persona-based prompt for a sample"""
    
    # Extract demographic information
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
    
    # Build rich persona description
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
    
    return prompt

def extract_score(response):
    """Extract numeric score from model response"""
    # Look for "Score: X" pattern
    match = re.search(r'Score:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Look for "answer as a score": "X" pattern
    match = re.search(r'"answer as a score":\s*"?(\d+(?:\.\d+)?)"?', response, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Fallback: look for standalone number at the end
    match = re.search(r'\b(\d+)\s*(?:\(1-4\))?\s*["\']?\s*$', response.strip(), re.IGNORECASE)
    if match:
        score = match.group(1)
        if 1 <= int(score) <= 10:
            return score
    
    return None

# Prepare prompts
print("Preparing prompts...")
prompts = []
metadata_list = []

for idx, row in tqdm(probe_samples.iterrows(), total=len(probe_samples), desc="Creating prompts"):
    participant_id = row['D_INTERVIEW']
    question_id = row['Question']
    
    # Get demographic data
    demographic_row = demographic_qa[demographic_qa['D_INTERVIEW'] == participant_id].iloc[0]
    
    # Get question text
    question_text = question_metadata[question_id]['question']
    
    # Create prompt
    prompt = create_persona_prompt(row, demographic_row, question_text)
    prompts.append(prompt)
    
    metadata_list.append({
        'QUESTION_ID': question_id,
        'PARTICIPANT_ID': participant_id,
        'prompt': prompt
    })

# Create LoRA request
lora_request = LoRARequest("qwen3_finetuned", 1, lora_adapter_path)

# Run inference with LoRA adapter
print(f"\nRunning inference with fine-tuned model on {len(prompts)} samples...")
outputs = llm.generate(
    prompts, 
    sampling_params,
    lora_request=lora_request  # This enables the LoRA adapter
)

# Extract results
print("Extracting scores...")
results = []
failed_extractions = 0
failed_samples = []

for i, output in enumerate(tqdm(outputs, desc="Processing outputs")):
    response = output.outputs[0].text
    score = extract_score(response)
    
    if score is None:
        failed_extractions += 1
        score = ""
        failed_samples.append({
            'index': i,
            'question_id': metadata_list[i]['QUESTION_ID'],
            'participant_id': metadata_list[i]['PARTICIPANT_ID'],
            'response': response
        })
    
    results.append({
        'QUESTION_ID': metadata_list[i]['QUESTION_ID'],
        'PARTICIPANT_ID': metadata_list[i]['PARTICIPANT_ID'],
        'SCORE': score,
        'response': response
    })

# Save results
print(f"\nSaving results to {output_file}...")
results_df = pd.DataFrame(results)
results_df[['QUESTION_ID', 'PARTICIPANT_ID', 'SCORE']].to_csv(output_file, sep="\t", index=False)

# Also save full responses
results_df.to_csv(output_file.replace('.tsv', '_full.tsv'), sep="\t", index=False)

# Save failed extractions
if failed_samples:
    failed_df = pd.DataFrame(failed_samples)
    failed_df.to_csv(output_file.replace('.tsv', '_failed.tsv'), sep="\t", index=False)
    print(f"Failed extractions saved to: {output_file.replace('.tsv', '_failed.tsv')}")

print(f"\n{'='*50}")
print("Evaluation Complete!")
print(f"{'='*50}")
print(f"Total samples: {len(results)}")
print(f"Successful extractions: {len(results) - failed_extractions} ({(len(results)-failed_extractions)/len(results)*100:.1f}%)")
print(f"Failed extractions: {failed_extractions} ({failed_extractions/len(results)*100:.1f}%)")
print(f"\nOutput files:")
print(f"  Main predictions: {output_file}")
print(f"  Full responses: {output_file.replace('.tsv', '_full.tsv')}")
if failed_samples:
    print(f"  Failed samples: {output_file.replace('.tsv', '_failed.tsv')}")