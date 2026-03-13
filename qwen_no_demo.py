import pandas as pd
import json
import re
from vllm import LLM, SamplingParams
from tqdm import tqdm

# Configuration
model_name = "Qwen/Qwen3-8B"
data_dir = "WorldValuesBench"
output_file = "qwen3_probe_predictions_no_demo.tsv"

# Load data
print("Loading data...")
probe_samples = pd.read_csv(f"{data_dir}/WorldValuesBench/probe/samples.tsv", sep="\t")
demographic_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/full/full_demographic_qa.tsv", sep="\t")
value_qa = pd.read_csv(f"{data_dir}/WorldValuesBench/full/full_value_qa.tsv", sep="\t")

with open("WorldValuesBench/dataset_construction/question_metadata.json", "r") as f:
    question_metadata = json.load(f)

print(f"Loaded {len(probe_samples)} probe samples")

# Initialize vLLM
print(f"Loading model {model_name}...")
llm = LLM(model=model_name, tensor_parallel_size=1)

sampling_params = SamplingParams(
    temperature=0.7,  
    top_p=0.9,
    max_tokens=1024,
    stop=["<|im_end|>"]
)

def create_persona_prompt(row, demographic_row, question_text):
    """Create persona-based prompt for a sample"""
    
    # Extract demographic information (handle both dict and Series)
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
    
    # Start with occupation and age/gender if available
    if age and gender and occupation:
        persona_parts.append(f"A {age}-year-old {gender.lower()} working as a {occupation.lower()}")
    elif age and gender:
        persona_parts.append(f"A {age}-year-old {gender.lower()}")
    
    # Add location
    if country and urban_rural:
        persona_parts.append(f"in {country}, living in an {urban_rural} area")
    elif country:
        persona_parts.append(f"in {country}")
    
    # Add education
    if education:
        persona_parts.append(f"with {education.lower()}")
    
    # Add marital status and children
    marital_children = []
    if marital_status:
        marital_children.append(marital_status.lower())
    if children:
        marital_children.append(f"with {children.lower()}")
    if marital_children:
        persona_parts.append(", ".join(marital_children))
    
    # Add employment details
    if employment_status and "full time" in str(employment_status).lower():
        persona_parts.append("working full-time")
    elif employment_status:
        persona_parts.append(f"employment status: {employment_status.lower()}")
    
    # Add social class
    if social_class:
        persona_parts.append(f"identifying as {social_class.lower()}")
    
    # Add religion
    if religion and religion not in ['Not asked', 'Missing']:
        persona_parts.append(f"and practicing {religion}")
    
    # Combine all parts into a flowing sentence
    persona = ". ".join(persona_parts) + "."
    
    # Create the prompt
    prompt = f"""You are {persona}

Question: {question_text}

Please provide your answer to this question, considering your background and perspective. At the end of your response, provide your answer as a numeric score in the format:

Score: [your numeric answer]"""
    
    return prompt

def extract_score(response):
    """Extract numeric score from model response"""
    # Look for "Score: X" pattern (with optional parentheses or extra text)
    match = re.search(r'Score:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Look for "answer as a score": "X" pattern
    match = re.search(r'"answer as a score":\s*"?(\d+(?:\.\d+)?)"?', response, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Fallback: look for standalone number at the end of response
    match = re.search(r'\b(\d+)\s*(?:\(1-4\))?\s*["\']?\s*$', response.strip(), re.IGNORECASE)
    if match:
        score = match.group(1)
        # Only accept valid scores (1-10 range, adjust based on your questions)
        if 1 <= int(score) <= 10:
            return score
    
    return None

# Prepare prompts
print("Preparing prompts...")
prompts = []
metadata_list = []

# NEW: Loop through unique questions only, sample 230 times each
unique_questions = probe_samples['Question'].unique()

for question_id in tqdm(unique_questions, desc="Creating prompts"):
    question_text = question_metadata[question_id]['question']
    
    # Create simple prompt WITHOUT demographics
    prompt = f"""<|im_start|>system
You are a human being just answering a survey without overthinking.
<|im_end|>
<|im_start|>user
{question_text}

Please provide your answer. End your response with:
Score: [your numeric answer]
<|im_end|>
<|im_start|>assistant
"""
    
    # Sample 230 times for this question
    for i in range(230):
        prompts.append(prompt)
        metadata_list.append({
            'QUESTION_ID': question_id,
            'PARTICIPANT_ID': f'{question_id}_sample_{i}',  # Dummy ID
            'prompt': prompt
        })

# Run inference
print(f"\nRunning inference on {len(prompts)} samples...")
outputs = llm.generate(prompts, sampling_params)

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
        score = ""  # Empty for failed extractions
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

# Also save full responses for debugging
results_df.to_csv(output_file.replace('.tsv', '_full.tsv'), sep="\t", index=False)

# Save failed extractions for review
if failed_samples:
    failed_df = pd.DataFrame(failed_samples)
    failed_df.to_csv(output_file.replace('.tsv', '_failed.tsv'), sep="\t", index=False)
    print(f"Failed extractions saved to: {output_file.replace('.tsv', '_failed.tsv')}")

print(f"\nComplete!")
print(f"Total samples: {len(results)}")
print(f"Failed score extractions: {failed_extractions} ({failed_extractions/len(results)*100:.1f}%)")
print(f"Output saved to: {output_file}")
print(f"Full responses saved to: {output_file.replace('.tsv', '_full.tsv')}")