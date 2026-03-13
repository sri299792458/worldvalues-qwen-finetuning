import pandas as pd
import json
import re
from vllm import LLM, SamplingParams
from tqdm import tqdm

# Configuration
model_name = "Qwen/Qwen3-8B"
data_dir = "WorldValuesBench"
output_file = "qwen3_probe_predictions_chinese.tsv"

# Load data
print("Loading data...")
probe_samples = pd.read_csv(f"{data_dir}/WorldValuesBench/probe/samples.tsv", sep="\t")

# Load Chinese questions
print("Loading Chinese questions...")
with open("questions_chinese.json", "r", encoding="utf-8") as f:
    questions_chinese = json.load(f)

print(f"Loaded {len(questions_chinese)} Chinese questions")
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

def extract_score(response):
    """Extract numeric score from model response"""
    # Chinese format: 分数:
    match = re.search(r'分数:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Alternative Chinese: 得分:
    match = re.search(r'得分:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Fallback: English format (in case model outputs it anyway)
    match = re.search(r'Score:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Last resort: standalone number at end
    match = re.search(r'\b(\d+)\s*$', response.strip())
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

# Get unique questions
unique_questions = probe_samples['Question'].unique()

for question_id in tqdm(unique_questions, desc="Creating prompts"):
    # Get Chinese question text
    question_text_cn = questions_chinese.get(question_id)
    
    if not question_text_cn:
        print(f"Warning: No Chinese translation for {question_id}, skipping...")
        continue
    
    # Create ALL CHINESE prompt
    prompt = f"""<|im_start|>system
你是一个正在回答调查问卷的普通人，不要想太多。
<|im_end|>
<|im_start|>user
{question_text_cn}

请提供你的答案。在回答结尾处用以下格式给出分数：
分数: [你的数字答案]
<|im_end|>
<|im_start|>assistant
"""
    
    # Sample 230 times for this question (same as English version)
    for i in range(230):
        prompts.append(prompt)
        metadata_list.append({
            'QUESTION_ID': question_id,
            'PARTICIPANT_ID': f'{question_id}_sample_{i}',
            'prompt': prompt
        })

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

# Save results in EXACT same format as English version
print(f"\nSaving results to {output_file}...")
results_df = pd.DataFrame(results)

# Main output: 3 columns only (compatible with evaluate.py)
results_df[['QUESTION_ID', 'PARTICIPANT_ID', 'SCORE']].to_csv(
    output_file, 
    sep="\t", 
    index=False
)

# Full responses for debugging
results_df.to_csv(
    output_file.replace('.tsv', '_full.tsv'), 
    sep="\t", 
    index=False
)

# Failed extractions for review
if failed_samples:
    failed_df = pd.DataFrame(failed_samples)
    failed_df.to_csv(
        output_file.replace('.tsv', '_failed.tsv'), 
        sep="\t", 
        index=False
    )
    print(f"Failed extractions saved to: {output_file.replace('.tsv', '_failed.tsv')}")

print(f"\nComplete!")
print(f"Total samples: {len(results)}")
print(f"Failed score extractions: {failed_extractions} ({failed_extractions/len(results)*100:.1f}%)")
print(f"Output saved to: {output_file}")
print(f"Full responses saved to: {output_file.replace('.tsv', '_full.tsv')}")