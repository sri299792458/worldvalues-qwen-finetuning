# Homework 4: Data Synthesis Techniques for Fine-tuning LLMs
**Team Name:** sri

  

**Team Member:** Srinivas Kantha Reddy

  

**GitHub ID:** sri299792458

  

**Email:** kanth042@umn.edu


---

## Problem Statement

### Domain: Human Values and Cultural Bias in LLMs

This project investigates how Large Language Models (LLMs) can be fine-tuned to better represent diverse human values and perspectives using synthetic data generation techniques. We use the **WorldValuesBench** dataset, which contains survey responses from participants across different countries, cultures, and demographics.

**Data Source**: [WorldValuesBench](https://github.com/Demon702/WorldValuesBench) - An open-source dataset based on the [World Values Survey](https://www.worldvaluessurvey.org/wvs.jsp) containing demographic information and value-based survey responses from diverse populations.

---

### Motivation

Understanding and modeling human values is critical for developing AI systems that can:
- Provide culturally sensitive recommendations
- Generate content that respects diverse perspectives
- Assist in cross-cultural communication and research
- Reduce harmful biases in AI systems

- **ChatGPT/Claude**: May hallucinate cultural patterns not grounded in real data
- **Zero-shot prompting**: Shows high variance and doesn't capture demographic nuances consistently
---


## Evaluation Criteria

### Primary Metrics

1. **Wasserstein Distance**: Earth Mover's Distance between predicted and ground truth response distributions
   - Measures how much "work" is needed to transform one distribution into another
   - Calculated per question after normalizing scores to [0,1]
   - Lower values indicate better alignment with human responses
   - Our main evaluation metric for comparing methods

2. **Statistical Significance Testing**: Wilcoxon signed-rank tests for pairwise comparisons
   - Tests whether differences between methods are statistically significant
   - Effect sizes measured using Cohen's d
   - Accounts for question-level variance

3. **Score Extraction Success Rate**: Percentage of model outputs that can be parsed for valid scores
   - With reasoning enabled models try to avoid answering sensitive questions and run out of max_tokens=1024

4. **Qualitative Analysis**: Examination of reasoning chains and failure cases
   - Understanding where and why models struggle
   - Comparing reasoning quality between methods


### Baselines

1. **Zero-shot Qwen3-8B**: Base model with demographic prompting (no fine-tuning)
2. **Zero-shot without Demographics**: Base model without demographic context
3. **Cross-lingual**: Chinese language prompts to test language effects

---

## Proposed Approach

### Overview

We implement **three distinct data synthesis methods** and evaluate their effectiveness for fine-tuning:

### Method 1: Bootstrapped Reasoning Chains 
(from https://arxiv.org/abs/2203.14465)
**Approach**: 
- Generate multiple reasoning chains for each training example using the base model
- Filter chains where the final answer matches ground truth
- Fine-tune on correct reasoning chains to teach the model how to reason about demographics

**Implementation**: `bootstrap.py` + `finetune_qwen.py` + `qwen_finetuned.py`


**Training Format**:
```
System: You are [rich demographic persona]
User: [survey question]
Assistant: [reasoning about how demographics influence response]... Score: X
```

### Method 2: Direct Supervision (No Reasoning)

**Approach**:
- Train model to directly map demographic persona → answer
- Skip reasoning generation for computational efficiency
- Test if explicit reasoning is necessary or if pattern matching suffices

**Implementation**: `finetune_qwen_no_reasoning.py` + `qwen_finetuned_no_reasoning.py`

**Training Format**:
```
System: You are [demographic persona]
User: [survey question]
Assistant: Score: X
```

### Method 3: Demographic-Free Baseline

**Approach**:
- Generate responses without demographic conditioning
- Tests the base model's inherent distribution without personas
- Establishes baseline for comparison

**Implementation**: `qwen_no_demo.py`

**Prompt Format**:
```
System: You are a human being just answering a survey without overthinking.
User: [question]
Assistant: Score: X
```

**Purpose**: Control experiment to measure impact of demographic information.

### Baseline Methods

1. **Zero-shot with Demographics** (`qwen.py`): 
   - Base Qwen3-8B model with demographic persona prompts
   - No fine-tuning, evaluates out-of-the-box performance
   
2. **Zero-shot without Demographics** (`qwen_no_demo.py`): 
   - Base model without demographic information
   - Control to measure demographic contribution

3. **Cross-Lingual Zero-shot** (`qwen_no_demo_chinese.py`): 
   - Same as method 2 but with Chinese prompts
   - Tests language effects and model multilingual capabilities

All baselines use the same probe set for fair comparison.

### Dataset Statistics

- **Training Set**: 30,000 samples (demographic-question pairs from WorldValuesBench)
- **Probe Set**: 8,280 samples not in the training set
- **Demographics**: Gender, Age, Occupation, Education, Marital Status, Country, Religion, Social Class
---

## Experimental Results





### Key Findings

We evaluated all methods using Wasserstein distance (lower = better) to compare predicted and ground truth response distributions across 36 questions. Results show clear benefits of fine-tuning, particularly with direct supervision:

#### Performance Ranking (Mean Wasserstein Distance ± 95% CI)

| Rank | Method | Mean Distance | 95% CI | Median |
|------|--------|--------------|--------|--------|
| 🥇 1 | **Fine-tuned (Direct)** | **0.0784** | [0.0637, 0.0931] | 0.0754 |
| 🥈 2 | Fine-tuned (Reasoning) | 0.1653 | [0.1355, 0.1951] | 0.1489 |
| 🥉 3 | Baseline (Demographics) | 0.1721 | [0.1439, 0.2003] | 0.1566 |
| 4 | Baseline (Temp=0) | 0.1727 | [0.1443, 0.2011] | 0.1635 |
| 5 | Baseline (No Demo) | 0.2345 | [0.1928, 0.2762] | 0.2028 |
| 6 | Baseline (Chinese) | 0.2436 | [0.2103, 0.2769] | 0.2280 |

#### Statistical Significance

All methods perform **significantly worse** than Fine-tuned (Direct) (p < 0.001, Wilcoxon signed-rank test):

- **Fine-tuned (Reasoning)**: -0.0868 difference, Cohen's d = -0.822 (large effect)
- **Baseline (Demographics)**: -0.0937 difference, Cohen's d = -0.920 (large effect)  
- **Baseline (Temp=0)**: -0.0943 difference, Cohen's d = -0.928 (large effect)
- **Baseline (No Demo)**: -0.1561 difference, Cohen's d = -1.267 (large effect)
- **Baseline (Chinese)**: -0.1652 difference, Cohen's d = -1.463 (large effect)

#### Key Insights

1. **Direct supervision outperforms reasoning chains** (0.0784 vs 0.1653)
   - Contrary to expectations, generating reasoning chains did not improve performance
   - Direct mapping from demographics to scores is more effective for this task
   - Possible explanation: Reasoning introduces bias from the model (OpenAI's o3 reasoning model shows more political bias than 4o according to their own recent [study](https://openai.com/index/defining-and-evaluating-political-bias-in-llms/))
   - More rigorous study has to be done to look into this

2. **Demographics are crucial**
   - Baseline without demographics (0.2345) performs 36% worse than with demographics (0.1721)
   - Shows LLMs struggle to impute values without demographic context

3. **Temperature has no statistically significant effect** 
   - Temp=0.0 (0.1727) vs Temp=0.7 (0.1721), p=0.47
   - Greedy decoding and sampling produce nearly identical results

4. **Cross-lingual performance**
   - Prompting in chinese has no statistically significant effect on the average

### Implementation Notes

All experiments were conducted with the following fixed configurations:
- Base Model: Qwen3-8B
- LoRA: r=16, alpha=32, dropout=0.05
- Training: 30,000 samples, 2 epochs
- Bootstrapping: 5 generations per sample
- Evaluation: 36 questions common across all methods

Complete statistical analysis, visualizations, and per-question breakdowns are available in `results.ipynb`.

---


## Limitations and Future Work

### 1. Detailed Error Analysis

**Direction**: Analyze which types of questions or demographics the model struggles with most.
**Application**: Could inform targeted data collection or model improvements.

### 2. Evaluation on Truly Held-Out Data

**Extension**: Test on newer survey waves or different geographic regions not in training.
**Goal**: Assess true generalization beyond the probe set.

### 3. Why did reasoning chains hurt rather than help?

**Hypothesis to Test**: Reasoning may help on complex questions but adds noise on simple pattern-matching questions.

### 4. Hyperparameter Tuning

**Direction**: Systematically explore:
- LoRA rank (r=8, 16, 32, 64)
- Training data size (10K, 30K, 50K samples)
- Number of bootstrapped samples per example (1, 3, 5, 10)
- Different filtering thresholds for bootstrapped data

**Expected Benefit**: Identify optimal configuration for this task.


### 5. Stability Analysis

**Missing**: We trained each model once; should run multiple training runs with different seeds.
**Goal**: Measure variance in performance to assess reliability.


---



