import gradio as gr
import random
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

########################################
#       GPU / ENVIRONMENT CHECK
########################################
def get_gpu_status():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return f"🟢 GPU Active: **{gpu_name}**"
    return "🔴 No GPU detected — running on CPU (slow)"


########################################
#       DATASET LOADING
########################################
DATASET_OPTIONS = {
    "CNBC News Feed (britneymuller)": "britneymuller/cnbc_newsfeed",
    "AG News": "ag_news",
    "IMDB Reviews": "imdb",
    "Yelp Review Full": "yelp_review_full",
    "Tiny Stories": "roneneldan/TinyStories",
}

def load_news_dataset(dataset_id):
    gr.Info(f"Loading dataset: {dataset_id}")
    try:
        ds = load_dataset(dataset_id, split="train")
    except Exception:
        ds = load_dataset(dataset_id, split="validation")

    # Unify into full_text
    def combine(example):
        title = example.get("title", "") or ""
        desc = example.get("short_description", "") or example.get("description", "") or ""
        text = example.get("text", "") or example.get("content", "")
        if text:
            return {"full_text": text}
        return {"full_text": f"Title: {title}\nDescription: {desc}"}

    return ds.map(combine)


########################################
#       MODEL LOADING
########################################
MODELS = {
    "DeepSeek-R1-Distill 1.5B (4-bit)": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
}

def load_llm(model_name):
    model_id = MODELS[model_name]
    gr.Info(f"Loading model: {model_id}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        quantization_config=bnb_config,
        torch_dtype="auto",
        trust_remote_code=False
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    return pipe


########################################
#       REASONING EXTRACTOR
########################################
def format_model_output(output_text):
    if "<think>" not in output_text:
        return "No reasoning found.", output_text

    reason = output_text.split("<think>")[1].split("</think>")[0].strip()
    after = output_text.split("</think>")[1].strip()

    return reason, after


########################################
#       ANALYSIS FUNCTION
########################################
def analyze_news(news_text, dataset_choice, model_choice, state):
    if state["dataset"] is None:
        state["dataset"] = load_news_dataset(DATASET_OPTIONS[dataset_choice])

    if state["model"] is None:
        state["model"] = load_llm(model_choice)

    prompt = f"""
You are a concise Financial News Analyst.
Summarize the financial sentiment.

Return EXACTLY:

1. REASONING: (1–2 short points)
2. SENTIMENT: Positive / Negative / Neutral
3. TAG: 1–3 word financial topic

News:
{news_text}
"""

    wrapped = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"

    outputs = state["model"](
        wrapped,
        max_new_tokens=1200,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )

    full_output = outputs[0]["generated_text"]
    reason, result = format_model_output(full_output)
    
    return reason, result, state


########################################
#       RANDOM NEWS
########################################
def fetch_random(dataset_choice, state):
    if state["dataset"] is None:
        state["dataset"] = load_news_dataset(DATASET_OPTIONS[dataset_choice])

    ds = state["dataset"]
    idx = random.randint(0, len(ds) - 1)
    return ds[idx]["full_text"], state


########################################
#       GRADIO UI LAYOUT
########################################

with gr.Blocks(theme=gr.themes.Soft()) as demo:

    state = gr.State({"dataset": None, "model": None})

    gr.Markdown("# 📰 DeepSeek Financial News Analyzer")
    gr.Markdown("Analyze financial news using DeepSeek-R1 with extracted reasoning & sentiment.")
    gr.Markdown(get_gpu_status())

    with gr.Row():
        dataset_choice = gr.Dropdown(
            label="📚 Choose Dataset",
            choices=list(DATASET_OPTIONS.keys()),
            value="CNBC News Feed (britneymuller)"
        )
        model_choice = gr.Dropdown(
            label="🤖 Choose Model",
            choices=list(MODELS.keys()),
            value="DeepSeek-R1-Distill 1.5B (4-bit)"
        )

    with gr.Row():
        btn_random = gr.Button("🔄 Random News", scale=1)
        btn_analyze = gr.Button("💡 Analyze", variant="primary", scale=1)

    news_display = gr.Textbox(
        label="📰 News Text",
        lines=8,
        placeholder="Click Random News to load a sample."
    )

    with gr.Accordion("🧠 Model Reasoning", open=True):
        reasoning_box = gr.Markdown()

    with gr.Accordion("📤 Model Output", open=True):
        output_box = gr.Markdown()

    ########################################
    #       EVENT HANDLERS
    ########################################
    btn_random.click(
        fetch_random,
        inputs=[dataset_choice, state],
        outputs=[news_display, state]
    )

    btn_analyze.click(
        analyze_news,
        inputs=[news_display, dataset_choice, model_choice, state],
        outputs=[reasoning_box, output_box, state]
    )

    demo.load(
        fetch_random,
        inputs=[dataset_choice, state],
        outputs=[news_display, state]
    )


demo.launch()
