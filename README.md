# 📰 DeepSeek Financial News Analyzer

### Sentiment + Reasoning Extraction using a 4-bit Quantized DeepSeek-R1 Model

This project is an interactive **financial news sentiment analyzer** built using:

🔥 **DeepSeek-R1-Distill (4-bit Quantized)**
🎛️ **Gradio Web UI**
📚 **HuggingFace Datasets**
⚡ **GPU-accelerated inference (T4)**
🧠 **Automatic reasoning extraction using `<think>` tags**

The app lets users fetch random news from multiple datasets, analyze financial sentiment, and inspect the model’s reasoning in a clean, user-friendly interface.

---

## 🚀 Live Demo

👉 *(A link will appear here once you deploy your HuggingFace Space)*

```
https://huggingface.co/spaces/<USERNAME>/<SPACE_NAME>
```

---

## 🔍 Features

### 🧠 **DeepSeek Reasoning Extraction**

The model returns hidden reasoning inside `<think> ... </think>` tags.
We automatically parse and show them cleanly.

### 📊 **Financial Sentiment Classification**

For every news headline/text, the model returns:

* **REASONING** (1–2 short financial insights)
* **SENTIMENT** (Positive / Negative / Neutral)
* **TAG** (1–3 word topic label)

### 📚 **Dataset Selector**

Choose from multiple HuggingFace datasets:

* CNBC News Feed
* AG News
* IMDb Reviews
* Yelp Reviews
* TinyStories
* More can be added easily

### 🤖 **Model Selector**

Currently supported:

* **DeepSeek-R1-Distill-Qwen-1.5B (4-bit quantized)**
  (You can easily add more.)

### 💻 **GPU Auto-Detect**

The UI displays the active GPU (T4, A10G, A100, etc.).

### 🎨 **Modern, Polished Gradio UI**

* Soft theme
* Icon-based buttons
* Accordion panels
* Smooth loading UX

---

## 🧩 Tech Stack

| Component      | Technology                    |
| -------------- | ----------------------------- |
| Model          | DeepSeek-R1-Distill-Qwen-1.5B |
| Quantization   | 4-bit NF4 (BitsAndBytes)      |
| UI Framework   | Gradio Blocks                 |
| Dataset Loader | HuggingFace Datasets          |
| Inference      | Transformers Pipeline         |
| Deployment     | HuggingFace Spaces            |

---

## 📦 File Structure

```
app.py
requirements.txt
README.md
```

* **app.py** → The Gradio application
* **requirements.txt** → Dependencies for HF Spaces
* **README.md** → Project documentation (this file)

---

## 🔧 Installation (Local Run)

Run locally with:

```bash
pip install -r requirements.txt
python app.py
```

Then open:

```
http://localhost:7860
```

---

## 🛠 requirements.txt

```
gradio
transformers
datasets
accelerate
bitsandbytes
sentencepiece
protobuf
huggingface_hub
```

---

## 🚀 Deployment on HuggingFace Spaces

1. Create a new Space
2. Choose **Gradio**
3. Select **GPU (T4)**
4. Upload these files:

   * `app.py`
   * `requirements.txt`
   * `README.md`

The app will build and launch automatically.

---

## 🧠 Prompt Structure

Each input is wrapped in DeepSeek conversational format:

```
<|im_start|>user
... instructions + news text ...
<|im_end|>
<|im_start|>assistant
<think>
```

The model responds with:

* `<think> ... </think>` → internal reasoning
* Followed by final answer

---

## 🖼️ Screenshots

*(Optional — add after deployment)*

```
![UI Screenshot](screenshot.png)
```
