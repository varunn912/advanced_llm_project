# Advanced Transformer Language Model

A state-of-the-art Transformer-based language model implemented from scratch using PyTorch. This project features an enhanced multi-head attention mechanism, robust training pipeline with mixed precision and gradient clipping, and interactive demos built with Streamlit and Gradio.

---

## 🚀 Features

- Modular Transformer architecture with **multi-head self-attention**
- Sinusoidal positional encoding and pre-norm transformer blocks
- Advanced training features including:
  - Mixed precision training (AMP)
  - Gradient clipping and learning rate warmup scheduling
- Efficient tokenizer with special tokens (`<pad>`, `<unk>`, `<bos>`, `<eos>`)
- Top-k, top-p (nucleus) sampling and temperature control for text generation
- Interactive web demos using Streamlit and Gradio for real-time text generation
- Comprehensive logging and visualization via TensorBoard
- Checkpoint saving and recovery

---

## 📋 Project Structure

advanced_llm_project/
├── configs/
│ └── model_config.py # Configuration settings and hyperparameters
├── data/
│ └── dataset.txt # Text corpus for training
├── demos/
│ ├── streamlit_app.py # Streamlit demo application
│ └── gradio_app.py # Gradio demo application
├── src/
│ ├── init.py
│ ├── attention.py # Multi-head attention implementation
│ ├── model.py # Transformer model architecture
│ ├── trainer.py # Training loop manager
│ └── utils.py # Tokenizer, dataset classes, helper functions
├── checkpoints/ # Saved models and tokenizer files
├── logs/ # TensorBoard logs folder
├── requirements.txt # Python dependencies
├── main.py # Main training script
└── README.md # Project documentation (this file)

text

---

## 🛠️ Setup and Installation

1. **Clone the repository:**

git clone <your-repo-url>
cd advanced_llm_project

text

2. **Create and activate a virtual environment:**

python -m venv venv

Windows
.\venv\Scripts\activate

macOS/Linux
source venv/bin/activate

text

3. **Install required packages:**

pip install -r requirements.txt

text

4. **Verify PyTorch installation and CUDA (optional):**

python -c "import torch; print(f'PyTorch version: {torch.version}'); print(f'CUDA available: {torch.cuda.is_available()}')"

text

---

## 🎯 Training the Model

Train your language model using:

python main.py

text

- The script reads `data/dataset.txt`, builds vocabulary, prepares datasets, and starts training.
- Checkpoints will be saved in the `checkpoints` folder.
- Logs for visualization will be saved in the `logs` folder.

---

## 📈 Monitoring Training

View training progress and loss curves in real-time via TensorBoard:

tensorboard --logdir logs

text

Open your browser at [http://localhost:6006](http://localhost:6006).

---

## 🤖 Running the Interactive Demos

Once the model is trained, launch one of the interactive demos to generate text from prompts.

### Streamlit App

streamlit run demos/streamlit_app.py

text

- User-friendly web interface with adjustable temperature, top-k, top-p sampling.
- Displays generation stats and model info.

### Gradio App

python demos/gradio_app.py

text

- Feature-rich UI with tabbed interface.
- Load model, generate text, and explore generation parameters.
- Supports public link sharing by setting `share=True` in the launch call.

---

## 🧩 Usage Example: Generate Text Programmatically

import torch
from src.model import AdvancedLanguageModel
from src.utils import AdvancedTokenizer

Load tokenizer
tokenizer = AdvancedTokenizer()
tokenizer.load('checkpoints/tokenizer.json')

Initialize model
model = AdvancedLanguageModel(len(tokenizer.word2idx), 512, 8, 6, 2048)
checkpoint = torch.load('checkpoints/best_model.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

Encode prompt
prompt = "The future of artificial intelligence"
tokens = tokenizer.encode(prompt)
input_tensor = torch.tensor([tokens])

Generate continuation
with torch.no_grad():
generated = model.generate(input_tensor, max_length=50)

Decode output
output_text = tokenizer.decode(generated.tolist())
print("Generated text:", output_text)

text

---

## 🔧 Configuration

All key hyperparameters can be modified in `configs/model_config.py` including:

- Embedding dimension
- Number of transformer layers and attention heads
- Learning rate, batch size, number of epochs
- Sampling parameters: temperature, top-k, top-p

---

## 📊 Model Details

| Parameter                  | Value                         |
|----------------------------|------------------------------|
| Vocabulary size            | ~10,000 words (configurable) |
| Embedding dimension        | 512                          |
| Transformer layers         | 6                            |
| Attention heads           | 8                            |
| Feed-forward hidden dim    | 2048                         |
| Parameters (approx.)       | 50M+                         |
| Tokenizer                  | Word-level with special tokens |
| Training epochs            | 200 (default)                |

---

## 💡 Learnings & Challenges

- Built transformer components from scratch to deepen understanding.
- Implemented modern optimization techniques like learning rate warmup and mixed precision.
- Developed robust tokenizer and dataset pipeline to handle real-world text.
- Created polished demo apps for presentation and user interaction.

---

## 📚 Additional Resources

- [Attention is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Streamlit Docs](https://docs.streamlit.io/)
- [Gradio Docs](https://gradio.app/)

---

## 🙌 Contributions

Feel free to fork, open issues, or submit PRs to improve the model or demos. Feedback and collaboration are welcome!

---

## ⚖️ License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👤 Author

Varun [Your Contact Info / GitHub Profile / LinkedIn]

---

Thank you for checking out my Advanced Transformer Language Model project! Your feedback and support motivate me to keep building and learning.

---