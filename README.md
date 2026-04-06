# DTSC 5082 — Phase 4: Explainable AI for Pneumonia Screening (Group 5)

Course capstone work on **binary classification of chest X-rays** (NORMAL vs PNEUMONIA) using deep learning, with **explainability** so clinicians and reviewers can see *where* the model looks in an image—not only the final label.

This is an **educational research project**. Outputs are **not** validated medical devices and **must not** be used for real clinical decisions.

---

## What this project does

- Trains and compares convolutional models on a labeled chest X-ray dataset, with emphasis on a **ResNet50** backbone and transfer learning (ImageNet pretraining).
- Studies **frozen**, **full fine-tuning**, and **partial** (e.g. layer4 + classifier) fine-tuning strategies, plus thresholding tuned for sensitivity to pneumonia (e.g. **0.9** probability threshold in the notebook analysis).
- Applies **Grad-CAM** (gradient-based class activation maps) so predictions are paired with a **heatmap** over the X-ray, highlighting regions that influenced the score.
- Packages an interactive **Gradio** demo in the notebook: upload an X-ray, view class probabilities, risk band text, and the Grad-CAM visualization.

---

## Repository contents (this deliverable)

| Path | Description |
|------|-------------|
| `external/phase4_xai/Phase_4_XAI_MD_RFS.ipynb` | Full Phase 4 workflow: data, training, evaluation, XAI (Grad-CAM), and Gradio UI. |
| Written report | Submit per course instructions (e.g. Word/PDF); if you keep a copy in-repo, place it alongside the notebook under `external/phase4_xai/`. |

Group submission mirror (notebook + report) may also live on: [DTSC5082-Capstone-Group5](https://github.com/Karthik2920/DTSC5082-Capstone-Group5).

---

## Methodology (summary)

1. **Data** — Chest X-ray images labeled NORMAL vs PNEUMONIA; standard preprocessing (resize, normalization consistent with ImageNet-trained backbones).
2. **Model** — ResNet50 initialized from **ImageNet** weights; final layer replaced for **2-class** output (with dropout on the classifier as in the notebook).
3. **Training** — Progressive strategies: train classifier with frozen backbone, then full or partial unfreezing with smaller learning rates and regularization (e.g. weight decay, gradient clipping) as documented in the notebook.
4. **Evaluation** — Accuracy-oriented metrics plus confusion matrix, ROC/AUC, and emphasis on **false negatives** (missed pneumonia) for screening context.
5. **Explainability** — Grad-CAM on late residual stages (e.g. `layer4`) to visualize spatial support for the predicted class.

Details, hyperparameters, and figures are in the notebook.

---

## How to run the notebook

**Requirements:** Python 3.10+ recommended; **GPU** strongly preferred for training (the notebook is set up for CUDA when available).

1. Open `external/phase4_xai/Phase_4_XAI_MD_RFS.ipynb` in Jupyter, VS Code, or upload to **Google Colab** (the notebook metadata references Colab/GPU).
2. Install dependencies as indicated in the early cells (`torch`, `torchvision`, `gradio`, etc.).
3. Point dataset paths to your local or mounted copy of the X-ray corpus (Kaggle/Colab paths in the notebook may need editing for your machine).
4. Run cells in order through training and evaluation.
5. For the **Gradio** app, run the notebook section that defines `predict_xray` and `gr.Blocks` **after** the trained `model_resnet` and `device` exist. Use `demo.launch(share=True)` for a temporary public link, or deploy permanently via [Hugging Face Spaces](https://huggingface.co/spaces) if the course allows.

---

## Interpreting the demo (high level)

- **Higher pneumonia probability** with thresholding maps to **higher concern** bands in the UI (e.g. critical / high / moderate / low), described in the notebook.
- The **Grad-CAM overlay** should be read as “regions that contributed to the model’s decision,” not as a radiologist’s anatomical finding list.
- **Disagreement** between probability and heatmap quality is a known limitation; the report should discuss failure modes.

---

## Ethics and limitations

- Dataset shift (different hospitals, devices, demographics) can break performance.
- Class imbalance and label noise affect both metrics and explanations.
- Explainability methods approximate attribution; they can be **misleading** under distribution shift or adversarial patterns.
- Use only in **teaching / research** contexts unless a full regulatory and clinical validation path is followed.

---

## Authors

**Group 5 — DTSC 5082**  
Karthik · Manoj · Fidel · Sowmika  

*(Names match the Gradio header in the Phase 4 notebook; adjust if your roster differs.)*

---

## License / course use

Use and redistribution follow your **course instructor’s** policy. Do not redistribute restricted datasets or checkpoints if the data license forbids it.
