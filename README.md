# MediTriage AI — BioBERT Clinical Specialty Classifier

MediTriage AI is an interactive NLP system designed to automatically triage unstructured patient notes across 22 medical departments. By leveraging domain-specific BioBERT sentence embeddings, it reduces routing bottlenecks while maintaining a human-in-the-loop safety net.

---

## 🚀 Live Demo & Links
- **Live Streamlit App:** [Insert your Streamlit Cloud URL here]
- **GitHub Repository:** https://github.com/your-username/Medical-Triage-Clinical-Notes-Classification

---

## 📊 Performance & Evolution
| Model Strategy | Feature Engineering | CV Accuracy | Key Findings |
| :--- | :--- | :--- | :--- |
| **TF-IDF Baseline** | Term Frequencies | ~28.0% | Failed on medical synonyms and context. |
| **Standard SBERT** | `all-MiniLM-L6-v2` | 46.25% | Captured context, but hit ceiling on clinical jargon. |
| **BioBERT + Data Hygiene** | `S-BioBert` (384-dim) | **76.13%** | Pre-trained biomedical semantics + noise removal. |

- **Weighted F1-Score:** 0.77
- **Target Classes:** 22 Medical Departments

---

## 🔑 Key Features
- **Single Note Triage:** Predicts medical specialties with top probability distributions.
- **Smart Confidence Thresholding:** Automatically flags low-confidence predictions for manual clinical review.
- **Batch Processing:** Upload `.csv` files to classify entire patient queues in seconds.
- **Model Insights Dashboard:** Displays live cross-validation metrics and evaluation summaries.

---

## 🛠️ Tech Stack
- **Language:** Python
- **NLP / Embeddings:** `sentence-transformers` (`pritamdeka/S-BioBert-snli-multinli-stsb`)
- **Classification Engine:** `scikit-learn` (Logistic Regression)
- **Web Interface:** `streamlit`
- **Data Manipulation & Viz:** `pandas`, `numpy`, `matplotlib`, `seaborn`

---

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/Medical-Triage-Clinical-Notes-Classification.git](https://github.com/your-username/Medical-Triage-Clinical-Notes-Classification.git)
   cd Medical-Triage-Clinical-Notes-Classification