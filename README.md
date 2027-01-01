# My Projects

Hi, I'm Ravi Teja. I build Python applications in retrieval-augmented generation (RAG), computer vision and machine learning.

## Main projects

### [Enterprise Policy RAG Assistant](Generative-AI/enterprise-rag-assistant-v1) · [Live demo](https://enterprise-rag-assistant-v1.pages.dev/)

Answers workplace-policy questions with source citations, over 12 fictional policy PDFs (1,985 passages).

- Python pipeline: FastAPI, Streamlit, Gemini embeddings, Qdrant, BM25S and reciprocal rank fusion
- Benchmarked on 120 questions (108 answerable): **93.5% Hit@10 and 0.70 MRR**, against 76.9% Hit@10 for BM25 alone
- Separate Cloudflare deployment: Workers, Vectorize and D1

### [Warehouse Vision System](Computer-Vision/realtime-warehouse-vision-system)

Tracks boxes and pallets in prerecorded warehouse video. Uses a fine-tuned six-class YOLOv8 detector, ByteTrack, QR decoding, PostgreSQL event storage and a Streamlit dashboard. It does not process a live CCTV feed.

### [AI MatchMove](Computer-Vision/ai-matchmove)

Camera tracking for VFX shots. FastAPI and React, OpenCV optical flow, optional SAM ViT-B masks, SIFT matching, PyCOLMAP reconstruction and Blender export. Tested inputs and failures are listed in its [validation report](Computer-Vision/ai-matchmove/VALIDATION.md).

### [Customer Churn Prediction](Machine-Learning/Customer-Churn-Prediction)

XGBoost classifier with SHAP explanations and a Streamlit app for single and batch predictions. Held-out test on 811 customers: **0.85 ROC-AUC and 0.66 F1**.

## Other projects

| Project | What it does |
| --- | --- |
| [RBI Financial RAG Assistant](Generative-AI/rbi-financial-rag-assistant) | Questions over RBI regulations with a local LLM |
| [Multimodal AI Assistant](Generative-AI/multimodal-ai-assistant) | Questions over documents, images, audio and video |
| [Uber Ride Cancellations](Data-Analytics/Uber-Ride-Cancellations-and-Wasted-Capacity-Analysis) | SQL, Python and Power BI analysis |
| [Retail Sales Insights](Data-Analytics/Retail-Sales-Insights-Customer-Segmentation) | Sales trends and customer segmentation |
| [ATM System](Python-Projects/ATM) | Banking web app in Python with a database |

Each project's README lists its setup steps and limitations. Model weights, API keys and some datasets are not included.
