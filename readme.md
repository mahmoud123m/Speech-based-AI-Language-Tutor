### 🗣️ Live AI Conversation — Speech-Based Language Tutor

An end-to-end speech-based AI language tutor inspired by Duolingo’s conversational features.
Users speak naturally, receive AI responses, and optionally get grammar analysis and corrective feedback.

This project demonstrates how to build a complete ASR → NLP → TTS pipeline and package it for reproducible deployment using Docker.

## 🎯 Key Features

🎤 Speech Input using OpenAI Whisper (ASR)

🧠 Conversational AI with transformer-based NLP

🔊 Neural Text-to-Speech responses

📘 Grammar analysis & feedback

💬 Session-based conversation memory

🐳 Dockerized for reproducible GPU execution

## 🧠 System Architecture

The project is designed as a modular speech-based NLP pipeline.  
The frontend (Streamlit) is intentionally lightweight and serves only as a demo interface, while the core logic remains backend-agnostic and containerized using Docker.

The architecture is illustrated below:

```mermaid
graph TD
    A[User] -->|Uploads Audio / Text| B[Streamlit UI]

    B --> C[Speech-to-Text<br/>Whisper]
    C --> D[Text Prompt]

    D --> E[NLP Model<br/>Transformer / LLM Logic]
    E --> F[Generated Response Text]

    F --> G[Text-to-Speech Engine]
    G --> H[Audio Response]

    H --> B
    F --> B

    subgraph Docker Container
        B
        C
        E
        G
    end
```

In a production setup, the Streamlit UI can be replaced by a web or mobile client using real-time audio streaming without modifying the backend pipeline.

## 🛠️ Tech Stack

ASR: OpenAI Whisper

NLP: Transformers (Hugging Face)

TTS: Edge TTS

UI: Streamlit

Runtime: Docker + NVIDIA CUDA

## 🐳 Why Docker?

This project uses Docker to ensure:

Reproducible environments

Clean dependency management

GPU compatibility for speech and TTS models

Deployment parity between development and demo environments

⚠️ This project requires a GPU and is not intended for CPU-only local execution.

## 🚀 Running the Demo
Requirements

NVIDIA GPU

Docker + NVIDIA Container Toolkit

Build
docker build -t speech-ai-tutor .

Run
docker run --gpus all -p 8501:8501 speech-ai-tutor


Then open:

http://localhost:8501

## Why there is no Docker image

The full system requires a GPU for real-time processing, which results in a very large image (~28 GB). A CPU-only Docker image would run extremely slowly and would not accurately reflect the system’s performance. 

This GitHub repository demonstrates the complete working system with example scripts, and includes a Dockerfile for anyone with GPU access to build and run the container.

## 🎥 Demo Environment

A fully working demo was executed on Kaggle GPU.
This repository focuses on code structure and deployment design, while Kaggle is used as the execution environment.

## 📌 Notes

Audio input is handled via file upload for container compatibility

Designed as a demo system, not a production service

Emphasis is on system design, not model training


## 🎥 Kaggle Demo (No Local GPU Required)

To make the project fully verifiable without requiring a local GPU, the complete system was executed and tested on Kaggle GPU.

A Kaggle notebook is provided to run and validate the entire ASR → NLP → TTS pipeline:

🔗 Full pipeline execution (Kaggle):
https://www.kaggle.com/code/archerms/speech-based-ai-language-tutor

Because the application must be launched via Streamlit, the Streamlit entry script is provided separately:

🔗 Streamlit application script:
https://www.kaggle.com/code/archerms/live-conversation-streamlit

The streamlit.py file is required to run the application and serves as the main entry point for the system.

This setup allows reviewers to observe the system working end-to-end even if they do not have access to a local GPU.

The Kaggle notebook focuses on execution and verification, while this GitHub repository focuses on system design, architecture, and deployment.

## 📌 Important:
If you run the project on Kaggle:

Make sure to replace the ngrok authentication key in the application code before running

A Streamlit .py script is attached at the end of the Kaggle notebook, which can be downloaded and run locally if desired
