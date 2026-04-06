# AI-Powered Resume Screening & Technical Assessment System

An intelligent hiring assistant that helps evaluate candidates based on their **resume** and a **job description**.

This project automates the early stages of technical hiring by combining:

* Resume analysis
* ATS-style scoring
* 10 Job-specific MCQ generation
* 1 DSA coding assessment
* Resume improvement suggestions
* PDF report generation

---

## 🚀 Features

* 📄 Upload Resume in **PDF format**
* 📝 Provide Job Description via **text or URL**
* 📊 Generate **ATS Match Score**
* ✅ Detect **Matched Skills**
* ❌ Detect **Missing Skills**
* 🧠 Generate **Job-Relevant MCQ Questions**
* 💻 Generate **Medium-Level DSA Coding Problem**
* 🤖 Evaluate code and responses using **LLM**
* 📑 Download final **PDF Assessment Report**

---

## 🛠️ Tech Stack

### Core Technologies

* **Python**
* **Streamlit**

### AI / LLM

* **Groq API**

  * `llama-3.1-8b-instant`
  * `llama-3.3-70b-versatile`

### Libraries Used

* **PyPDF2** – Resume text extraction
* **BeautifulSoup** – Job description scraping from URL
* **Requests** – HTTP requests
* **ReportLab** – PDF report generation
* **dotenv** – Environment variable handling
* **JSON / Regex** – Parsing and cleanup

---

## 📂 Project Structure

```bash
resume-online-assessment-main/
│
├── index.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
└── assets/
```

---

## ⚙️ Prerequisites

Before running the project, make sure you have installed:

* **Python 3.10 or above**
* **pip**
* A valid **Groq API Key**

---

## 🔑 Step 1: Get Groq API Key

1. Go to: https://console.groq.com/
2. Sign in / Create account
3. Generate an API key
4. Copy it

---

## 📥 Step 2: Clone or Download the Project

### Option 1 — Clone from GitHub

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### Option 2 — Download ZIP

* Download the ZIP file from GitHub
* Extract it
* Open the folder in **VS Code**

---

## 🧪 Step 3: Create Virtual Environment (Recommended)

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 📦 Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧾 Step 5: Create `.env` File

Inside the project root folder, create a file named:

```bash
.env
```

Add this inside:

```env
GROQ_API_KEY=your_actual_groq_api_key_here
```

---

## ▶️ Step 6: Run the Project

```bash
python -m streamlit run index.py
```

---

## 🌐 Step 7: Open in Browser

After running, Streamlit will show a local URL like:

```bash
Local URL: http://localhost:8501
```

Open it in your browser.

---

## 🧭 How to Use the Project

1. Upload a **Resume PDF**
2. Paste a **Job Description** or provide a **Job URL**
3. Click **Submit & Generate Assessment**
4. Attempt the **MCQ Questions**
5. Solve the **DSA Coding Problem**
6. View:

   * ATS Score
   * Matched Skills
   * Missing Skills
   * Resume Analysis
7. Download the final **PDF Report**

---

## ⚠️ Known Limitations

* ATS score is currently based on **keyword overlap**
* Code evaluation is **AI-assisted**, not compiler-based
* LLM outputs may vary depending on prompt/model behavior
* Groq API has **rate limits**

---
## 📜 License

This project is for **educational and academic purposes**.
