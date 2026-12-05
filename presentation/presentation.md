---
marp: true
---

---
marp: true
theme: default
class: invert
paginate: true
---

# 📊 SEC EDGAR Local Analyzer
### Privacy-First Financial AI on Edge Hardware
**Hackathon Project 2026**

---

# 🚨 The Problem
- **Messy Data:** SEC EDGAR filings are raw HTML and complex XBRL.
- **Privacy Risks:** Analyzing financial data with Cloud LLMs (ChatGPT/Claude) requires sending sensitive corporate data to third-party servers.
- **Cost:** API tokens add up quickly when scanning multiple 10-Ks.

---

# 💡 The Solution
A fully local, offline desktop application that:
1. Fetches and parses SEC 10-K/10-Q filings.
2. Extracts Cash Flow statements and MD&A text.
3. Renders clean, dark-mode financial charts.
4. Summarizes capital allocation trends using a **Local LLM**.

---

# 🛠️ The Tech Stack
- **Data:** `edgartools` (Python SEC EDGAR API)
- **UI:** `CustomTkinter` (Modern Dark Mode GUI)
- **Visualization:** `Matplotlib` + `Pillow` (In-memory chart rendering)
- **Local AI:** `llama.cpp` running **SmolLM2-360M-Instruct** (GGUF Q4)

---

# 📈 How It Works
1. **Fetch:** App pulls the latest Cash Flow data and MD&A section.
2. **Visualize:** Generates a grouped bar chart (Buybacks, Dividends, Operating CF).
3. **Analyze:** The local 360M parameter model reads the data and outputs a strict, factual summary of stock buybacks, dilution, and financial health.

---

# 🥔 The "Potato" Test
- **Hardware:** Intel Core m3-6500Y (4.5W, Dual-Core, 2015-era tablet chip).
- **Performance:** SmolLM2-360M generates ~10 words/sec.
- **Conclusion:** Complex financial extraction and local AI summarization is viable on extreme edge hardware. No GPU required.