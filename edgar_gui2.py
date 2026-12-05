import customtkinter as ctk
import threading
import pyperclip
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import io
from edgar import Company, set_identity
from llama_cpp import Llama

# ==========================================
# 1. LOCAL LLM CONFIGURATION
# ==========================================
MODEL_CHOICE = "360M"  

MODEL_CONFIGS = {
    "360M": {
        "repo_id": "lmstudio-community/SmolLM2-360M-Instruct-GGUF",
        "filename": "SmolLM2-360M-Instruct-Q4_K_M.gguf",
        "n_ctx": 4096,
    },
    "135M": {
        "repo_id": "lmstudio-community/SmolLM2-135M-Instruct-GGUF",
        "filename": "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        "n_ctx": 1024,
    }
}

class LocalLLM:
    def __init__(self):
        self.llm = None
        self.config = MODEL_CONFIGS[MODEL_CHOICE]
    
    def load(self, status_callback=None):
        if self.llm is not None:
            return
            
        if status_callback:
            status_callback(f"⏳ Loading SmolLM2-{MODEL_CHOICE} locally...", "orange")
        
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "llm_models")
        os.makedirs(cache_dir, exist_ok=True)
        
        self.llm = Llama.from_pretrained(
            repo_id=self.config["repo_id"],
            filename=self.config["filename"],
            n_ctx=self.config["n_ctx"],
            n_threads=2,
            n_batch=128,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )
        
        if status_callback:
            status_callback("✅ Local LLM ready!", "green")
    
    def analyze(self, ticker, form_type, filing_date, cf_text, mda_text, status_callback=None):
        if self.llm is None:
            raise RuntimeError("Model not loaded.")
        
        prompt = f"""<|im_start|>system
You are a financial data extractor. Answer only with short, direct facts based on the text. Do not make up numbers.<|im_end|>
<|im_start|>user
Company: {ticker}
Filing: {form_type}
Date: {filing_date}

CASH FLOW DATA:
{cf_text}

MD&A TEXT:
{mda_text}

Answer these 3 questions in short bullet points:
1. Did the company buy back stock or pay dividends? (Yes/No and amount)
2. Did the company issue new stock? (Yes/No)
3. Is the company's operating cash flow positive or negative?

Keep the total answer under 100 words.<|im_end|>
<|im_start|>assistant
"""
        if status_callback:
            status_callback("🧠 Extracting data locally...", "orange")
        
        output = self.llm(
            prompt,
            max_tokens=200,
            temperature=0.1,
            top_p=0.9,
            repeat_penalty=1.2,
            stop=["<|im_end|>", "\n\n", "4."]
        )
        
        return output["choices"][0]["text"].strip()

local_llm = LocalLLM()


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def format_financial_data(df):
    """Cleans up the raw XBRL dataframe for human readability."""
    cols_to_drop = ['depth', 'is_abstract', 'is_total', 'section', 'confidence']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            df[col] = df[col].apply(
                lambda x: f"${x/1e9:.2f}B" if pd.notnull(x) and abs(x) >= 1e9 else 
                          f"${x/1e6:.1f}M" if pd.notnull(x) and abs(x) >= 1e6 else x
            )
    return df.to_markdown(index=False)

def generate_chart_image(df):
    """Generates a dark-mode financial chart, filtered to key metrics."""
    # Force dark background style
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
    
    # Filter to only the 5 most important cash flow metrics to avoid a cluttered legend
    key_terms = ["OperatingActivities", "Repurchase", "Dividend", "InvestingActivities", "FinancingActivities"]
    
    if 'label' in df.columns:
        mask = df['label'].str.contains('|'.join(key_terms), case=False, na=False)
    else:
        mask = df.index.str.contains('|'.join(key_terms), case=False, na=False)
        
    plot_df = df[mask] if mask.any() else df.head(5)
    numeric_df = plot_df.select_dtypes(include=['float64', 'int64'])
    
    if not numeric_df.empty:
        # Use the 'label' column for the legend if available, otherwise use the index
        if 'label' in plot_df.columns:
            numeric_df.index = plot_df['label']
        numeric_df.T.plot(kind='bar', ax=ax, colormap='viridis', width=0.8)
    
    ax.set_title("Capital Allocation & Cash Flow Trends", color='white', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Period", color='white', fontsize=12)
    ax.set_ylabel("Amount ($)", color='white', fontsize=12)
    ax.tick_params(colors='white', labelsize=10)
    
    for spine in ax.spines.values():
        spine.set_color('white')
        
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, loc: f"${x/1e9:.1f}B" if abs(x) >= 1e9 else f"${x/1e6:.0f}M"
    ))
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    buf = io.BytesIO()
    # Explicitly save with a dark background color
    fig.savefig(buf, format='png', dpi=100, facecolor='#1e1e1e', bbox_inches='tight')
    buf.seek(0)
    
    img = Image.open(buf)
    plt.close(fig)
    plt.style.use('default') # Reset matplotlib style
    
    return img


# ==========================================
# 3. DESKTOP APP UI
# ==========================================
class SecLlmApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("SEC EDGAR Local Analyzer")
        self.geometry("900x750")
        self.minsize(700, 500)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # Header
        self.label = ctk.CTkLabel(self, text="📊 SEC EDGAR Local Analyzer", font=ctk.CTkFont(size=20, weight="bold"))
        self.label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # Controls Frame
        self.frame_controls = ctk.CTkFrame(self)
        self.frame_controls.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.frame_controls.grid_columnconfigure((1, 3), weight=1)

        ctk.CTkLabel(self.frame_controls, text="Ticker:").grid(row=0, column=0, padx=10, pady=10)
        self.entry_ticker = ctk.CTkEntry(self.frame_controls, placeholder_text="e.g. AAPL")
        self.entry_ticker.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

        ctk.CTkLabel(self.frame_controls, text="Form:").grid(row=0, column=2, padx=10, pady=10)
        self.combo_form = ctk.CTkComboBox(self.frame_controls, values=["10-K", "10-Q", "8-K"])
        self.combo_form.set("10-K")
        self.combo_form.grid(row=0, column=3, padx=10, pady=10, sticky="ew")

        self.btn_fetch = ctk.CTkButton(self.frame_controls, text="1. Fetch Data", command=self.start_fetch)
        self.btn_fetch.grid(row=0, column=4, padx=10, pady=10)

        self.btn_analyze = ctk.CTkButton(self.frame_controls, text="2. Analyze with AI", command=self.start_analysis, state="disabled", fg_color="green", hover_color="darkgreen")
        self.btn_analyze.grid(row=0, column=5, padx=10, pady=10)

        self.label_status = ctk.CTkLabel(self, text="Ready. Enter a ticker and click 'Fetch Data'.", text_color="gray")
        self.label_status.grid(row=2, column=0, padx=20, pady=5)

        # --- TABVIEW SETUP ---
        self.tabview = ctk.CTkTabview(self)
        self.tabview.grid(row=3, column=0, padx=20, pady=(0, 10), sticky="nsew")
        self.tabview.add("Raw Filing Data")
        self.tabview.add("Financial Chart")
        self.tabview.add("AI Analysis")

        # Tab 1: Raw Data
        self.text_raw = ctk.CTkTextbox(self.tabview.tab("Raw Filing Data"), wrap="none", font=ctk.CTkFont(family="Consolas", size=12))
        self.text_raw.pack(fill="both", expand=True, padx=10, pady=10)

        # Tab 2: Chart (Using a simple Frame to avoid ScrollableFrame widget destruction bugs)
        self.chart_frame = ctk.CTkFrame(self.tabview.tab("Financial Chart"), fg_color="transparent")
        self.chart_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.chart_placeholder = ctk.CTkLabel(
            self.chart_frame, 
            text="Chart will appear here after fetching data.", 
            text_color="gray",
            font=ctk.CTkFont(size=14)
        )
        self.chart_placeholder.pack(expand=True, pady=50)
        
        # Variable to hold the current chart image label so we can destroy it later
        self.chart_img_label = None

        # Tab 3: AI Analysis
        self.text_ai = ctk.CTkTextbox(self.tabview.tab("AI Analysis"), wrap="word", font=ctk.CTkFont(family="Consolas", size=12))
        self.text_ai.pack(fill="both", expand=True, padx=10, pady=10)

        self.btn_copy = ctk.CTkButton(self.tabview.tab("AI Analysis"), text="📋 Copy Analysis to Clipboard", height=35, command=self.copy_to_clipboard, state="disabled")
        self.btn_copy.pack(padx=10, pady=(0, 10), side="bottom")

        # Variables to store fetched data
        self.current_ticker = ""
        self.current_form = ""
        self.current_date = ""
        self.current_cf_text = ""
        self.current_mda_text = ""

    def update_status(self, text, color="gray"):
        self.label_status.configure(text=text, text_color=color)

    # --- STEP 1: FETCH DATA ---
    def start_fetch(self):
        ticker = self.entry_ticker.get().strip().upper()
        if not ticker:
            self.update_status("❌ Please enter a ticker symbol!", "red")
            return
        
        self.btn_fetch.configure(state="disabled", text="Fetching...")
        self.btn_analyze.configure(state="disabled")
        self.text_raw.delete("0.0", "end")
        self.text_ai.delete("0.0", "end")
        self.tabview.set("Raw Filing Data")
        
        thread = threading.Thread(target=self.run_fetch, args=(ticker,))
        thread.daemon = True
        thread.start()

    def run_fetch(self, ticker):
        try:
            set_identity("todd.b.thomas@gmail.com")
            company = Company(ticker)
            filings = company.get_filings(form=self.combo_form.get())
            
            if not filings:
                self.after(0, lambda: self.update_status(f"❌ No filings found for {ticker}.", "red"))
                return
            
            latest_filing = filings.latest()
            self.after(0, lambda: self.update_status("📊 Extracting data..."))
            
            cf_statement = company.cash_flow_statement(periods=3, as_dataframe=True)
            keywords = ["repurchase", "dividend", "issuance", "stock", "equity", "compensation", "income", "cash"]
            
            if 'label' in cf_statement.columns:
                search_text = cf_statement.index.astype(str) + " " + cf_statement['label'].astype(str)
            else:
                search_text = cf_statement.index.astype(str)
                
            mask = search_text.str.contains('|'.join(keywords), case=False, na=False)
            filtered_cf = cf_statement[mask] if mask.any() else cf_statement
            
            cf_text_clean = format_financial_data(filtered_cf)
            chart_pil_image = generate_chart_image(filtered_cf)

            filing_obj = latest_filing.obj()
            mda_text = filing_obj.get("Item 7", 
                           filing_obj.get("Item 7A", 
                           filing_obj.get("Item 2", 
                           filing_obj.get("Management's Discussion", "MD&A not found."))))
            
            mda_snippet = mda_text[:2000] + "\n\n... [MD&A truncated for length] ..." if len(mda_text) > 2000 else mda_text

            self.current_ticker = ticker
            self.current_form = self.combo_form.get()
            self.current_date = latest_filing.filing_date
            self.current_cf_text = cf_text_clean
            self.current_mda_text = mda_snippet

            display_text = f"COMPANY: {ticker}\nFILING: {self.current_form} | DATE: {self.current_date}\n{'='*60}\n\nCASH FLOW DATA:\n{self.current_cf_text}\n\n{'='*60}\n\nMD&A TEXT:\n{self.current_mda_text}"
            
            def finish_fetch():
                # 1. Update Text Tab
                self.text_raw.insert("0.0", display_text)
                
                # 2. Update Chart Tab (Explicitly destroy the old label if it exists)
                if self.chart_img_label is not None:
                    self.chart_img_label.destroy()
                if self.chart_placeholder is not None:
                    self.chart_placeholder.destroy()
                    self.chart_placeholder = None
                    
                self.chart_ctk_image = ctk.CTkImage(
                    light_image=chart_pil_image, 
                    dark_image=chart_pil_image, 
                    size=(chart_pil_image.width, chart_pil_image.height)
                )
                
                self.chart_img_label = ctk.CTkLabel(self.chart_frame, image=self.chart_ctk_image, text="")
                self.chart_img_label.pack(pady=20)
                
                # 3. Update Status and Buttons
                self.update_status(f"✅ Data fetched for {ticker}! Ready to analyze.", "green")
                self.btn_fetch.configure(state="normal", text="1. Fetch Data")
                self.btn_analyze.configure(state="normal")
            
            self.after(0, finish_fetch)
            
        except Exception as e:
            self.after(0, lambda: self.update_status(f"❌ Error: {str(e)}", "red"))
            self.after(0, lambda: self.btn_fetch.configure(state="normal", text="1. Fetch Data"))

    # --- STEP 2: ANALYZE DATA ---
    def start_analysis(self):
        self.btn_analyze.configure(state="disabled", text="Thinking...")
        self.btn_copy.configure(state="disabled")
        self.text_ai.delete("0.0", "end")
        self.tabview.set("AI Analysis")
        
        thread = threading.Thread(target=self.run_analysis)
        thread.daemon = True
        thread.start()

    def run_analysis(self):
        try:
            local_llm.load(status_callback=lambda msg, color: self.after(0, lambda: self.update_status(msg, color)))
            
            result = local_llm.analyze(
                ticker=self.current_ticker,
                form_type=self.current_form,
                filing_date=self.current_date,
                cf_text=self.current_cf_text,
                mda_text=self.current_mda_text,
                status_callback=lambda msg, color: self.after(0, lambda: self.update_status(msg, color))
            )
            
            def finish_analysis():
                self.text_ai.insert("0.0", result)
                self.update_status(f"✅ Analysis complete for {self.current_ticker}!", "green")
                self.btn_analyze.configure(state="normal", text="2. Analyze with AI")
                self.btn_copy.configure(state="normal")
            
            self.after(0, finish_analysis)
            
        except Exception as e:
            self.after(0, lambda: self.update_status(f"❌ AI Error: {str(e)}", "red"))
            self.after(0, lambda: self.btn_analyze.configure(state="normal", text="2. Analyze with AI"))

    def copy_to_clipboard(self):
        text = self.text_ai.get("0.0", "end").strip()
        pyperclip.copy(text)
        self.update_status("📋 Copied analysis to clipboard!", "green")


# ==========================================
# 4. RUN THE APP
# ==========================================
if __name__ == "__main__":
    ctk.set_appearance_mode("Dark")
    ctk.set_default_color_theme("blue")
    app = SecLlmApp()
    app.mainloop()