import os
import gradio as gr
import requests

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("SOC_API_KEY", "")
SHARE = os.getenv("UI_SHARE", "false").lower() == "true"


GOOGLE_MODELS = [
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    
]


GROQ_MODELS = [
    "llama-3.3-70b-versatile", # Added 70B for more power
    "llama-3.1-8b-instant",
]


HF_MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.3", # <-- test (not gated)
    "mistralai/Mixtral-8x22B-Instruct-v0.1",
    "meta-llama/Llama-3.1-70B-Instruct",
]


PROVIDER_CHOICES = ["google", "groq", "hf"]


PROVIDER_TO_MODELS = {
    "google": GOOGLE_MODELS,
    "groq": GROQ_MODELS,
    "hf": HF_MODELS, 
}

# (Does not include 'kql', 'spl', or 'mitre' which have their own tabs)
FEATURE_MODES = [
    "compliance", 
    "forensics", 
    "ioc", 
    "malware", 
    "patch", 
    "phishing", 
    "risk", 
    "threat_actor", 
    "vulnerability", 
    "yara"
]


def headers():
    return {"X-API-Key": API_KEY} if API_KEY else {}

def call(path: str, payload: dict):
    url = f"{API_BASE}{path}"
    # Increased timeout to 180s for potentially long-running modes
    r = requests.post(url, json=payload, headers=headers(), timeout=180) 
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text
        raise gr.Error(f"{path} failed: {detail}")
    return r.json()

def ui_ask(question: str, provider: str, model: str):
    data = call("/ask", {"question": question, "provider": provider, "model": model})
    answer = data["answer"]
    lines = []
    for d in data["top_context"]:
        name = d.get("name")
        ext = d.get("external_ids") or []
        tacts = d.get("tactics") or []
        tid = next((x for x in ext if str(x).upper().startswith("T")), None)
        if name and tid:
            lines.append(f"- {name} | {tid} | {', '.join(tacts)}")
    return answer, "\n".join(lines)

def ui_map(evidence: str):
    data = call("/map_to_mitre", {"evidence": evidence})
    rows = []
    for t in data["techniques"]:
        rows.append([
            t.get("technique_id"),
            t.get("name"),
            "",  # tactics shown in context below
            (t.get("snippet") or "")[:160]
        ])
    return rows[:5]

def ui_suggest(log_excerpt: str, siem: str, provider: str, model: str):
    data = call("/suggest_queries", {"log_excerpt": log_excerpt, "siem": siem, "provider": provider, "model": model})
    return "\n".join(data["queries"])


def ui_mode_handler(mode: str, user_input: str, provider: str, model: str):
    if not mode:
        raise gr.Error("Please select a feature mode from the dropdown.")
    if not user_input:
        raise gr.Error("Please provide an input (e.g., log, CVE, finding).")
        
    endpoint = f"/{mode.lower()}" # The endpoint path matches the mode name
    payload = {"input": user_input, "provider": provider, "model": model}
    
    data = call(endpoint, payload)
    return data.get("result", "No result found.")


def update_models(provider_value: str):
    models = PROVIDER_TO_MODELS.get(provider_value, [])
    default = models[0] if models else ""
    return gr.Dropdown(choices=models, value=default)

with gr.Blocks(title="AI SOC Copilot (Hardened MVP)") as demo:
    # Connection settings
    with gr.Row():
        api_key_box = gr.Textbox(label="API Key (X-API-Key)", value=API_KEY, type="password")
        api_base_box = gr.Textbox(label="API Base", value=API_BASE)

    def set_env(key, base):
        global API_KEY, API_BASE
        API_KEY = key
        API_BASE = base.rstrip("/")
        return f"Configured API {API_BASE}"

    status_box = gr.Textbox(label="Status", interactive=False)
    gr.Button("Apply").click(set_env, inputs=[api_key_box, api_base_box], outputs=[status_box])

    with gr.Tabs():
        # Tab 1: Ask
        with gr.TabItem("Ask"):
            gr.Markdown("## Ask (General RAG)")
            with gr.Row():
                provider = gr.Radio(choices=PROVIDER_CHOICES, value="google", label="Provider")
                model_dd = gr.Dropdown(
                    label="Model",
                    choices=PROVIDER_TO_MODELS["google"],
                    value=PROVIDER_TO_MODELS["google"][0],
                    allow_custom_value=False
                )
                provider.change(fn=update_models, inputs=provider, outputs=model_dd)

            q = gr.Textbox(label="Question")
            answer = gr.Textbox(label="Answer", lines=10)
            sources = gr.Textbox(label="Top context", lines=8)
            gr.Button("Run").click(ui_ask, inputs=[q, provider, model_dd], outputs=[answer, sources])

        # Tab 2: Map to MITRE
        with gr.TabItem("Map to MITRE"):
            gr.Markdown("## Map to MITRE")
            ev = gr.Textbox(label="Evidence / Findings", lines=6)
            table = gr.Dataframe(headers=["Technique ID", "Name", "Tactics", "Snippet"], datatype=["str","str","str","str"])
            gr.Button("Map").click(ui_map, inputs=[ev], outputs=[table])

        # Tab 3: Suggest Queries
        with gr.TabItem("Suggest Queries"):
            gr.Markdown("## Suggest Queries")
            with gr.Row():
                provider2 = gr.Radio(choices=PROVIDER_CHOICES, value="google", label="Provider")
                model_dd2 = gr.Dropdown(
                    label="Model",
                    choices=PROVIDER_TO_MODELS["google"],
                    value=PROVIDER_TO_MODELS["google"][0],
                    allow_custom_value=False
                )
                provider2.change(fn=update_models, inputs=provider2, outputs=model_dd2)

            le = gr.Textbox(label="Log excerpt", lines=6)
            siem = gr.Radio(choices=["kql", "spl"], value="kql", label="SIEM")
            qs = gr.Textbox(label="Suggested queries", lines=6)
            gr.Button("Suggest").click(ui_suggest, inputs=[le, siem, provider2, model_dd2], outputs=[qs])
        
        # Tab 4: Feature Modes 
        with gr.TabItem("Feature Modes"):
            gr.Markdown("## Feature Modes")
            
            with gr.Row():
                mode_select = gr.Dropdown(choices=FEATURE_MODES, label="Select Mode")
            
            with gr.Row():
                provider3 = gr.Radio(choices=PROVIDER_CHOICES, value="google", label="Provider")
                model_dd3 = gr.Dropdown(
                    label="Model",
                    choices=PROVIDER_TO_MODELS["google"],
                    value=PROVIDER_TO_MODELS["google"][0],
                    allow_custom_value=False
                )
                provider3.change(fn=update_models, inputs=provider3, outputs=model_dd3)

            mode_input = gr.Textbox(label="Input (e.g., log, CVE, finding)", lines=6)
            mode_output = gr.Textbox(label="Result", lines=10)
            gr.Button("Run Mode").click(
                ui_mode_handler, 
                inputs=[mode_select, mode_input, provider3, model_dd3], 
                outputs=[mode_output]
            )

if __name__ == "__main__":
    demo.launch(share=SHARE, server_name="0.0.0.0")