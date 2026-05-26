import traceback
from src.model_loader import load_model
from src.prompt_templates import build_prompt
from src.inference import _prepare_inputs

try:
    tokenizer, model, model_type = load_model("google/flan-t5-small")
    prompt = "Comment réinitialiser mon mot de passe ?"
    model_input = build_prompt("question_answering", prompt)
    inputs = _prepare_inputs(tokenizer, model_input)
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else None
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model.generate(**inputs, max_new_tokens=80)
    print("Generated ok; output_ids shape:", getattr(out, 'shape', None))
except Exception:
    traceback.print_exc()
