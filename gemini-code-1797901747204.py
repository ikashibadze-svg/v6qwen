import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def evaluate_early_exit(
    model_name: str = "gpt2",
    prompts: list[str] | None = None,
    prob_threshold: float = 0.85,
    margin_threshold: float = 2.0,
    patience: int = 2,
    device: str | None = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Загрузка модели: {model_name} на {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    if prompts is None:
        prompts = [
            "The capital of France is",
            "2 + 2 =",
            "The color of the clear sky is",
            "Water freezes at 0 degrees",
            "In Python, a function is defined using the keyword",
            "The largest planet in our solar system is",
            "To exit a loop early in Python, you use the statement",
            "The opposite of hot is",
            "Albert Einstein developed the theory of",
            "The first day of the week is usually",
        ]

    num_layers = model.config.n_layer
    total_layers_full = 0
    total_layers_used = 0
    exact_matches = 0

    print("\n" + "=" * 95)
    print(
        f"{'Prompt':<48} | {'Exit':>5} | {'Skip%':>6} | "
        f"{'Top1(Early)':<12} | {'Top1(Final)':<12} | {'OK'}"
    )
    print("-" * 95)

    t0 = time.perf_counter()

    with torch.no_grad():
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            outputs = model(**inputs, output_hidden_states=True)

            # hidden_states[0] — эмбеддинги; [1..L] — выходы слоёв трансформера
            hidden_states = outputs.hidden_states
            final_logits = outputs.logits[0, -1, :]
            final_top1_id = int(torch.argmax(final_logits).item())
            final_token = repr(tokenizer.decode([final_top1_id]))

            exit_layer = num_layers
            early_top1_id = final_top1_id
            prev_top1 = None
            streak = 0

            for layer_idx in range(1, num_layers + 1):
                # Проекция промежуточного состояния в пространство токенов (Logit Lens)
                h = hidden_states[layer_idx][0, -1, :]
                h_norm = model.transformer.ln_f(h)
                logits = model.lm_head(h_norm)

                probs = F.softmax(logits, dim=-1)
                top2_vals, top2_ids = torch.topk(logits, k=2)
                top1_id = int(top2_ids[0].item())
                margin = float((top2_vals[0] - top2_vals[1]).item())
                top1_prob = float(probs[top1_id].item())

                # Проверка устойчивости лидера
                if top1_id == prev_top1:
                    streak += 1
                else:
                    streak = 1
                    prev_top1 = top1_id

                # Критерий досрочного раскрытия (SOC + V6 early exit)
                if (
                    top1_prob >= prob_threshold
                    and margin >= margin_threshold
                    and streak >= patience
                ):
                    exit_layer = layer_idx
                    early_top1_id = top1_id
                    break

            early_token = repr(tokenizer.decode([early_top1_id]))
            is_match = early_top1_id == final_top1_id

            total_layers_full += num_layers
            total_layers_used += exit_layer
            if is_match:
                exact_matches += 1

            skip_pct = 100.0 * (num_layers - exit_layer) / num_layers
            short_prompt = (prompt[:45] + "...") if len(prompt) > 48 else prompt
            print(
                f"{short_prompt:<48} | {exit_layer:>2}/{num_layers:<2} | {skip_pct:>5.1f}% | "
                f"{early_token:<12} | {final_token:<12} | {'✅' if is_match else '❌'}"
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_skip = 100.0 * (total_layers_full - total_layers_used) / total_layers_full
    match_rate = 100.0 * exact_matches / len(prompts)

    print("=" * 95)
    print(f"Всего запросов:            {len(prompts)}")
    print(f"Точное совпадение с финалом: {match_rate:.1f}% ({exact_matches}/{len(prompts)})")
    print(f"Пропущено слоёв (среднее):  {avg_skip:.1f}% ({total_layers_full - total_layers_used}/{total_layers_full})")
    print(f"Время анализа (полный прогон для замера): {elapsed_ms:.1f} мс")


if __name__ == "__main__":
    # Попробуй менять prob_threshold (0.7 / 0.85 / 0.95) и patience (1 / 2 / 3),
    # чтобы увидеть компромисс между % пропущенных слоёв и точностью совпадения.
    evaluate_early_exit(
        model_name="gpt2",
        prob_threshold=0.85,
        margin_threshold=2.0,
        patience=2,
    )