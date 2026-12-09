"""Executar o Gemma 4 do DrBox localmente em Windows ou Apple Silicon."""

import argparse
import platform

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pergunta", help="Texto a enviar ao modelo")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Limite de tokens da resposta (por omissão, 256)")
    args = parser.parse_args()
    if not args.pergunta.strip() or args.max_tokens < 1:
        parser.error("Indica uma pergunta e um limite de tokens positivo.")
    if platform.system() == "Windows":
        import torch
        if not torch.cuda.is_available():
            parser.exit(1, "CUDA indisponível. Verifica a instalação do PyTorch "
                           "com CUDA e o controlador NVIDIA.\n")

        from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

        model_id = "google/gemma-4-E4B-it"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": "cuda:0"}, use_kernels=False
        ).eval()
        messages = [{"role": "user", "content": args.pergunta.strip()}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False)
        answer = output[0, inputs["input_ids"].shape[-1]:]
        print(tokenizer.decode(answer, skip_special_tokens=True))
        return

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.exit(1, "Esta configuração requer Windows ou macOS com Python nativo para Apple Silicon.\n")

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    model, processor = load(MODEL_ID)
    prompt = apply_chat_template(processor, load_config(MODEL_ID),
                                 args.pergunta.strip(), num_images=0)
    result = generate(model, processor, prompt, max_tokens=args.max_tokens,
                      temperature=0.0, verbose=False)
    print(result.text)


if __name__ == "__main__":
    main()
