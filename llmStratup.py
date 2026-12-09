"""Executar o Gemma 4 do DrBox localmente em Windows ou Apple Silicon."""

import argparse
import platform

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"


CUDA_MODEL_ID = "google/gemma-4-E4B-it"


def load_cuda_model(*, local_files_only=False):
    import torch
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(CUDA_MODEL_ID, local_files_only=local_files_only)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        CUDA_MODEL_ID, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        use_kernels=False, local_files_only=local_files_only,
    ).eval()
    return tokenizer, model


class PromptTooLong(ValueError):
    pass


def generate_text(tokenizer, model, question, max_tokens, *, streamer=None, max_input_tokens=None):
    import torch

    messages = [{"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt"
    )
    prompt_length = inputs["input_ids"].shape[-1]
    if max_input_tokens is not None and prompt_length > max_input_tokens:
        raise PromptTooLong(f"O pedido excede o limite de {max_input_tokens} tokens de entrada.")
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                streamer=streamer)
    answer = output[0, prompt_length:]
    return tokenizer.decode(answer, skip_special_tokens=True), prompt_length, answer.numel()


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

        tokenizer, model = load_cuda_model()
        answer, _, _ = generate_text(tokenizer, model, args.pergunta.strip(), args.max_tokens)
        print(answer)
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
