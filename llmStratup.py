"""Executar o Gemma 4 do DrBox localmente em Apple Silicon."""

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
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.exit(1, "Esta configuração requer macOS e Python nativo para Apple Silicon.\n")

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
