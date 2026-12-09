# DrBox LLM

Execução local de perguntas de texto com o [Gemma 4 26B-A4B IT em MLX de 4 bits](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) num Mac com Apple Silicon e Python arm64.

## Instalação

Na pasta do projeto, cria e ativa um ambiente virtual.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Primeira execução

```bash
python llmStratup.py "Explica em português europeu o que é um folheto informativo." --max-tokens 150
```

Na primeira execução, o Hugging Face Hub descarrega os pesos para a cache local. Reserva espaço em disco para os pesos e memória unificada para o modelo e o contexto. Depois de concluído o descarregamento, podes executar com a cache em modo offline.

```bash
HF_HUB_OFFLINE=1 python llmStratup.py "Responde apenas com a palavra pronto."
```
