# DrBox LLM

## Servidor DELL com Windows

Em PowerShell, instala o llama.cpp.

```powershell
winget install llama.cpp
```

Volta a abrir o PowerShell na pasta do projeto. Se o servidor não tiver WinGet, extrai uma [distribuição oficial do llama.cpp para Windows](https://github.com/ggml-org/llama.cpp/releases) adequada à GPU e adiciona a pasta dos executáveis ao PATH.

```powershell
python llmStratup.py "Explica em português europeu o que é um folheto informativo." --max-tokens 150
```

O script usa o llama.cpp para descarregar o [Gemma 4 em GGUF Q4_K_M](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF) e processar uma pergunta com um contexto de 4096 tokens. Em Windows, basta o Python com a biblioteca padrão e o executável do llama.cpp.

## Mac com Apple Silicon

Execução local de perguntas de texto com o [Gemma 4 26B-A4B IT em MLX de 4 bits](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) num Mac com Apple Silicon e Python arm64.

## Instalação em macOS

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
