# DrBox LLM

## Servidor DELL com Windows

O servidor usa o Gemma 4 E4B IT em BF16 com PyTorch e CUDA. Com o Python 3.14 x64, executa estes comandos na pasta do projeto (se a pasta `.venv` já existe, usa-a diretamente).

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -U -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device='cuda'), torch.cuda.get_device_name(0))"
.\.venv\Scripts\python.exe llmStratup.py "Explica em português europeu o que é um folheto informativo." --max-tokens 150
```

Na primeira execução, o Hugging Face descarrega os pesos do [Gemma 4 E4B IT](https://huggingface.co/google/gemma-4-E4B-it). Nas execuções seguintes, o modelo é carregado a partir da cache local.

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
