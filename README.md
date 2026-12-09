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

## Medir o desempenho no DELL

Completa a cache executando primeiro a pergunta de exemplo no Windows. Corre o benchmark na mesma máquina e com os restantes serviços na sua carga habitual. Cada comando abre um processo novo, usa apenas os pesos em cache, mede o carregamento do tokenizer e do modelo e guarda o primeiro pedido em separado. Em seguida executa 20 pedidos sequenciais com o modelo residente.

```powershell
.\.venv\Scripts\python.exe benchmark.py --runs 20 --max-tokens 150
.\.venv\Scripts\python.exe benchmark.py --prompt-file exemplos\pedido_rag.txt --runs 20 --max-tokens 150
```

Cada execução cria um ficheiro benchmark-*.json. O relatório guarda versões, contagens de tokens e medições individuais, sem o texto do pedido ou da resposta. O TTFT começa antes da tokenização e termina quando o streamer recebe o primeiro token gerado. A latência termina depois da descodificação da resposta e sincronização CUDA. A taxa de descodificação mede os tokens posteriores ao primeiro. A VRAM atribuída e reservada refere-se ao alocador do PyTorch neste processo. O P95 usa a observação de ordem superior correspondente a 95% da amostra; com 20 pedidos constitui uma primeira estimativa.

O cenário com excerto simula a entrada já preparada pelo RAG. Para medir o efeito do comprimento do contexto, repete com um ficheiro UTF-8 representativo e compara input_tokens. O teste mede a inferência local com um pedido de cada vez. A latência da API, a pesquisa no Qdrant e os tempos de fila exigem medições no serviço integrado.

## FastAPI no servidor DELL

A API carrega o Gemma da cache e executa um pedido de aquecimento antes de aceitar ligações. Usa a conta Windows que executou o benchmark, instala as dependências no mesmo ambiente e inicia um único worker. O modelo fica residente na GPU.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:DRBOX_API_KEY = & .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

O comando gera uma chave para a sessão. Para utilização continuada, guarda-a no gestor de segredos do serviço e configura o mesmo valor no backend ASP.NET. Mantém a chave apenas nos servidores. Em produção com IIS como proxy inverso no DELL, publica o endereço HTTPS do IIS e encaminha os pedidos para http://127.0.0.1:8000.

Para receber HTTPS diretamente no DELL, usa um certificado PEM válido para o nome DNS utilizado pelo cliente e a respetiva chave privada. Substitui os caminhos e restringe a entrada TCP 8443 na firewall aos IP dos servidores autorizados. Executa a alternativa seguinte na sessão que contém DRBOX_API_KEY.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 0.0.0.0 --port 8443 --workers 1 --ssl-certfile C:\certs\fullchain.pem --ssl-keyfile C:\certs\privkey.pem
```

A partir do servidor cliente, com a mesma chave configurada na sua variável DRBOX_API_KEY e um certificado de confiança, substitui o endereço pelo DNS do DELL.

```powershell
$base = 'https://NOME-DNS-DO-DELL:8443'
Invoke-RestMethod "$base/health"
$body = @{ pergunta = 'Explica o que é um folheto informativo.'; max_tokens = 150 } | ConvertTo-Json
Invoke-RestMethod "$base/v1/generate" -Method Post -Headers @{'X-API-Key'=$env:DRBOX_API_KEY} -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

O POST devolve modelo, resposta, tokens_entrada, tokens_saida e duracao_s. Aceita até 4096 tokens de entrada e 512 de saída. Devolve 401 para uma chave inválida, 422 para dados inválidos e 429 com Retry-After quando a GPU está ocupada. O cliente pode repetir pedidos recusados por ocupação com um limite de tentativas. O endpoint executa inferência de texto; o backend DrBox pode incluir na pergunta os excertos já recuperados pelo RAG.
