Partes deste laboratorio foram geradas/complementadas com IA, revisadas e validadas por Carlos Eugenio.

# Laboratorio 10: Pipeline Definitivo com RAG, QLoRA e Otimizacao de Inferencia

## Entrega

Este repositorio contem o script `lab10_pipeline.py`, preparado para executar o roteiro do laboratorio em GPU NVIDIA com:

- carregamento quantizado em 4 bits via `BitsAndBytesConfig`;
- simulacao de contexto RAG com cerca de 10.000 a 15.000 tokens;
- geracao de 100 tokens sem KV Cache;
- geracao de 100 tokens com KV Cache e tentativa de `attn_implementation="flash_attention_2"`;
- coleta de tempo total, VRAM apos carregamento e pico de VRAM com `torch.cuda.max_memory_allocated()`.

O comando usado para executar foi:

```powershell
uv run python lab10_pipeline.py
```

## Resultado da execucao local

A GPU foi detectada corretamente:

- GPU: NVIDIA GeForce RTX 3060
- VRAM total: 12288 MB
- VRAM em uso antes do benchmark: aproximadamente 862 MB
- Driver: 596.36
- CUDA reportado pelo `nvidia-smi`: 13.2

O benchmark completo nao foi executado porque o ambiente Python disponivel pelo `uv` nao possui `torch`, `transformers`, `bitsandbytes` e `accelerate`. Como a instrucao do trabalho local foi nao instalar nenhum pacote via pip, as metricas reais de carregamento quantizado, tempo de geracao e pico de VRAM foram registradas como indisponiveis em `benchmark_results.json`, em vez de serem estimadas artificialmente.

## Como executar quando o ambiente estiver pronto

Com as dependencias ja instaladas fora deste laboratorio, rode:

```powershell
uv run python lab10_pipeline.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --target-tokens 12000 --new-tokens 100
```

O script gera `benchmark_results.json` com duas medicoes: `sem_kv_cache` e `kv_cache_flashattention`. Caso o FlashAttention-2 nao esteja disponivel no Windows, o script registra o motivo no erro padrao e executa a segunda etapa com a implementacao padrao de atencao, mantendo o KV Cache ativo.

## Parecer tecnico

A combinacao de QLoRA, KV Cache e FlashAttention ataca gargalos diferentes do Transformer. A quantizacao em 4 bits reduz o custo fixo de carregar os pesos do modelo na VRAM, permitindo que uma GPU como a RTX 3060 de 12 GB consiga manter um modelo gerador pequeno ou medio residente em memoria. O KV Cache evita recomputar as chaves e valores de todos os tokens anteriores a cada novo token gerado, o que transforma a etapa autoregressiva de uma repeticao desperdicada em uma reutilizacao incremental. Ja o FlashAttention reorganiza o calculo da atencao para reduzir leituras e escritas na memoria global da GPU, usando melhor a hierarquia de memoria e evitando materializar matrizes intermediarias gigantes de atencao. Em conjunto, essas tecnicas reduzem tanto o tamanho do modelo quanto o custo de memoria e tempo durante o prompting e a geracao.

Mesmo assim, um contexto de 2 milhoes de tokens mudaria a escala do problema. FlashAttention melhora o uso da memoria e do hardware, mas nao elimina completamente a dependencia estrutural da atencao em relacao ao comprimento da sequencia; o Transformer ainda precisa representar e combinar informacoes de uma janela enorme, e o KV Cache tambem cresce com o numero de tokens armazenados. Nesse regime, a industria tende a buscar arquiteturas com complexidade mais favoravel para sequencias extremas, como State Space Models e variantes inspiradas em Mamba, que processam sequencias por estados recorrentes comprimidos e podem operar com memoria efetivamente constante em relacao ao comprimento do contexto. Para milhoes de tokens, a solucao deixa de ser apenas otimizar atencao e passa a exigir mudar a propria arquitetura.
