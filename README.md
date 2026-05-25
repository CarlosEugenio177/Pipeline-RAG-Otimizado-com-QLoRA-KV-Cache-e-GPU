Partes deste laboratorio foram geradas/complementadas com IA, revisadas e validadas por Carlos Eugenio.

# Laboratorio 10: RAG, QLoRA e Otimizacao de Inferencia na GPU

## Objetivo

Este projeto implementa um pipeline de inferencia para simular um RAG corporativo medico com contexto longo, carregamento quantizado em 4 bits, comparacao entre geracao sem KV Cache e geracao otimizada com KV Cache, alem de tentativa de ativacao do FlashAttention-2.

O laboratorio foi executado em uma NVIDIA GeForce RTX 3060 com 12 GB de VRAM.

## Arquivos da entrega

- `lab10_pipeline.py`: script principal do benchmark.
- `requirements.txt`: dependencias Python do laboratorio.
- `CUDA_INSTALL.md`: anotacoes para corrigir instalacao CPU-only do PyTorch.
- `benchmark_results.json`: metricas coletadas na execucao local.
- `README.md`: relatorio tecnico e analise arquitetural.

## Como executar

Com a `.venv` ativa:

```powershell
python lab10_pipeline.py --target-tokens 4000 --new-tokens 50
```

Esse comando foi usado como execucao validada localmente porque a etapa sem KV Cache com contexto grande pode travar uma RTX 3060 de 12 GB. Para o cenario maior do enunciado, o script tambem aceita:

```powershell
python lab10_pipeline.py --target-tokens 10000 --new-tokens 100
```

Por seguranca, quando o contexto passa de 2048 tokens, a etapa `sem_kv_cache` e registrada como `skipped_safety` em vez de forcar uma alocacao que pode congelar o computador. O modo perigoso existe apenas para demonstracao controlada:

```powershell
python lab10_pipeline.py --target-tokens 4000 --new-tokens 50 --unsafe-run-no-cache
```

Esse modo nao e recomendado na RTX 3060.

## Checklist dos requisitos

| Requisito do roteiro | Status | Evidencia |
|---|---:|---|
| Carregar modelo gerador autoregressivo | Atendido | `Qwen/Qwen2.5-0.5B-Instruct` |
| Usar quantizacao QLoRA/4-bit com bitsandbytes | Atendido | `load_in_4bit=True`, `bnb_4bit_compute_dtype=torch.float16` |
| Registrar VRAM do modelo quantizado | Atendido | 436.29 MB |
| Simular contexto RAG medico | Atendido | texto sintetico gerado em `lab10_pipeline.py` |
| Passar contexto pelo `AutoTokenizer` | Atendido | contexto medido em tokens reais do tokenizador |
| Forcar geracao sem KV Cache | Adaptado por seguranca | etapa registrada como `skipped_safety` acima de 2048 tokens |
| Medir tempo e pico de VRAM | Atendido no caminho otimizado | `benchmark_results.json` |
| Ativar KV Cache | Atendido | `use_cache=True` |
| Solicitar FlashAttention-2 | Atendido parcialmente | `attn_implementation="flash_attention_2"` solicitado; pacote `flash-attn` ausente no Windows |
| Redigir parecer tecnico em 2 paragrafos | Atendido | secao "Parecer tecnico" |
| Tag/release `v1.0` | Atendido localmente | tag Git `v1.0` criada |

## Ambiente

- GPU: NVIDIA GeForce RTX 3060
- VRAM total: 12288 MB
- Driver NVIDIA: 596.36
- CUDA reportado pelo `nvidia-smi`: 13.2
- Modelo usado: `Qwen/Qwen2.5-0.5B-Instruct`
- Quantizacao: 4-bit NF4 com double quantization
- Observacao: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` foi testado inicialmente, mas possui janela maxima de 2048 tokens, insuficiente para o objetivo de contexto longo deste laboratorio.

## Resultados do benchmark validado

Comando executado:

```powershell
python lab10_pipeline.py --target-tokens 4000 --new-tokens 50
```

| Etapa | Status | Tokens de entrada | Novos tokens | VRAM do modelo | Pico de VRAM | Tempo | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sem KV Cache | `skipped_safety` | 4000 | 50 | 436.29 MB | N/A | N/A | N/A |
| KV Cache + FlashAttention solicitado | `ok` | 4031 | 50 | 436.29 MB | 2596.16 MB | 8.53 s | 5.86 |

O FlashAttention-2 foi solicitado no carregamento otimizado, mas nao ficou ativo porque o pacote `flash-attn` nao estava instalado no ambiente Windows. O script capturou esse caso e executou a geracao otimizada com KV Cache usando a implementacao padrao de atencao do PyTorch/Transformers.

## Observacoes sobre seguranca de execucao

A tentativa de rodar milhares de tokens sem KV Cache causou OOM e chegou a travar o computador. Isso confirma o ponto central do laboratorio: o caminho ingenuo de Self-Attention em contexto longo e perigoso para uma GPU de 12 GB. Por isso, o script final evita repetir esse travamento por padrao e documenta a etapa como risco arquitetural, mantendo a execucao otimizada como benchmark valido.

## Parecer tecnico

A combinacao de QLoRA, KV Cache e FlashAttention ataca gargalos diferentes do Transformer. A quantizacao em 4 bits reduz o custo fixo de carregar os pesos do modelo na VRAM, permitindo que uma GPU como a RTX 3060 de 12 GB consiga manter o modelo residente em memoria com consumo inicial de aproximadamente 436 MB neste experimento. O KV Cache evita recomputar chaves e valores de todos os tokens anteriores a cada novo token gerado, o que reduz a repeticao de trabalho no decoder autoregressivo. O FlashAttention, quando disponivel, reorganiza o calculo da atencao para reduzir leituras e escritas na memoria global da GPU, evitando materializar intermediarios enormes. Mesmo sem o pacote `flash-attn` instalado neste ambiente, a comparacao operacional mostrou que o caminho sem cache e instavel para contexto longo, enquanto o caminho com KV Cache conseguiu gerar tokens com pico de aproximadamente 2.6 GB de VRAM.

Se o cliente exigisse 2 milhoes de tokens em vez de milhares, ate mesmo FlashAttention deixaria de ser uma solucao suficiente. Ele melhora a eficiencia da atencao, mas nao muda completamente o fato de que o Transformer precisa lidar com relacoes entre muitos tokens e manter um KV Cache que cresce com o comprimento do contexto. Em uma escala de milhoes de tokens, a industria precisaria recorrer a arquiteturas com complexidade de memoria mais favoravel, como State Space Models e modelos inspirados no Mamba, que processam sequencias por estados compactos e podem operar com memoria efetivamente constante em relacao ao comprimento da entrada. Nesse regime, a solucao deixa de ser apenas otimizar a atencao e passa a exigir uma mudanca arquitetural.
