"""Laboratorio 10: benchmark de inferencia com QLoRA, KV Cache e FlashAttention.

Este script foi escrito para rodar em GPU NVIDIA com PyTorch, Transformers,
bitsandbytes e, quando disponivel, flash-attn. Ele nao instala dependencias.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    input_tokens: int
    generated_tokens: int
    load_memory_mb: float
    peak_memory_mb: float
    elapsed_seconds: float
    tokens_per_second: float
    use_cache: bool
    flash_attention_requested: bool
    flash_attention_active: bool


def require_runtime() -> tuple[object, object, object]:
    missing: list[str] = []
    for module_name in ("torch", "transformers", "bitsandbytes", "accelerate"):
        try:
            __import__(module_name)
        except ImportError:
            missing.append(module_name)

    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            "Dependencias ausentes: "
            f"{joined}. O roteiro exige essas bibliotecas, mas o usuario pediu "
            "para nao instalar pip; instale/prepare o ambiente fora deste script "
            "e execute novamente."
        )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    return torch, (AutoModelForCausalLM, AutoTokenizer), BitsAndBytesConfig


def synthetic_medical_context(target_tokens: int) -> str:
    base_paragraphs = [
        (
            "Capitulo de cardiologia: paciente adulto com hipertensao arterial "
            "sistemica, dispneia aos esforcos e historico familiar de insuficiencia "
            "cardiaca. O protocolo recomenda anamnese dirigida, exame fisico, "
            "eletrocardiograma, estratificacao de risco e ajuste terapeutico gradual."
        ),
        (
            "Capitulo de endocrinologia: diabetes mellitus tipo 2 com controle "
            "glicemico inadequado, avaliacao de hemoglobina glicada, funcao renal, "
            "perfil lipidico e adesao medicamentosa. O plano clinico prioriza "
            "educacao alimentar, monitorizacao e prevencao de hipoglicemia."
        ),
        (
            "Capitulo de pneumologia: doenca pulmonar obstrutiva cronica com "
            "exacerbacoes recorrentes, necessidade de espirometria, vacinacao, "
            "cessacao de tabagismo e revisao tecnica do inalador. Sinais de alerta "
            "incluem cianose, rebaixamento de consciencia e fadiga ventilatoria."
        ),
        (
            "Capitulo de neurologia: cefaleia persistente associada a deficit focal "
            "exige triagem imediata para causas secundarias. A documentacao deve "
            "descrever inicio, intensidade, fatores precipitantes, exame neurologico "
            "e criterios para imagem de cranio."
        ),
        (
            "Capitulo de infectologia: sindrome febril prolongada demanda coleta de "
            "culturas antes de antibiotico quando clinicamente possivel, avaliacao de "
            "foco, sinais de sepse e reavaliacao diaria da resposta clinica."
        ),
    ]
    rough_token_ratio = 1.35
    words_needed = int(target_tokens / rough_token_ratio)
    words: list[str] = []

    while len(words) < words_needed:
        for paragraph in base_paragraphs:
            words.extend(paragraph.split())
            if len(words) >= words_needed:
                break

    return " ".join(words)


def memory_mb(torch: object) -> float:
    return float(torch.cuda.memory_allocated() / 1024**2)


def clear_cuda(torch: object) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_quantized_model(
    torch: object,
    model_classes: tuple[object, object],
    bits_config_class: object,
    model_name: str,
    request_flash_attention: bool,
) -> tuple[object, object, bool]:
    AutoModelForCausalLM, AutoTokenizer = model_classes
    quantization_config = bits_config_class(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token is None else tokenizer.pad_token

    common_kwargs = {
        "quantization_config": quantization_config,
        "device_map": "auto",
        "torch_dtype": torch.float16,
    }
    if request_flash_attention:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                attn_implementation="flash_attention_2",
                **common_kwargs,
            )
            return model, tokenizer, True
        except Exception as exc:
            print(
                "FlashAttention-2 nao ficou ativo; usando implementacao padrao. "
                f"Motivo: {exc}",
                file=sys.stderr,
            )

    model = AutoModelForCausalLM.from_pretrained(model_name, **common_kwargs)
    return model, tokenizer, False


def benchmark_generation(
    torch: object,
    model: object,
    tokenizer: object,
    name: str,
    context: str,
    new_tokens: int,
    use_cache: bool,
    load_memory_mb: float,
    flash_requested: bool,
    flash_active: bool,
) -> BenchmarkResult:
    prompt = (
        "Voce e um assistente medico corporativo. Gere um resumo clinico objetivo "
        "com base no contexto abaixo.\n\n"
        f"{context}\n\nResumo clinico:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    model.config.use_cache = use_cache
    clear_cuda(torch)

    start = time.perf_counter()
    with torch.inference_mode():
        _ = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=new_tokens,
            do_sample=False,
            use_cache=use_cache,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - start
    peak_mb = float(torch.cuda.max_memory_allocated() / 1024**2)

    return BenchmarkResult(
        name=name,
        input_tokens=int(input_ids.shape[-1]),
        generated_tokens=new_tokens,
        load_memory_mb=load_memory_mb,
        peak_memory_mb=peak_mb,
        elapsed_seconds=elapsed,
        tokens_per_second=new_tokens / elapsed if elapsed > 0 else 0.0,
        use_cache=use_cache,
        flash_attention_requested=flash_requested,
        flash_attention_active=flash_active,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--target-tokens", type=int, default=12_000)
    parser.add_argument("--new-tokens", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    args = parser.parse_args()

    torch, model_classes, bits_config_class = require_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nao esta disponivel. Este laboratorio deve rodar na RTX 3060.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Modelo: {args.model}")
    context = synthetic_medical_context(args.target_tokens)
    results: list[BenchmarkResult] = []

    clear_cuda(torch)
    model, tokenizer, flash_active = load_quantized_model(
        torch,
        model_classes,
        bits_config_class,
        args.model,
        request_flash_attention=False,
    )
    load_mb = memory_mb(torch)
    results.append(
        benchmark_generation(
            torch,
            model,
            tokenizer,
            "sem_kv_cache",
            context,
            args.new_tokens,
            use_cache=False,
            load_memory_mb=load_mb,
            flash_requested=False,
            flash_active=flash_active,
        )
    )
    del model
    clear_cuda(torch)

    model, tokenizer, flash_active = load_quantized_model(
        torch,
        model_classes,
        bits_config_class,
        args.model,
        request_flash_attention=True,
    )
    load_mb = memory_mb(torch)
    results.append(
        benchmark_generation(
            torch,
            model,
            tokenizer,
            "kv_cache_flashattention",
            context,
            args.new_tokens,
            use_cache=True,
            load_memory_mb=load_mb,
            flash_requested=True,
            flash_active=flash_active,
        )
    )

    payload = [asdict(result) for result in results]
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
