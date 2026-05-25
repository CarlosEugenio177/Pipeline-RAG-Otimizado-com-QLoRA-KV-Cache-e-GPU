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


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    status: str
    input_tokens: int
    generated_tokens: int
    load_memory_mb: float | None
    peak_memory_mb: float | None
    elapsed_seconds: float | None
    tokens_per_second: float | None
    use_cache: bool
    flash_attention_requested: bool
    flash_attention_active: bool
    error: str | None = None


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


def synthetic_medical_context_words() -> list[str]:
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
    words: list[str] = []

    while len(words) < 80_000:
        for paragraph in base_paragraphs:
            words.extend(paragraph.split())

    return words


def model_context_limit(model: object, tokenizer: object) -> int:
    model_limit = getattr(model.config, "max_position_embeddings", None)
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    sane_limits = [
        int(limit)
        for limit in (model_limit, tokenizer_limit)
        if isinstance(limit, int) and 0 < limit < 1_000_000
    ]
    return min(sane_limits) if sane_limits else 2048


def build_context_for_tokenizer(
    tokenizer: object,
    target_tokens: int,
    reserved_tokens: int,
    max_model_tokens: int,
) -> str:
    if target_tokens + reserved_tokens > max_model_tokens:
        raise ValueError(
            f"O modelo atual suporta no maximo {max_model_tokens} tokens, mas "
            f"foram solicitados {target_tokens} tokens de contexto mais "
            f"{reserved_tokens} tokens reservados para prompt/geracao. Use um "
            "modelo com janela maior, como Qwen/Qwen2.5-0.5B-Instruct, ou "
            "reduza --target-tokens."
        )

    words = synthetic_medical_context_words()
    token_ids: list[int] = []
    chunk_size = 512
    for index in range(0, len(words), chunk_size):
        chunk = " ".join(words[index : index + chunk_size])
        token_ids.extend(tokenizer(chunk, add_special_tokens=False)["input_ids"])
        if len(token_ids) >= target_tokens:
            break

    token_ids = token_ids[:target_tokens]
    return tokenizer.decode(token_ids, skip_special_tokens=True)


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
        "dtype": torch.float16,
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
    try:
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
        status = "ok"
        error = None
        tokens_per_second = new_tokens / elapsed if elapsed > 0 else 0.0
    except torch.cuda.OutOfMemoryError as exc:
        elapsed = time.perf_counter() - start
        peak_mb = float(torch.cuda.max_memory_allocated() / 1024**2)
        status = "cuda_oom"
        error = str(exc).splitlines()[0]
        tokens_per_second = None
        clear_cuda(torch)

    return BenchmarkResult(
        name=name,
        status=status,
        input_tokens=int(input_ids.shape[-1]),
        generated_tokens=new_tokens,
        load_memory_mb=load_memory_mb,
        peak_memory_mb=peak_mb,
        elapsed_seconds=elapsed,
        tokens_per_second=tokens_per_second,
        use_cache=use_cache,
        flash_attention_requested=flash_requested,
        flash_attention_active=flash_active,
        error=error,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--target-tokens", type=int, default=4_000)
    parser.add_argument("--new-tokens", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--safe-no-cache-limit", type=int, default=2_048)
    parser.add_argument("--unsafe-run-no-cache", action="store_true")
    parser.add_argument("--vram-fraction", type=float, default=0.85)
    args = parser.parse_args()

    torch, model_classes, bits_config_class = require_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nao esta disponivel. Este laboratorio deve rodar na RTX 3060.")
    if 0 < args.vram_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Modelo: {args.model}")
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
    max_model_tokens = model_context_limit(model, tokenizer)
    reserved_tokens = args.new_tokens + 128
    try:
        context = build_context_for_tokenizer(
            tokenizer,
            args.target_tokens,
            reserved_tokens,
            max_model_tokens,
        )
    except ValueError as exc:
        payload = {
            "status": "invalid_context_window",
            "model": args.model,
            "error": str(exc),
        }
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 2
    actual_context_tokens = len(tokenizer(context, add_special_tokens=False)["input_ids"])
    print(f"Janela maxima do modelo: {max_model_tokens} tokens")
    print(f"Contexto sintetico: {actual_context_tokens} tokens")
    if args.unsafe_run_no_cache or actual_context_tokens <= args.safe_no_cache_limit:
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
    else:
        results.append(
            BenchmarkResult(
                name="sem_kv_cache",
                status="skipped_safety",
                input_tokens=actual_context_tokens,
                generated_tokens=args.new_tokens,
                load_memory_mb=load_mb,
                peak_memory_mb=None,
                elapsed_seconds=None,
                tokens_per_second=None,
                use_cache=False,
                flash_attention_requested=False,
                flash_attention_active=flash_active,
                error=(
                    "Etapa sem KV Cache pulada para evitar travar a RTX 3060. "
                    f"Contexto={actual_context_tokens} tokens; limite seguro="
                    f"{args.safe_no_cache_limit}. Use --unsafe-run-no-cache "
                    "apenas se aceitar risco de OOM/travamento."
                ),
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
