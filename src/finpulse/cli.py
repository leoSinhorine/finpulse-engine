"""
Interface de linha de comando do FinPulse.

Serve para rodar qualquer etapa isolada, sem subir o Airflow. Isso importa em
dois momentos: no desenvolvimento, quando esperar o scheduler para testar uma
mudanca de uma linha e desperdicio, e no backfill, quando se quer reconstruir
meses de historico de uma vez.

Uso:
    python -m finpulse.cli generate --date 2026-09-10
    python -m finpulse.cli generate --start 2026-01-01 --end 2026-03-31 --rows 200000
    python -m finpulse.cli analytics
    python -m finpulse.cli quality
    python -m finpulse.cli fraud
    python -m finpulse.cli load
    python -m finpulse.cli pipeline --date 2026-09-10
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime

from finpulse.config import get_settings
from finpulse.runtime import get_logger, setup_logging

log = get_logger("cli")


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Data invalida '{value}'. Formato esperado: YYYY-MM-DD"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finpulse",
        description="FinPulse Engine v2 - pipeline de deteccao de fraude",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nivel de log (padrao: INFO)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Gera a camada Bronze")
    gen.add_argument("--date", type=_parse_date, help="Data unica a gerar")
    gen.add_argument("--start", type=_parse_date, help="Inicio do intervalo (backfill)")
    gen.add_argument("--end", type=_parse_date, help="Fim do intervalo (backfill)")
    gen.add_argument("--rows", type=int, help="Linhas por dia (sobrescreve GEN_ROWS_PER_DAY)")
    gen.add_argument(
        "--dry-run",
        action="store_true",
        help="Mostra o que seria escrito ou removido, sem alterar nada em disco",
    )

    sub.add_parser("analytics", help="Materializa as tabelas Gold")
    sub.add_parser("quality", help="Executa o portao de qualidade")
    sub.add_parser("fraud", help="Treina o modelo e pontua as transacoes")
    sub.add_parser("load", help="Carrega as tabelas Gold no Data Warehouse")
    sub.add_parser("config", help="Mostra a configuracao efetiva")

    full = sub.add_parser("pipeline", help="Executa o pipeline completo em sequencia")
    full.add_argument("--date", type=_parse_date, default=date.today())

    return parser


def _cmd_generate(args) -> dict | list[dict]:
    from finpulse.generator import generate_day, generate_range

    if args.start and args.end:
        return generate_range(
            args.start, args.end, rows_per_day=args.rows, dry_run=args.dry_run
        )
    target = args.date or date.today()
    return generate_day(target, total_records=args.rows, dry_run=args.dry_run)


def _cmd_pipeline(args) -> dict:
    from finpulse.analytics import run_analytics
    from finpulse.database import load_to_warehouse
    from finpulse.fraud_model import run_fraud_detection
    from finpulse.generator import generate_day
    from finpulse.quality import run_quality_checks, validate_fato_score

    log.info("Executando pipeline completo para %s", args.date)
    resultado = {"generate": generate_day(args.date)}
    resultado["analytics"] = run_analytics()
    resultado["quality"] = run_quality_checks()
    resultado["fraud"] = run_fraud_detection()
    resultado["score_rows"] = validate_fato_score()
    resultado["load"] = load_to_warehouse()
    return resultado


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    handlers = {
        "generate": lambda: _cmd_generate(args),
        "analytics": lambda: __import__(
            "finpulse.analytics", fromlist=["run_analytics"]
        ).run_analytics(),
        "quality": lambda: __import__(
            "finpulse.quality", fromlist=["run_quality_checks"]
        ).run_quality_checks(),
        "fraud": lambda: __import__(
            "finpulse.fraud_model", fromlist=["run_fraud_detection"]
        ).run_fraud_detection(),
        "load": lambda: __import__(
            "finpulse.database", fromlist=["load_to_warehouse"]
        ).load_to_warehouse(),
        "config": lambda: {
            key: str(value) for key, value in get_settings().__dict__.items()
        },
        "pipeline": lambda: _cmd_pipeline(args),
    }

    try:
        resultado = handlers[args.command]()
    except Exception:
        log.exception("Falha na execucao de '%s'", args.command)
        return 1

    print(json.dumps(resultado, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
