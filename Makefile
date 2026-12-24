.PHONY: help build up down logs shell test lint pipeline clean-temp

help:
	@echo "build     - constroi a imagem do Airflow com as dependencias"
	@echo "up        - sobe a stack completa"
	@echo "down      - derruba a stack (preserva volumes e dados)"
	@echo "logs      - acompanha o log do scheduler"
	@echo "shell     - abre um shell dentro do scheduler"
	@echo "test      - roda a suite de testes"
	@echo "lint      - roda o ruff"
	@echo "pipeline  - executa o pipeline completo pela CLI, sem Airflow"

build:
	docker compose build

up:
	docker compose up airflow-init
	docker compose up -d
	@echo "Airflow em http://localhost:8080"

down:
	docker compose down

logs:
	docker compose logs -f airflow-scheduler

shell:
	docker compose exec airflow-scheduler bash

test:
	PYTHONPATH=src pytest tests -v

lint:
	ruff check src dags tests

pipeline:
	PYTHONPATH=src python -m finpulse.cli pipeline --date $(shell date +%Y-%m-%d)

# Remove apenas arquivos temporarios de spill do DuckDB.
# Nao toca em data/raw, data/processed nem no banco do DW.
clean-temp:
	rm -rf data/tmp/*
