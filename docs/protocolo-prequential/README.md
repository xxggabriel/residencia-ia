# Protocolo Prequential — Especificação, Execução e Contratos

Este diretório reúne a documentação técnica de especificação, metodologia, fontes de dados, hiperparâmetros, execução e contratos de artefatos dos benchmarks *prequential* do repositório.

> Para os resultados experimentais consolidados da campanha AWS (`1.185 / 1.212` trajetórias, `11` capítulos e `116` figuras), consulte [docs/relatorios/](../relatorios/README.md) e o pacote oficial [`dados-benchmarks`](https://drive.google.com/drive/folders/1bNr0MU07kWyhhZgjQ0mxtCxi30ku7BVM).

## Índice dos Documentos

| # | Documento | Escopo |
| :---: | --- | --- |
| **01** | [Visão Geral e Contratos](01-Visao-Geral-e-Contratos.md) | Relógio de eventos, coortes (*factual*, *replay*, *retenção*), compatibilidade de políticas, detectores ADWIN/DDM e fórmulas de métricas. |
| **02** | [Metodologia Experimental](02-Metodologia-Experimental.md) | Formulação científica completa, geometria dos 4 datasets, estimadores, políticas (`UPF`, `CARA`, `Oracle`), modelo $C_\alpha$ e referências bibliográficas. |
| **03** | [Fontes e Protocolos](03-Fontes-e-Protocolos.md) | Revisões fixadas (`Airlines`, `Electricity`, `INSECTS`), esquemas de atributos/classes, `label_delay`, sondas de retenção e admissão de dados. |
| **04** | [Hiperparâmetros e Ajuste](04-Hiperparametros-e-Ajuste.md) | Protocolo de ajuste em dois estágios nos notebooks de deriva, resultados de *regret* e tabela de decisão por campanha. |
| **05** | [Execução Local e AWS](05-Execucao-Local-e-AWS.md) | Comandos `continual-bench` e `make` para execução local, geração de notebooks e submissão/retomada de campanhas na AWS (Step Functions + Batch Fargate). |
| **06** | [Artefatos, Tabelas e Métricas](06-Artefatos-Tabelas-e-Metricas.md) | Esquema `prequential-v1` no S3, tabelas Parquet, manifestos `receipt.json`/`final.json`, regeneração de relatórios e catálogo Athena. |
