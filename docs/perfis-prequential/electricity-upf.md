# Electricity UPF

O perfil compara políticas para prever alta ou queda de preço em New South Wales. Usa o ARFF OpenML 151 em ordem de publicação, com seis atributos numéricos após excluir data e dia da semana. Cada evento representa meia hora. [YAML do perfil](../../configs/campaigns/prequential/electricity-upf.yaml) · [Fonte e projeção](../protocolo-prequential/03-Fontes-e-Protocolos.md#airlines-e-electricity)

## Protocolo e origem dos valores

| Parâmetro | Valor | Motivo |
| --- | --- | --- |
| `batch_size`, `initial_size`, `evaluation_end` | `2000`, `14000`, `30000` | A Tabela 4 de Regol et al. define sete lotes iniciais, oito de avaliação e 2.000 eventos por lote. A campanha escolhe o primeiro trecho cronológico de 30.000 eventos, comum a todas as seeds. |
| `report_window` | `2000` | Faz a granularidade do relatório coincidir com o lote de decisão. O passo efetivo também é de 2.000 eventos. |
| `label_delay`, `train_fraction` | `0`, `0.8` | Simula disponibilidade imediata após a previsão. O prefixo de 1.600 eventos por lote é elegível para ajuste. A proporção de 80% é local. |
| `report_test_suffix` | `true` | Reporta também os 400 eventos do sufixo por lote. O sufixo entra na avaliação factual e na observação dos monitores. |
| `paper_alpha_max`, `paper_trials` | `1.0`, `10` | Metadados da publicação. O custo operacional e os preços da execução são definidos separadamente e a campanha usa três seeds. |

As fronteiras mantêm a ordem entre previsão, liberação do rótulo e promoção do modelo para o lote seguinte. [Regol et al., Tabela 4](https://arxiv.org/html/2505.14903v1#A1.SS6)

## Modelo, políticas e referências

- XGBoost usa `binary:logistic`, taxa `0.3`, profundidade `6`, peso mínimo `1`, amostragem `1.0/1.0` e `100/10` rodadas. O artigo fundamenta a escolha da família. A configuração numérica segue o benchmark local e mantém o estimador comparável ao Airlines. [Parâmetros do modelo](README.md#xgboost-e-random-forest-por-lote)
- O perfil compara frozen, retreinos e fine-tunings periódicos, gatilhos ADWIN/DDM, UPF, três variantes de CARA e Oracle. Os periódicos partem do lote zero, com período de dois lotes e janela recente de um. [Políticas e compatibilidade](../protocolo-prequential/01-Visao-Geral-e-Contratos.md#políticas-e-compatibilidade)
- `calibration_batches=7` usa os sete lotes do prefixo para a calibração inicial de CARA e para as observações iniciais de desempenho do UPF. `kernel_gamma=20.0` preserva a largura do RBF usada para Electricity na implementação anterior do CARA, sobre atributos normalizados. Esse parâmetro controla a rapidez com que o peso cai com a distância. [Replicação anterior](../../src/continual_bench/evaluation/cara_replication.py) · [Cálculo de staleness](../../src/continual_bench/prequential/references.py)
- `sensitivity_alphas=[0.1, 0.9]` recupera os cenários publicados de preço baixo e alto para Electricity. Eles complementam a grade retrospectiva e o ponto operacional local `0.3`. UPF usa quantil `0.95`, 100 simulações e até oito lotes futuros. [Regol et al., Tabela 2](https://arxiv.org/html/2505.14903v1#S5.T2) · [Parâmetros das referências e do custo](README.md#políticas-por-lote-e-preço-do-retreinamento)
- ADWIN e DDM, seeds e perfil Fargate seguem a configuração comum. [Detectores](README.md#detectores-externos) · [Recursos e publicação](README.md#recursos-seeds-e-publicação)

## Retenção e aprendizado contínuo

O segundo, o quinto e o oitavo lotes fornecem os estados inicial, intermediário e final da matriz de acurácia. As sondas usam trechos imediatamente posteriores ao fim factual.

| Sonda | Intervalo | Lote zero-based | Fim exclusivo do lote |
| --- | --- | ---: | ---: |
| `temporal_probe_1` | `[30000, 31000)` | 1 | 18000 |
| `temporal_probe_2` | `[31000, 32000)` | 4 | 24000 |
| `temporal_probe_3` | `[32000, 33000)` | 7 | 30000 |

Os comparadores inicial e conjunto seguem o contrato comum. [Sondas e comparadores](README.md#sondas-e-comparadores-de-aprendizado-contínuo)
