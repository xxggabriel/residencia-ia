# Airlines UPF

O perfil compara políticas de atualização para prever atraso de voo na ordem publicada do CSV numérico Scikit-Multiflow. A classe canônica é `Delay=0/1`. Os sete atributos são os da fonte fixada, com seus códigos numéricos originais. [YAML do perfil](../../configs/campaigns/prequential/airlines-upf.yaml) · [Fonte e projeção](../protocolo-prequential/03-Fontes-e-Protocolos.md#airlines-e-electricity)

## Protocolo e origem dos valores

| Parâmetro | Valor | Motivo |
| --- | --- | --- |
| `batch_size`, `initial_size`, `evaluation_end` | `3000`, `21000`, `45000` | A Tabela 4 de Regol et al. define lotes de 3.000 com sete na fase inicial e oito na avaliação. O executor aplica essa geometria ao primeiro trecho cronológico, uma escolha local que dá a todas as seeds o mesmo recorte. |
| `report_window` | `3000` | Alinha a janela de qualidade à fronteira de decisão, com passo efetivo de 3.000 eventos. |
| `label_delay`, `train_fraction` | `0`, `0.8` | Simula rótulo disponível logo após a previsão. A escolha local dos primeiros 80% limita a 2.400 as linhas elegíveis a treino por lote completo. |
| `report_test_suffix` | `true` | Publica a qualidade dos 600 eventos restantes de cada lote, além da qualidade no lote inteiro. Essas linhas pertencem à trajetória factual e são observadas pelos detectores. |
| `paper_alpha_max`, `paper_trials` | `0.7`, `10` | Registram o teto e o número de repetições do artigo. São metadados de comparação. A campanha local tem grade retrospectiva própria e três seeds. |

A previsão de um lote usa o estado servido no início desse lote. Uma promoção passa a valer no lote seguinte. [Regol et al., Tabela 4 e seção 5](https://arxiv.org/html/2505.14903v1#A1.SS6)

## Modelo, políticas e referências

- XGBoost usa `binary:logistic`, taxa `0.3`, profundidade `6`, peso mínimo de nó `1`, amostragem `1.0/1.0` e `100/10` rodadas de ajuste/continuação. A família vem do artigo e os valores numéricos são escolhas locais ou herdadas do benchmark. [Parâmetros do modelo](README.md#xgboost-e-random-forest-por-lote)
- Os braços incluem frozen, retreino e fine-tuning periódicos com dados recentes ou históricos, gatilhos ADWIN/DDM, UPF, CARA-T/CT/P e Oracle. A janela de atualização recente tem um lote e a cadência periódica é de dois lotes. [Gatilhos e opções de treino](../protocolo-prequential/01-Visao-Geral-e-Contratos.md#políticas-e-compatibilidade)
- `references.calibration_batches=7` aproveita os sete blocos iniciais. CARA calibra limiares e período no prefixo. UPF usa os pares válidos de desempenho do prefixo e as observações factuais liberadas. O gamma do kernel CARA é calculado da dispersão do prefixo pela regra padrão, que ajusta a escala às features numéricas do CSV. [Implementação das referências](../../src/continual_bench/prequential/references.py)
- O ponto `operational_alpha=0.3` é local. UPF compara o quantil `0.95` usando 100 simulações por decisão e horizonte máximo de oito lotes. A grade pode selecionar preços diferentes do teto publicado. [Parâmetros de custo, CARA e UPF](README.md#políticas-por-lote-e-preço-do-retreinamento)
- ADWIN e DDM, seeds e perfil Fargate seguem a configuração comum. [Detectores](README.md#detectores-externos) · [Recursos e publicação](README.md#recursos-seeds-e-publicação)

## Retenção e aprendizado contínuo

As três sondas começam imediatamente depois da avaliação factual. Os checkpoints correspondem ao segundo, quinto e oitavo lotes, para observar estados iniciais, intermediários e finais no mesmo conjunto de sondas.

| Sonda | Intervalo | Lote zero-based | Fim exclusivo do lote |
| --- | --- | ---: | ---: |
| `temporal_probe_1` | `[45000, 46000)` | 1 | 27000 |
| `temporal_probe_2` | `[46000, 47000)` | 4 | 36000 |
| `temporal_probe_3` | `[47000, 48000)` | 7 | 45000 |

Os comparadores inicial e conjunto seguem o contrato comum. [Sondas e comparadores](README.md#sondas-e-comparadores-de-aprendizado-contínuo)
