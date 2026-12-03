# Artefatos e relatório dos benchmarks prequential

## Publicação

O executor local e o worker AWS publicam o mesmo esquema `prequential-v1` pelo contrato de objetos do repositório. Na AWS, cada objeto é gravado condicionalmente no S3. A seleção da tentativa é independente do espelhamento opcional de métricas no MLflow.

O prefixo científico é `campaigns/<plan_id>/prequential-v1/`. A identidade da campanha científica pode diferir da identidade operacional usada pelo Step Functions. Siga os vínculos dos manifestos para obter os identificadores corretos.

| Caminho relativo ao prefixo | Conteúdo |
| --- | --- |
| `plan.json` | Configuração efetiva, seeds, geometria, metadados de fonte, lançamento e unidades planejadas. |
| `runs/<unit_id>/attempts/<attempt>/tables/<table>/<artifact_sha256>/part-*.parquet` | Tabelas comprimidas com Zstd. Cada parte tem até 262.144 linhas, gravadas em grupos de 32.768 linhas. |
| `models/<sha256>.bin` | Snapshot científico congelado. O receipt mantém o vínculo entre cada versão lógica e o objeto. Estados de bytes idênticos podem compartilhar o objeto. |
| `runs/<unit_id>/attempts/<attempt>/receipt.json` | Linhagem do plano e da unidade, execução, cobertura, snapshots e inventário completo de partes. O inventário registra URI, tamanho, SHA-256, versão do objeto quando fornecida pelo backend e contagem de linhas. |
| `runs/<unit_id>/final.json` | Tentativa selecionada, hash científico e cobertura verificada. Uma segunda tentativa pode reutilizar esse vínculo quando seus hashes científicos coincidem. |
| `final.json` | Fechamento da campanha, com seleção válida para todas as unidades. |
| `partials/<sha256>.json` | Cobertura em um ponto do procedimento de consolidação, com unidades ausentes e inválidas. A recuperação posterior pode produzir outro manifesto com cobertura maior. |

O worker verifica geometria, sequência factual, alinhamento de probabilidade, cobertura dos pares de replay e a presença de contagens para toda a matriz e todo o vocabulário. O receipt só se torna visível após essas verificações. Uma interrupção antes do receipt pode deixar objetos disponíveis. A tentativa seguinte grava versões de conteúdo distintas quando as partes mudam. O relatório e o catálogo selecionam somente as partes do receipt, inclusive quando duas publicações compartilham a mesma tentativa.

A consolidação confere linhagem, tamanho, checksum e versão informados pelo armazenamento para cada parte e snapshot selecionados. O gerador do relatório baixa os objetos usados pelas figuras e confere o SHA-256 do corpo, o esquema e o número de linhas. O checkpoint técnico da execução mantém o estado necessário para retomar a unidade. Ele tem ciclo de vida próprio. A leitura dos relatórios usa apenas JSON e Parquet. A recuperação dos estados serializados é feita pelo próprio runtime da release que os produziu.

## Tabelas

As colunas comuns são `campaign_id`, `run_id`, `dataset`, `revision`, `protocol`, `model`, `policy` e `seed`. O metadata Parquet contém a versão do esquema e o nome da tabela. Campos suplementares ficam no objeto JSON em `payload_json`. As probabilidades são uma lista de `double` com uma posição por classe canônica, na ordem de `config.dataset.classes` no plano. As posições da lista usam rótulos internos de 0 a K−1.

| Tabela | Unidade de cada linha | Colunas principais |
| --- | --- | --- |
| `batches` | Lote de decisão | `batch`, `start` inclusivo, `end` exclusivo e `support`. |
| `versions` | Versão lógica | `version`, emissão `emitted_at`, primeira vigência `first_active`, `last_training` e `kind`. A ausência de vigência é esperada para candidatos não promovidos e snapshots finais. |
| `factual` | Evento da coorte factual | `sequence`, `event_id`, lote, versão servida, número de updates da versão online, liberação do rótulo, predição, rótulo e probabilidades. |
| `metrics` | Factual agregado, lote factual ou janela suplementar | `cohort`, `batch`, suporte, quantidade de erros e métricas. `cohort=factual` e lote nulo selecionam a métrica agregada. |
| `replay` | Par versão × lote estritamente futuro | `version`, `batch`, `cohort=replay`, métricas, suporte e idade. |
| `replay_probabilities` | Evento pontuado por versão congelada | `version`, `batch`, `sequence`, `event_id`, `label` e probabilidades. Publicado quando o perfil habilita a persistência de escores por evento no replay. |
| `confusions` | Rótulo × predição por coorte/lote/versão | `label`, `prediction`, `count` e `normalized`. Cada célula de qualidade tem K² linhas, inclusive classes ausentes. |
| `per_class` | Classe por coorte/lote/versão | `label`, `support`, precisão, revocação, F1, AP e ROC-AUC. |
| `alarms` | Alarme ou aviso de um detector | `alarm`, detector, papel, tipo, lote observado e de decisão, sequência, liberação, versão servida, ação, motivo, cutoff, vigência e versão promovida. O payload guarda a configuração do detector e as evidências da decisão. |
| `decisions` | Decisão no fechamento de um lote | `batch`, `cutoff`, `action`, `reason`, `promoted_version`, `effective_from`, parâmetros e evidências da política onde aplicáveis. |
| `resources` | Contador ou duração | `metric`, `value`, `unit`. Fit inicial, candidatos, updates, monitoramento e replay podem ter custos distintos. |
| `costs` | Preço relativo × cenário | `alpha`, `alpha_scope`, `scenario`, `cost`, contagens, pesos e convenções no payload. |
| `retention` | Versão × coorte reservada | `version`, `cohort`, suporte e métricas. |
| `continual` | Métrica de aprendizado contínuo × checkpoint, quando aplicável | `metric`, `value`, `reason`, `cohort`, checkpoint, fórmula e orientação. |

## Qualidade e cobertura

Acurácia divide a diagonal da matriz de confusão pelo suporte. Para uma classe, precisão divide verdadeiros positivos pelas predições positivas, revocação divide verdadeiros positivos pelo suporte da classe e F1 usa o harmônico das duas taxas. Denominador zero produz 0 em precisão, revocação e F1. A confusão normalizada divide cada linha pelo suporte da classe e fica nula onde o suporte é zero. Prevalece o primeiro índice canônico em empates de probabilidade.

Macro-F1, macro-precisão e macro-revocação ponderam igualmente as K classes. O agregado factual usa as contagens da coorte inteira. O campo `mean_batch_macro_f1` usa a média temporal dos valores calculados por lote. Balanced accuracy é a média da revocação das classes com suporte positivo. Calcula-se a log loss como média de `-log(max(p_verdadeiro, 1e-15))` em nats. O Brier multiclasse usa a média por evento da soma, sobre as K classes, do quadrado da diferença entre probabilidade e indicador do rótulo real.

AP e ROC-AUC usam um contra todos para cada classe com positivos e negativos na célula. A média inclui somente as classes elegíveis e fica nula se nenhuma for elegível. As colunas `average_precision_classes` e `roc_auc_classes` guardam as respectivas contagens no payload. As métricas em uma coorte sem suporte ficam nulas. Para reconstituir AP e ROC-AUC a partir de scores, use `factual` para a trajetória e `replay_probabilities` para os perfis que preservam probabilidades de replay. Os demais perfis publicam os resultados AP e ROC-AUC calculados no worker e as contagens, e a reavaliação por evento requer as fontes e os snapshots.

O catálogo de versões permite enumerar todos os pares com `emitted_at < start`. Inclua a versão inicial conforme o relógio. Em um conjunto de B snapshots apenas das fronteiras finais de lotes, a cardinalidade é B(B−1)/2. Um snapshot emitido após o último lote permanece no catálogo com zero pares futuros. A idade usada na figura é `start - emitted_at - 1` em eventos. O gráfico de idade usa média de acurácia ponderada pelo suporte dos pares e exporta contagem de pares e suporte. O heatmap agrega células por blocos ponderados pelo suporte quando o número de lotes ou de versões ultrapassa 280. O CSV de replay preserva todos os pares originais.

Onde há mudanças abruptas anotadas e uma tolerância versionada, `dados/deteccao.json` pareia cada mudança com o primeiro alarme no intervalo `[mudança, min(mudança+tolerância, próxima_mudança))`. Relata separadamente o seguimento incompleto no começo e no fim da avaliação. Avisos não entram no pareamento. Em outros fluxos, o relatório apresenta a cronologia de alarmes e ações.

### Retenção e aprendizado contínuo

Para aprendizado contínuo, R[k,j] é a acurácia em uma coorte independente da tarefa j ao fim do checkpoint k. O comparador `joint[k]` usa o treinamento conjunto elegível até k e a mesma coorte k. A base `initial[j]` é medida na coorte j antes das tarefas.

| Métrica | Fórmula | Direção |
| --- | --- | --- |
| AA | Média de R[k,j] para j ≤ k | Maior |
| AIA | Média de AA ao longo dos checkpoints até k | Maior |
| FM | Média, para j < k, da maior acurácia anterior após aprender j menos R[k,j] | Menor |
| BWT | Média de R[k,j] − R[j,j] para j < k | Maior |
| IM | joint[k] − R[k,k] | Menor |
| FWT | Média de R[j−1,j] − initial[j] para 1 ≤ j ≤ k | Maior |

Os valores estão em fração de acurácia. Células necessárias, comparadores ou coortes ausentes geram valor nulo e motivo em `continual`. O relatório de retenção usa as avaliações em `retention`. Os fluxos desta entrega podem ter coortes reservadas de retenção e ainda carecer dos checkpoints por tarefa e dos comparadores exigidos para AA, AIA, FM, BWT, IM e FWT.

## Regeneração do relatório

Use uma URI de manifesto de campanha imutável retornada pela consolidação. O comando também aceita a URI local `file://` emitida pelo executor. Para chave relativa ao armazenamento local, informe `--state`.

```bash
uv run --frozen continual-bench prequential report \
  's3://BUCKET/campaigns/PLAN_ID/prequential-v1/final.json' \
  --output-dir state/prequential-report
```

O diretório contém figuras PNG, PDF e SVG, tabelas CSV, `dados/deteccao.json` e um recibo de cobertura em `relatorio.json`. Em `dados/diferencas-pareadas.csv`, cada delta usa a mesma revisão, protocolo, modelo e seed do braço congelado. A média e o desvio padrão amostral são descritivos. `dados/trajetorias-distintas.csv` conta assinaturas de predições factuais e decisões por modelo, política e preço. Os tempos e contadores operacionais são publicados separadamente da trajetória científica.

`comparacoes/<modelo>/dados/pontos-custo.csv` registra os cenários primário, ponderado por evento e com peso opcional de fine-tuning. O cenário primário soma a taxa de erro de cada lote e cobra α por retreino completo. Um lote final parcial tem o mesmo peso de um lote cheio. O cenário ponderado por evento usa o número de lotes vezes a taxa global de erro. `alpha_scope` distingue grade, preço operacional e sensibilidade. A AUC trapezoidal bruta agrega apenas os pontos da grade de cada cenário, política e seed. O domínio e a cobertura estão em `dados/auc-custo.csv`. A grade de um único ponto é marcada como degenerada. Comparações pareadas de AUC exigem o domínio completo e mais de um ponto. α representa `c/(eN)` e é adimensional. Durações e estimativas de infraestrutura em USD têm unidades em `resources`.

O catálogo existente em CloudFormation recebe as tabelas `prequential_factual_v1`, `prequential_replay_v1`, `prequential_replay_probabilities_v1`, `prequential_per_class_v1` e `prequential_alarms_v1`. A projeção das partições usa `campaign_id`, `run_id`, `attempt_key` e `artifact_sha256`. Extraia as chaves da unidade final e o hash próprio de cada tabela do receipt antes de consultar. Use as consultas do repositório e o WorkGroup existente após aplicar a revisão da infraestrutura. A validação local do template cobre sintaxe e invariantes do catálogo. A consulta no ambiente remoto depende do deploy. [Consultas Athena](../../infra/athena/prequential_replay.sql) · [Template do catálogo](../../infra/cloudformation/modules/analytics.yaml)
