# E00 · Viabilidade técnica, estatística e científica

**Base D02:** `c422f1836fc7c4fd43f85d35835eb6b4421f7f3c`.
**Escopo:** documentação pública sem observações, gerador em testes
unitários e poder sobre diferenças de perda artificiais. B0 continua
`NOT_EVALUATED`. Aprovação dos orientadores pendente.

| Frente | Resultado E00 | Evidência que falta |
|---|---|---|
| Dados externos | Catálogos e termos verificados; três chaves EXR confirmadas sem observações. Tetos de calendário de 1.014 dias no BCE e 722 no UCI sob regras ilustrativas de fronteira. | Elegibilidade realizada, versões e horários point-in-time, exposição, direitos do pacote e custódia independente. |
| Preparação sintética | Gerador com estados latentes separados das entradas do gate, três partições com maturação, intervenções pareadas e testes. | Aprovação do desenho, registro de fatores e autorização para a matriz. |
| Controles | Identidade do Brier, projeção ótima e ganho ideal de sinal binário verificados analiticamente e por testes. Controle futuro de softmax constante especificado com a penalização exata da C03. | A execução futura deverá comparar o softmax constante regularizado com a inclusão de inclinações e manter separada a referência simplex C01. |
| Estatística | Em diferenças artificiais, cobertura conjunta de 88,1% na referência IID para o bloco principal de 10 dias. Com dependência forte, poder de equivalência caiu para 3,7% a 189 dias brutos por estrato. | Validar uma rotina com cobertura adequada e tamanho efetivo plausível em calendários autorizados. Manter a margem e o cenário D02 como propostas. |
| Ciência | As intervenções de observabilidade preservam rótulos, probabilidades alvo e oráculos por construção. Um regime oculto persistente é diferente de um regime oculto independente. | A matriz completa, validade externa e aprendizado efetivo do gate continuam por avaliar. Nenhuma novidade teórica é reclamada. |

O protocolo congelou seis perfis artificiais e definiu os comprimentos
antes da execução. Duas execuções reproduziram byte a byte as tabelas
e o manifesto no mesmo ambiente. Da raiz do repositório, com as
dependências instaladas, a simulação pode ser repetida em destino novo:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=src \
  python scripts/simulate_e00_power.py \
  --config reports/dame-e00-experimental-feasibility/power_config.json \
  --output results/e00-artificial-power-reproduction
```

A suíte local aprovou 210 testes, incluindo 12 novos. O Ruff passou no escopo ativo.
Os testes usam apenas fixtures sintéticas de pequeno porte e funções
analíticas. A01–D02 permanecem preservadas. Nenhum dado de maio/junho
do WIN nem observação, rótulo ou métrica dos recortes externos reservados
foi aberto. Nenhum especialista foi retreinado. Nenhum merge foi feito.

[Dados](DATASET_ELIGIBILITY.md) · [Gerador](SYNTHETIC_GENERATOR_SPEC.md) ·
[Controles analíticos](ANALYTICAL_CONTROLS.md) · [Poder](POWER_ANALYSIS.md) ·
[Orçamento](COMPUTATIONAL_BUDGET.md) · [Decisão](GO_NO_GO.md)
