# T04 · Replicação arquitetural preparada

O manifesto declarativo lista 12 configurações × dez seeds × quatro
folds para cada arquitetura LSTM, CNN1D e MLP. Total de 360 execuções
e 1.440 combinações execução/fold planejadas. O GRU histórico é a
referência fixa. O plano herda snapshot, população comum, janela com
máscara, política prior_session, perda original (média de CE ponderada
por classe dentro das tarefas), seleção pela CE do alvo, AdamW, FP32,
extensão pareada 20→40 e refit. Cada comparação IL/MTL pareia inicialização
e lotes na mesma arquitetura. Pesos de encoders diferentes não são
pareáveis. Os inputs e anchors são pareáveis entre arquiteturas.

| Encoder com hidden 32 | Parâmetros IL | MAC por janela, aproximação |
| --- | ---: | ---: |
| GRU | 5.442 | 311.104 |
| LSTM | 7.234 | 414.784 |
| CNN1D | 2.210 | 126.784 |
| MLP | 42.338 | 42.304 |

![Capacidade e operações aproximadas](capacity.png)

A aproximação conta multiplicações com acumulação da passagem
direta em 60 passos e 21 features mais máscara, sem ativações, pooling,
movimentação de dados ou passos de gradiente. FLOPs aproximadas de
multiplicações e somas são duas vezes MACs. O CNN local aplica kernel
3 e pooling médio. O MLP achata as posições do relógio. LSTM e GRU
usam o estado no último passo. Hidden igual não iguala capacidade,
viés estrutural ou custo de GPU. Relatar por braço épocas, passos,
parâmetros, tempo e VRAM quando houver execução autorizada.

O piloto em CPU usou quatro folds artificiais e dois braços (B5 IL e
B5 com B10/B15) por arquitetura. Houve uma época de probe e final
pareado até duas, além de controles ininterruptos até duas. As 24
combinações arquitetura/braço/fold passaram. As probabilidades
retomadas coincidiram exatamente com as ininterruptas, e as assinaturas
do encoder/cabeça-alvo, fit e refit coincidiram entre IL/MTL.
Checkpoint pela CE de B5 e refit à época selecionada foram verificados.
A validação levou 13,3 s de parede e mostra compatibilidade, não
desempenho real nem paralelismo ótimo. Fonte exata do piloto SHA-256
aa861c65495a7c361fbaaf621f7ec84fa66933b0e1b6d75c1ef220ba1c7f3c2d.

A campanha real aguarda autorização. Antes de iniciá-la, parametrizar
a orquestração T01 por arquitetura e validar integridade, heads,
partições e capacidade de retomar no hardware autorizado. O consolidador
T01 contém verificações de GRU, portanto não deve ser usado sem esse
ajuste. Não escolher arquitetura retrospectivamente pelo sinal.

```sh
PYTHONPATH=src:. python scripts/run_dame_t04.py --plan > /tmp/t04-plan.json
PYTHONPATH=src:. python scripts/run_dame_t04.py results/dame-m03-t04-reproduction
```
