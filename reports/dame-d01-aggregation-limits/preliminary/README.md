# Registro preliminar da D01

Os seis documentos desta pasta preservam byte a byte o estado preliminar
publicado no commit 58a09af7b6f707d95738056811efe43a0ebd996c e o
protocolo congelado em 266ee7006a8961badde3888a72a1c379434837c7.
Menções a trabalho pendente descrevem o estado daquele registro.

A análise em `analysis/` executa a sensibilidade principal daquele
protocolo. O replay do procedimento original C03 reproduziu exatamente os
600 contrastes e intervalos, com erro numérico máximo zero nas colunas
verificadas. Em seguida, os blocos de 1, 2 e 5 pregões sem circularidade
usaram a família de 600 estimativas e o quantil superior pré-especificado.
A saída preserva os ICs originais C03 e distingue a família circular D01
de 112 estimativas. O relatório final integra ambas as análises.

A janela, as estimativas originais, os intervalos pré-existentes e as
previsões selecionadas permaneceram congelados.
[Relatório final](../REPORT.md) · [Manifesto da análise complementar](analysis/preliminary_manifest.json)
