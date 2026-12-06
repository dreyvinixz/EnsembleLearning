# Planejamento estatístico E00 · diferenças de perda artificiais

## Margem e método

A margem absoluta **0,001 Brier** permanece como proposta da D02,
cerca de 0,6% do Brier de desenvolvimento citado lá. Justificá-la com os
orientadores em termos de relevância probabilística no domínio alvo
antes de registrar. As simulações não calibram uma diferença observada
em WIN, BCE ou UCI, nem incorporam custos econômicos. Não houve
seleção de tamanho ou método a partir de dados reservados.

O [config congelado](power_config.json) especifica seis perfis de
diferenças de perda (σ entre 0,003 e 0,010 e ρ AR(1) entre 0 e 0,60),
dois estratos com pesos iguais, cada qual com três janelas independentes
equilibradas por construção, e 189, 378, 756 ou 1.512 dias brutos
por estrato. Um perfil combina σ distintos, dependência distinta
e deslocamentos de média entre estratos e janelas. As inovações
uniformes centradas são acopladas para correlação 0,60 entre os dois
contrastes. As séries são limitadas e o gerador verifica suporte em
[−1,1] após o deslocamento. Não há probabilidades de modelos,
rótulos ou execução do gerador de especialistas na simulação de poder.

Para cada condição, 512 repetições externas e 1.499 draws bootstrap
internos, com seed 2037. Bootstrap básico bilateral com blocos móveis
não circulares de 5, 10 ou 20 dias, estratificado por janela, mesma
reamostragem pareada para os dois contrastes e correção Bonferroni.
Cada intervalo é de 97,5% e a família nominal é de 95%. Os 1.499 draws
aproximam a versão de 10.000 da D02. Deslocamentos verdadeiros testados
em ambos os contrastes: −0,002 (superioridade material), 0
(equivalência) e −0,001 (fronteira). Classificar em conjunto apenas se
os dois intervalos cumprirem o critério. Reportar separadamente
cobertura conjunta, poder, deterioração material conjunta e inconclusão.
A resolução Monte Carlo externa é 1/512, com erro-padrão binomial
máximo de 2,2 pontos percentuais. Não interpretar diferenças de
poucos pontos como um ranking de blocos.

## Resultado para 189 dias brutos por estrato e blocos de dez dias

| Perfil artificial | Dias efetivos A/B aproximados | Cobertura conjunta | Poder de superioridade | Poder de equivalência | Inconclusivo sob Δ=0 |
|---|---:|---:|---:|---:|---:|
| σ 0,003 IID | 189/189 | 89,3% | 100,0% | 100,0% | 0,0% |
| σ 0,005 IID, referência D02 | 189/189 | 88,1% | 91,6% | 83,2% | 16,8% |
| σ 0,005, AR(1) 0,30 | 103/103 | 87,7% | 70,7% | 45,3% | 54,7% |
| σ 0,005, AR(1) 0,60 | 49/49 | 85,5% | 44,9% | 3,7% | 96,3% |
| Heterogêneo | 127/49 | 88,9% | 28,5% | 1,0% | 99,0% |
| σ 0,010 IID | 189/189 | 91,0% | 31,4% | 0,2% | 99,8% |

A cobertura conjunta ao longo da grade foi **75,4% a 95,9%**.
No ponto de referência, com 5/10/20 dias, a cobertura foi
92,0%/88,1%/76,6% e o poder de equivalência foi 83,4%/83,2%/87,9%.
O último parece mais potente sob menor cobertura. O bootstrap não
circular tem efeitos de borda e, com janelas curtas, poucos blocos
efetivos. Outros fatores possíveis incluem truncamento e estimação de
dependência. A simulação não identifica quanto cada componente explica.
Na fronteira de superioridade, a maior frequência de alegação
conjunta material na grade foi 2,9%. Executar mais sorteios bootstrap
pode reduzir erro Monte Carlo interno, sem demonstrar que a cobertura
em amostra finita se corrige.

Em blocos de dez dias, o primeiro ponto da malha com ambos os poderes
de pelo menos 80% foi 189 dias brutos por estrato no perfil de
referência, 378 com AR(1) de 0,30, 756 com AR(1) de 0,60 e 1.512 no
heterogêneo. A cobertura nos quatro pontos foi 88,1%, 93,0%, 90,4% e
92,0%, respectivamente. Assim, potência nominal sem verificação de
cobertura é um critério insuficiente de abertura. Nenhum bloco ou novo
n foi selecionado a partir desses resultados.

## Tamanho efetivo por estrato

Para janelas AR(1) artificiais independentes de comprimento m, a
inflação finita é `1+2 Σ_{k=1}^{m−1}(1−k/m)ρ^k`. Em janelas
equilibradas, dividir dias brutos por esse fator. Para tamanhos mⱼ
desiguais, média ponderada por dia e variância estacionária comum,
`n_eff=(Σmⱼ)²/Σ[mⱼ × inflação(mⱼ)]`. Isso é uma aproximação para planejar
os dados reais, sem assumir dependência igual à do gerador.

Com ponderação de estratos 1/2, a aproximação D02 usa
`Var(Δ)=σ_A²/(4n_eff,A)+σ_B²/(4n_eff,B)`. Alvos normais balanceados
por estrato são 156/189 dias efetivos para superioridade/equivalência
em σ=0,005, 227/276 para σ=0,003 e 0,008 e 621/756 em σ=0,010.
São alvos de precisão assintótica, sem valor de autorização. Com
janela longa, 189 dias efetivos requerem cerca de 351 dias brutos
por estrato se ρ=0,30, ou 756 se ρ=0,60. No calendário ilustrativo
dos recortes D02, ρ=0,60 implicaria cerca de 255 dias efetivos para
o BCE e 182 para UCI antes de lacunas e cortes reais. As
suposições de variância e dependência exigem verificação futura
em dados de desenvolvimento autorizados e simulações calibradas.

**Manter 378 dias efetivos combinados como cenário de referência D02**,
sem substituí-lo pela primeira célula que alcance poder. Antes de abrir,
rever margem e cobertura, simular a rotina com 10.000 draws e calendários
autorizados, considerar procedimento com melhor validade em amostra
finita sob protocolo revisado e aprovado, e verificar poder ainda
adequado. Escolher retrospectivamente o intervalo mais estreito seria
incompatível com o propósito do diagnóstico.

[Tabela completa](power_results.csv) · [Requisitos efetivos](power_effective_requirements.csv) ·
[Manifesto](power_manifest.json)
