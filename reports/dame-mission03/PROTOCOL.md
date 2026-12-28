# Protocolo congelado · IL/MTL

O checkpoint de entrada é o PR #24, após #22 e #23. A hipótese deriva
das observações exploratórias do T01. Escala significa a configuração
B0 e não um retorno a horizonte fixo. Cada diferença IL–MTL usa a mesma
chave, seed, fold, tarefa-alvo e rótulo. A(s,l) é G(s→l)−G(l→s), igual ao
contraste arquivado ΔBrier(l→s)−ΔBrier(s→l), pois ΔBrier = MTL−IL.

- T05 usa o snapshot congelado Jan–Mai, política prior_session e as
  âncoras comuns do treinador. Estatísticas prospectivas vêm do fit
  interno e do treino completo pré-fold, separadamente. A prevalência
  do treino completo é o preditor constante do Brier Skill IL de cada
  fold. Peso por pregão primeiro, média por seed depois. CE, MCC,
  melhor época e queda de perda são diagnósticos descritivos.
  Transições e segmentos exigem adjacência real de um minuto dentro de
  sessão e instrumento. Lags 1, 5 e 15 exigem o mesmo trecho contíguo.
  Os segmentos observados nas bordas podem estar censurados.
- T04 planeja 120 execuções × quatro folds em cada arquitetura nova.
  Mantém configuração T01, inclusive média uniforme entre perdas
  ponderadas por classe, e compara parâmetros e MACs aproximados.
  Piloto sintético de uma época e seed 2027 em cada arquitetura, IL/MTL
  alvo B5, prova pareamento de inicialização/ordem, continuação e refit.
  Nenhum modo de execução real é oferecido nesta etapa.
- T06 sorteia trajetórias AR com componentes compartilhado, específico
  e latente. Horizonte 2 ou 6, com médias futuras apenas na geração da
  verdade, e entradas no tempo da origem. A confiabilidade e a força
  de sinal são intervenções separadas do comprimento da janela.
  Avaliação em trajetória independente sem corrupção de rótulo de
  treino. IL e MTL compartilham começo, lote e orçamento de passos.
  Escore primário é Brier observado sobre rótulos limpos por trajetória.
  As nove células e as 24 seeds, sem seleção retrospectiva, estão no JSON.
- T02.5 usa seis direções de pares e a resposta correta por fold. Modelo
  ridge com penalidade 0,5 na perda média, sensibilidades 0,1 e 1, nos
  mesmos splits temporais e de seed de T02.4. Blocos candidatos fixos:
  metadados (ordem/diferença de escala), dificuldade (entropia e ganho
  do baseline Markov de fit), relação (MI e kappa do fit), gradientes
  (log razão de norma, conflito e projeção relativos até a época 3).
  Cada bloco adicional tem no máximo três covariáveis. Reportar graus
  de liberdade efetivos e erros de diferenças entre direções.
  Nenhuma escolha por resultado de maio. Sem testes IID de âncoras.
- E01.3 propõe média dos três A como primário global, com pesos iguais
  por par, independente de seus sinais individuais. O estimando principal
  condiciona às seeds selecionadas antes da coleta. Três pares formam
  família secundária Bonferroni. Simular AR(1) estacionário de perdas
  centradas com covariância conhecida como referência otimista, e HAC
  Bartlett com largura floor(n^(1/3)), usando o mesmo caminho de pregões
  para os contrastes. Alternativas comuns em todas as coordenadas e
  sensibilidade com sinais opostos. Seeds extras apenas em cenário
  marginal aditivo com componente comum às datas e estimação separada.
  Wilson ou erro MC binomial com 2048 réplicas por célula. Mostrar
  cobertura, rejeição bilateral nominal e poder direcional. Planejamento
  e avaliação em gerador não licenciam confirmação.

Os limites de parede são definidos no JSON e no executor. Apenas CPU,
uma thread BLAS por worker. Saídas novas e hash verificável. Alterações
posteriores de implementação para corrigir falhas devem ser documentadas.
