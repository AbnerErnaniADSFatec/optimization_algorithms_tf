import copy
import math

import numpy as np

def calcular_alpha_para_interacoes(
    t_inicial: float,
    t_final: float,
    passos_por_temp: int,
    alvo_interacoes: int = 350,
) -> float:
  n_temps_necessarios = math.ceil(alvo_interacoes / max(1, passos_por_temp))
  razao = t_final / t_inicial
  alpha = razao ** (1.0 / n_temps_necessarios)
  return float(alpha)

def neighbourhood(
    solucao: dict,
    espaco_busca: dict,
    rng: np.random.Generator,
    n_perturbacoes: int = 1,
) -> dict:
  vizinho = copy.deepcopy(solucao)
  chaves = list(espaco_busca.keys())
  k_pert = min(n_perturbacoes, len(chaves))
  idx_chaves = rng.choice(len(chaves), size=k_pert, replace=False)

  for i in np.atleast_1d(idx_chaves):
    chave = chaves[int(i)]
    opcoes = espaco_busca[chave]
    candidatos = [copy.deepcopy(v) for v in opcoes if v != vizinho[chave]]
    if len(candidatos) > 0:
      idx_opt = int(rng.integers(0, len(candidatos)))
      vizinho[chave] = candidatos[idx_opt]

  return vizinho

def sample_random_solution(
    rng: np.random.Generator, espaco_busca: dict = None
) -> dict:
  solucao = {}
  for chave, opcoes in espaco_busca.items():
    idx = int(rng.integers(0, len(opcoes)))
    escolha = copy.deepcopy(opcoes[idx])
    solucao[chave] = escolha.item() if hasattr(escolha, "item") else escolha
  return solucao

def simulated_annealing(
    gerar_embeddings_fn,
    objetivo_fn = None,
    espaco_busca = {},
    t_inicial: float = 1.0,
    t_final: float = 0.05,
    alpha: float = 0.85,
    passos_por_temp: int = 4,
    custo_max_ref: float = 1.5,
    n_dim_max_ref: float = 128.0,
    pesos: tuple = (0.5, 0.25, 0.25),
    seed: int = 42,
):
  rng = np.random.default_rng(seed)

  atual_x = sample_random_solution(rng, espaco_busca)
  atual_res = objetivo_fn(
      atual_x,
      gerar_embeddings_fn,
      custo_max_ref=custo_max_ref,
      n_dim_max_ref=n_dim_max_ref,
      pesos=pesos,
  )

  melhor_x = copy.deepcopy(atual_x)
  melhor_res = copy.deepcopy(atual_res)

  # Guarda o melhor fitness ao longo das avaliações e o log completo de cada passo
  historico_fitness = [melhor_res["fitness"]]
  log_avaliacoes = [{
      "avaliacao": 0,
      "temp": t_inicial,
      "x": copy.deepcopy(atual_x),
      "aceito": True,
      **atual_res,
  }]

  temp = t_inicial
  passo_global = 0

  while temp > t_final:
    for _ in range(passos_por_temp):
      passo_global += 1
      cand_x = neighbourhood(atual_x, espaco_busca, rng, n_perturbacoes=1)
      cand_res = objetivo_fn(
          cand_x,
          gerar_embeddings_fn,
          custo_max_ref=custo_max_ref,
          n_dim_max_ref=n_dim_max_ref,
          pesos=pesos,
      )

      delta = cand_res["fitness"] - atual_res["fitness"]
      aceito = bool(
          delta >= 0 or rng.random() < math.exp(delta / max(temp, 1e-8))
      )

      if aceito:
        atual_x = copy.deepcopy(cand_x)
        atual_res = copy.deepcopy(cand_res)

        if atual_res["fitness"] > melhor_res["fitness"]:
          melhor_x = copy.deepcopy(atual_x)
          melhor_res = copy.deepcopy(atual_res)

      historico_fitness.append(melhor_res["fitness"])
      log_avaliacoes.append({
          "avaliacao": passo_global,
          "temp": temp,
          "x": copy.deepcopy(cand_x),
          "aceito": aceito,
          **cand_res,
      })

    temp *= alpha

  return melhor_x, melhor_res, historico_fitness, log_avaliacoes