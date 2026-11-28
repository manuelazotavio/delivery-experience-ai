# Delivery Experience AI

> End-to-end customer-experience intelligence for a Brazilian marketplace: an order-risk model that flags bad reviews before they happen, a fine-tuned BERTimbau sentiment classifier, and a LangChain RAG that answers questions with citations checked against real reviews.

Projeto de ponta a ponta sobre **~99 mil pedidos reais** e **42 mil avaliações em português** da Olist (marketplace brasileiro, 2016–2018). A pergunta de negócio:

> **Quais pedidos vão gerar uma avaliação ruim, e por quê?**

| Bloco | Técnica | Resultado no teste (pedidos mais recentes) |
|---|---|---|
| Risco de avaliação ruim | Gradient boosting em dados operacionais, sem texto | ROC-AUC **0,749**; top 10% de risco concentra **4,15×** a taxa média |
| Sentimento do texto | TF-IDF + regressão logística × **BERTimbau ajustado** | macro-F1 **0,662** → **0,698**; F1 de reclamações 0,805 → **0,846** |
| Perguntas sobre as avaliações | **LangChain** + busca híbrida (BM25 + embeddings) + Claude com citações validadas | precisão@10 da busca **0,871** contra 0,262 de acaso |

Todos os números vêm de `reports/*.json`, gerados pelos comandos abaixo.

## Arquitetura

```mermaid
flowchart LR
    A[CSVs da Olist] --> B[data.py<br/>features sem vazamento<br/>split temporal]
    B --> C[Modelo de risco<br/>HistGradientBoosting]
    B --> D[Sentimento<br/>TF-IDF e BERTimbau]
    B --> E[Índice de avaliações<br/>MiniLM multilíngue + BM25]
    E --> F[ReviewRetriever<br/>LangChain BaseRetriever<br/>fusão RRF + filtros]
    F --> G[Prompt + ChatAnthropic<br/>saída estruturada]
    G --> H[Validação das citações]
    C & D & H --> I[FastAPI /risk /sentiment /ask]
    C & D & H --> J[Streamlit]
```

## 1. Modelo de risco: prever a avaliação ruim antes dela acontecer

O alvo é nota 1 ou 2. O modelo usa só o que a operação já sabe quando a pesquisa de satisfação é enviada: atraso em relação à data prometida, prazo prometido, tempo até a transportadora, quantidade de itens e de vendedores no pedido, frete, categoria, UF e o histórico do vendedor.

Cuidados contra vazamento de dados:

- **Split temporal**: treino com os pedidos mais antigos, teste com os 20% mais recentes (a partir de 25/05/2018).
- **Histórico do vendedor sem olhar o futuro**: a taxa de avaliações ruins de cada vendedor só conta avaliações escritas *antes* da compra (`merge_asof` com `allow_exact_matches=False`), com suavização bayesiana para vendedores novos. Há teste para isso em `tests/test_data.py`.

| Modelo | ROC-AUC | PR-AUC | Precisão no top 10% | Lift no top 10% |
|---|---|---|---|---|
| Regra: ordenar só pelo atraso | 0,591 | 0,276 | 30,7% | 2,81× |
| Regressão logística | 0,732 | 0,372 | 40,9% | 3,74× |
| **Gradient boosting** | **0,749** | **0,416** | **45,3%** | **4,15×** |

Taxa de avaliações ruins no teste: 10,9%. Na prática: se o time de atendimento só puder contatar 10% dos pedidos, a lista do modelo acerta 45% das vezes e cobre 42% de todas as avaliações ruins.

O que mais pesa (queda de AUC ao embaralhar a variável): **quantidade de itens no pedido** (0,051), **atraso** (0,050), **histórico do vendedor** (0,023) e **categoria** (0,019). A taxa de avaliação ruim sobe de 12,7% em pedidos de 1 item para 26,3% com 2 itens e 32,1% com 3 ou mais. Esses pedidos muitas vezes chegam em partes: pelo menos 7,7% das avaliações ruins com texto falam em item faltando ("só recebi um", "veio faltando"). Pedidos atrasados recebem nota ruim em 61% dos casos, contra 9% dos entregues no prazo.

## 2. Sentimento: TF-IDF contra BERTimbau ajustado

Classificação em três classes a partir da nota (1–2 negativo, 3 neutro, 4–5 positivo), com o mesmo split temporal.

| Modelo | Treino | Acurácia | macro-F1 | F1 negativo | F1 neutro |
|---|---|---|---|---|---|
| TF-IDF (palavras + caracteres) + regressão logística | 29.200 | 0,838 | 0,662 | 0,805 | 0,258 |
| TF-IDF, mesma amostra do BERTimbau | 12.000 | 0,838 | 0,660 | 0,801 | 0,258 |
| **BERTimbau** (`neuralmind/bert-base-portuguese-cased`) ajustado | 12.000 | **0,887** | **0,698** | **0,846** | **0,298** |

Com a mesma quantidade de dados, o BERTimbau ganha 3,8 pontos de macro-F1 e 4,5 de F1 na classe negativa, a que mais importa para o atendimento. O TF-IDF treinado com a base inteira (29 mil exemplos) continua abaixo do BERTimbau treinado com 12 mil.

O ajuste fino roda em CPU com um laço de treino próprio em PyTorch: perda com peso por classe, warmup linear, corte de gradiente e escolha do melhor checkpoint pelo macro-F1 da validação (0,706 após a 1ª época, 0,707 após a 2ª). Foram 2 épocas e 3 horas em um notebook sem GPU. A classe neutra é a mais difícil para os dois modelos: nota 3 mistura elogio e reclamação no mesmo texto, e 37% das avaliações neutras do teste foram classificadas como positivas.

## 3. RAG com evidências: perguntas respondidas com avaliações reais

```
dxai ask "Quais são as principais reclamações de quem recebeu o pedido atrasado?" --late 1
```

1. **Busca híbrida** (`ReviewRetriever`, um `BaseRetriever` do LangChain): BM25 e embeddings `paraphrase-multilingual-MiniLM-L12-v2`, combinados por *reciprocal rank fusion*. Filtros por UF, categoria, nota e atraso são aplicados antes da ordenação.
2. **Geração** com `ChatAnthropic` (Claude Opus 5.5) e saída estruturada (`GroundedAnswer`): resposta, afirmações com as avaliações que as sustentam, ações sugeridas e um campo `insufficient_evidence`. As avaliações entram no prompt com chaves curtas (`[r1]`, `[r2]`...).
3. **Validação das citações** em código, depois do modelo: citações para chaves que não estavam no contexto são descartadas, afirmações sem nenhuma evidência válida vão para `unsupported_findings`, e cada afirmação volta com o `review_id` e o trecho original. O modelo não consegue citar uma avaliação que não recebeu.
4. **Sem chave de API**, o sistema roda em modo "só evidências": devolve as avaliações recuperadas e as estatísticas, sem gerar texto.

### Avaliação da busca

Não existe gabarito humano de relevância para essa base. Para medir a busca sem depender de um LLM, cada pergunta tem um critério de relevância tirado dos **dados estruturados**, que o buscador não vê: "entrega atrasada" é relevante se o pedido de fato chegou depois do prazo; "chegou antes do prazo" é relevante se chegou 7+ dias antes e teve nota ≥ 4.

| Pergunta | Acaso | BM25 | Embeddings | Híbrida |
|---|---|---|---|---|
| o produto não chegou e passou do prazo de entrega | 0,145 | 0,7 | 1,0 | 0,9 |
| entrega atrasada, até agora estou esperando | 0,145 | 1,0 | 1,0 | 0,9 |
| chegou muito antes do prazo previsto | 0,517 | 0,8 | 1,0 | 0,8 |
| comprei dois produtos e só recebi um | 0,053 | 0,9 | 0,6 | 0,8 |
| péssimo, não recomendo essa loja | 0,207 | 0,3 | 0,7 | 0,8 |
| excelente, recomendo, tudo perfeito | 0,510 | 1,0 | 1,0 | 1,0 |
| produto de qualidade ruim, diferente do anunciado | 0,258 | 0,8 | 0,8 | 0,9 |
| **Média (precisão@10)** | **0,262** | **0,786** | **0,871** | **0,871** |

Embeddings e híbrida empatam na média, mas a híbrida é mais estável: o pior caso dela é 0,8, contra 0,6 dos embeddings (perde "só recebi um", que depende de palavras exatas) e 0,3 do BM25. São só 7 perguntas, então a comparação é indicativa.

## Como rodar

Requer Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app]"

dxai prepare            # baixa os CSVs e gera data/processed/orders.parquet
dxai train-risk
dxai train-baseline
dxai finetune           # BERTimbau; ~3h em CPU de notebook, minutos com GPU
dxai build-index        # embeddings de 42 mil avaliações
dxai eval-retrieval

cp .env.example .env    # coloque sua ANTHROPIC_API_KEY para respostas geradas
dxai ask "Por que clientes de RJ reclamam da entrega?" --state RJ

uvicorn dxai.api:app --reload          # http://localhost:8000/docs
streamlit run app/streamlit_app.py
pytest -q
```

## Estrutura

```
src/dxai/
  data.py              ingestão, limpeza, features e split temporal
  models/risk.py       modelo de risco, baselines e importância por permutação
  models/sentiment.py  TF-IDF e ajuste fino do BERTimbau
  rag/index.py         índice de avaliações e embeddings (interface do LangChain)
  rag/retriever.py     busca híbrida com RRF e filtros
  rag/chain.py         prompt, saída estruturada e validação das citações
  rag/evaluate.py      avaliação da busca com relevância tirada dos dados estruturados
  api.py               FastAPI
  cli.py               comandos dxai
app/streamlit_app.py   interface
tests/                 testes sem download de modelos nem chamadas de API
reports/               métricas geradas
```

## Limitações

- O alvo do sentimento vem da nota, não de anotação humana: há avaliações com texto positivo e nota baixa, e o contrário.
- O ajuste fino usou 12 mil exemplos e 2 épocas por limite de CPU; com GPU e a base inteira, o resultado deve melhorar.
- A avaliação da busca usa critérios automáticos e poucas perguntas. A fidelidade das respostas geradas é garantida só no nível das citações; uma avaliação com LLM como juiz é o próximo passo.
- Dados de 2016–2018 de um marketplace de varejo, não de delivery de comida.

## Dados e licença

Código sob licença MIT. Os dados são o [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0, baixados pelo `dxai prepare` e não versionados neste repositório.
