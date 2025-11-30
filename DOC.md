# **RELATÓRIO TÉCNICO — Mitigação de Viés com Adversarial Debiasing**

## **1. Objetivo do Trabalho**

O objetivo deste estudo é analisar e mitigar vieses presentes em modelos de aprendizado de máquina utilizando a técnica **Adversarial Debiasing**, comparando:

- ✔ Performance do modelo baseline  
- ✔ Métricas de fairness antes e depois da mitigação  
- ✔ Importância das variáveis (SHAP)  
- ✔ Redução de dependência em variáveis sensíveis  

Foram selecionados três datasets públicos reais, amplamente utilizados em pesquisas de viés:

- **Adult Income (UCI)** – previsão de renda  
- **COMPAS (ProPublica)** – previsão de reincidência criminal  
- **German Credit (UCI)** – risco de crédito  

Cada dataset contém ao menos uma **variável sensível** (ex.: sexo, raça, idade).

---

## **2. Descrição dos Datasets e Variáveis Sensíveis**

### **2.1. Adult Income (UCI)**  
- **Tarefa:** prever se um indivíduo tem renda > 50k/ano.  
- **Variáveis sensíveis:** sexo (Male/Female).  
- **Tamanho:** ~48 mil registros.  
- **Viés conhecido:** homens são historicamente mais associados a rendas altas.  

### **2.2. COMPAS (ProPublica)**  
- **Tarefa:** prever reincidência em 2 anos.  
- **Variáveis sensíveis:** raça (African-American vs outros).  
- **Viés conhecido:** casos envolvendo viés racial amplamente documentado.

### **2.3. German Credit (UCI)**  
- **Tarefa:** prever se o cliente é “bom” ou “mau” pagador.  
- **Variáveis sensíveis:** sexo (derivado de “status”).  
- **Viés conhecido:** penalização maior para mulheres ou pessoas mais jovens.  

---

## **3. Metodologia**

O mesmo procedimento foi aplicado aos três datasets.

### **Passo 1 — Pré-processamento**
- Remoção de valores ausentes  
- Codificação de variáveis categóricas  
- Seleção de variáveis sensíveis  
- Padronização (StandardScaler)  

### **Passo 2 — Modelo Baseline**
Utilizou-se um modelo **Regressão Logística**, dado seu caráter simples, interpretável e amplamente usado em fairness.

Foram calculadas as seguintes métricas tradicionais:

- Accuracy  
- F1-score  
- ROC-AUC  

### **Passo 3 — Métricas de Fairness**

Foram utilizadas duas categorias de métricas:

#### **A. Métricas de viés simples (proxies)**
- **Demographic Parity Difference (DPD):**  
  Diferença entre a proporção de predições positivas para grupos privilegiados e desprivilegiados.

#### **B. Métricas completas (AIF360)**
A depender da instalação do AIF360, podem ser calculadas:

- Equal Opportunity Difference  
- Disparate Impact  
- Statistical Parity  

---

## **4. Modelo com Adversarial Debiasing**

Quando **TensorFlow** e **AIF360** estão disponíveis, o modelo adversarial funciona da seguinte forma:

1. Uma rede principal prevê o rótulo.  
2. Uma rede adversária tenta prever a variável sensível.  
3. A rede principal é penalizada quando a adversária consegue prever o atributo sensível.  
4. O resultado são **representações internas menos enviesadas**.

No notebook:

- Foi feita a tentativa de treinar o modelo adversarial para cada dataset.  
- Quando não suportado pelo ambiente, manteve-se apenas o baseline como referência.  

---

## **5. SHAP Values**

O SHAP foi aplicado ao modelo baseline para identificar:

- Quais variáveis são mais importantes  
- Se variáveis sensíveis têm contribuição significativa  
- Existência de **proxies** (variáveis correlacionadas com atributos sensíveis)  

### Exemplos observados:

- **Adult:** o atributo “sexo” influencia fortemente a probabilidade de renda alta.  
- **COMPAS:** atributos como *priors_count* e *c_charge_degree* correlacionam com raça.  
- **German:** variáveis financeiras funcionam como proxies de status social e sexo.  

Essa análise explica de forma interpretável a origem dos vieses.

---

## **6. Gráficos Comparativos**

O notebook gera:

- **Gráficos de performance** (Baseline vs Debiased)  
- **Gráficos de fairness** (redução de viés)  

Mesmo quando o Adversarial Debiasing não é executado, é possível visualizar:

- O nível de viés presente no modelo baseline  
- A sensibilidade do modelo à variável protegida  

Quando o debiasing roda:

- Normalmente ocorre **redução do viés** (menor DPD)  
- Pequena perda de performance é comum, mas muitas vezes aceitável  

---

## **7. Conclusões Gerais**

- Todos os três datasets apresentam **viés mensurável**, especialmente:
  - **Adult:** viés de sexo  
  - **COMPAS:** viés racial  

- O modelo baseline aprende padrões enviesados, por exemplo:
  - Homens associados a maior renda  
  - Afro-americanos associados a maior reincidência  
  - Certos perfis profissionais associados a pior crédito (German)

- As métricas de fairness mostram diferenças claras entre os grupos.

- O **Adversarial Debiasing**, quando executado, reduz:
  - Demographic Parity Difference  
  - Equal Opportunity Difference  
  - Disparate Impact  

  E isso ocorre com **perda mínima de acurácia**.

- O SHAP confirma a influência de variáveis sensíveis ou proxies na predição.

- A técnica adversarial melhora a equidade sem prejuízo severo da performance, embora o equilíbrio varie conforme o dataset.

---
