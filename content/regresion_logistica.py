import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import statsmodels.api as sm


    return mo, np, sm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Regresión Logística
    Tomado de [Speech and Language Processing. Daniel Jurafsky & James H. Martin. Copyright ©2020. All
    rights reserved. Draft of December 30, 2020. Capítulo 3](https://web.stanford.edu/~jurafsky/slp3/)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Componentes de un clasificador probabilístico de Aprendizaje de Máquina
    La regresión logística es un clasificador probabilístico que hace uso de aprendizaje de máquina supervisado. Un sistema de aprendizaje de máquina que resuelve un problema de clasificación tiene cuatro componentes:

    - Una **representación de carácterísticas** de los inputs. Para cada observación de entrada $x^{(i)}$, se representará como un vector de carácterísticas $[x_1, x_2, \dots, x_n]$.
    -  Una función de clasificación que calcula $\hat{y}$, la clase estimada, via $p(y|x)$. Usaremos la función **sigmoide** para este fin.
    -  Una función objetivo para el aprendizaje, la cual es una medida de desempeño del modelo la cual minimiza el error para los datos de entrenamiento.
    -  Un algoritmo para optimizar la función objetivo. Usaremos SGD para este fin.

    Una regresión logística involucra dos etapas :
    - **Training** : Entrenar el sistema (específicamente los pesos $w$ y sesgo $b$) mediante el algoritmo de descenso de gradiente estocástico y la función de pérdida de *entropía cruzada* (*cross-entropy*).
    - **Test** : Dada una muestra de prueba $x$ calculamos $p(y|x)$ para calcular la probabilidad más alta para las etiquetas $y = 1$ o $y=0$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clasificación : la función sigmoide

    El objetivo de una regresión logística binaria es entrenar un clasificador que pueda generar decisiones binarias acerca de la clase o etiqueta de una nueva observación de entrada.

    Consideremos una observación $x$ que representamos como un vector de carácterísticas $[x_1, x_2, \dots, x_n]$. La salida del clasificador $y$ puede ser 1 o 0. Queremos saber la probabilidad $P(y=1|x)$ que la observación sea miembra de la clase 1.

    La regresión logística resuelve esta tarea al aprender, a partir de los datos de entrenamiento, un vector de **pesos** y un **término de sesgo**. Los pesos $w_i$ nos dicen cuán importante es la característica en la decisión de clasificación. Los peros pueden ser positivo (proporcionando evidencia de que el caso que se está clasificando pertenece a la clase positiva) o negativos (proporcionando evidencia de que el caso que se está clasificando pertenece a la clase negativa).

    Para hacer decisiones sobre caso (porterior a que hemos aprendido los pesos en el entrenamiento) el clasificador multiplica cada característica $x_i$ por su peso $w_i$ (resumiendo así las características ponderadas) y agrega el término de sesgo $b$. El resultado es un valor numérico $z$ que expresa la suma ponderada de la evidencia para la clase.

    \begin{equation}
    z=\left(\sum_{i=1}^n w_i x_i\right)+b
    \end{equation}

    Representaremos esta suma como un **producto punto**.

    \begin{equation}
    z=w \cdot x+b
    \end{equation}

    La ecuación anterior no forza a $z$ a ser una probabilidad, esto es, su rango no se encuentra entre 0 y 1.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Para construir la probabilidad, pasaremos $z$ a la función **sigmoide** $\sigma (z)$. La función sigmoide (llamada así porque su forma es parecida a la letra $s$) es también llamada **función logística**. La función tiene la siguiente forma :

    \begin{equation}
    y=\sigma(z)=\frac{1}{1+e^{-z}}=\frac{1}{1+\exp (-z)}
    \end{equation}

    La función sigmoide tiene varias ventajas como :
    - Toma valores reales y los mapea en un rango de $[0,1]$.
    - Dado que es casi lineal cerca de 0 pero se aplana hacia los extremos, tiende a comprimir los valores atípicos hacia 0 o 1.
    - Es diferenciable, lo cual será útil para el aprendizaje.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Si aplicamos la sigmoide a la suma ponderada de características, obtenemos un número entre 0 y 1. Para que sea una probabilidad, solo necesitamos asegurarnos de que los dos caso, $p(y=1)$ y $p(y=0)$, sumen 1. Probaremos esto a continuación :

    \begin{equation}
    \begin{aligned}
    P(y=1) & =\sigma(w \cdot x+b) \\
    & =\frac{1}{1+\exp (-(w \cdot x+b))} \\
    P(y=0) & =1-\sigma(w \cdot x+b) \\
    & =1-\frac{1}{1+\exp (-(w \cdot x+b))} \\
    & =\frac{\exp (-(w \cdot x+b))}{1+\exp (-(w \cdot x+b))}
    \end{aligned}
    \end{equation}

    La función sigmoide tiene la propiedad :

    \begin{equation}
    1-\sigma(x)=\sigma(-x)
    \end{equation}

    De manera que podemos expresar $P(y=0)$ como $\sigma(-(w \cdot x+b))$

    Ahora disponemos de un modelo que, dada una instancia x, calcula la probabilidad. Cómo tomamos una decisión? para instancia de prueba $x$, decimos **sí** si la probabilidad $P(y = 1 | x)$ es mayor que 0.5, y **no** en el caso contrario. Llamamos 0.5 la **frontera de decisión** :

    \begin{equation}
    \hat{y}= \begin{cases}1 & \text { if } P(y=1 \mid x)>0.5 \\ 0 & \text { otherwise }\end{cases}
    \end{equation}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Aprendizaje

    Cómo son aprendidos los parámetros, $w$ y $b$, del modelo? La regresión logística es un caso de clasificación supervisada en el que conocemos la etiqueta correcta $y$ (0 o 1) para cada observación $x$. Lo que el modelo produce es $\hat{y}$, la estimación del sistema del valor real de $y$. Queremos aprender los parámetros  que hacen que $\hat{y}$ para cada observación de entrenamiento sea lo más cercana posible al valor verdadero de $y$.

    Para esto requerimos dos componentes. El primero es una métrica que cuantifique cuán cercana es la etiqueta estimada por el sistema ($\hat{y}$) de su etiqueta verdadera $y$. Está distancia es cuantificada por la **función de pérdida**. Usaremos la **función de pérdida entropía cruzada** para este objetivo. El segundo componente es el algoritmo de optimización el cual se utiliza como mecanismo iterativo de actualización de los pesos y sesgo para minimizar la función de pérdida. Usaremos SGD para esta tarea.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Función de pérdida entropía cruzada

    Necesitamos una función de pérdida que exprese, para una observación x, qué tan cerca está la salida del clasificador ($\hat{y} = \sigma (w \cdot x + b)$) de su valor real ($y$ que toma valor 1 o 0). Llamemos a esta función:

    \begin{equation}
    L(\hat{y}, y)=\text { How much } \hat{y} \text { differs from the true } y
    \end{equation}

    Esto se realiza mediante una función de pérdida que favorece una mayor probabilidad para las etiquetas de clase correctas de los ejemplos de entrenamiento. Esta función se obtiene mediente una **estimación por máxima verosimilitud condicional** : escogemos los parámetros $w$ y $b$ que **maximizan la log probabilidad de las etiquetas verdaderas $y$ en el conjunto de entrenamiento** dadas las observaciones $x$. La función de pérdida resultante es el *negativo del logaritmo de la función de verosimilitud*, la cuál se denomina **entropía cruzada**.

    Derivemos esta función de pérdida para una sola observación $x$. Nuesto objetivo es aprender los pesos que maximizan la probabilidad de la etiqueta correcta $p(y|x)$. Dado que existen sólo dos salidas discretas (1 o 0), esta se modela como una distribución Bernoulli, y podemos expresar la probabilidad $p(y|x)$ que nuestro clasificador produce para una observación como

    \begin{equation}
    p(y \mid x)=\hat{y}^y(1-\hat{y})^{1-y}
    \end{equation}

    /// admonition | Nota

    Sí $y=1$, la ecuación simplifica a $\hat{y}$; si $y=0$, la ecuación simplifica a $1-\hat{y}$
    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ahora tomemos logaritmos en ambos lados de la expresión.

    \begin{equation}
    \begin{aligned}
    \log p(y \mid x) & =\log \left[\hat{y}^y(1-\hat{y})^{1-y}\right] \\
    & =y \log \hat{y}+(1-y) \log (1-\hat{y})
    \end{aligned}
    \end{equation}

    Esta última expresión describe la log verosimilitud que debemos maximizar. Para convertirla en una función de pérdida (que necesitamos minimizar), simplemente invertiremos el signo. El resultado es la pérdida de entropía cruzada $L_{CE}$

    \begin{equation}
    L_{\mathrm{CE}}(\hat{y}, y)=-\log p(y \mid x)=-[y \log \hat{y}+(1-y) \log (1-\hat{y})]
    \end{equation}

    Finalmente, podemos introducir la definición de $\hat{y} = \sigma (w \cdot x + b)$

    \begin{equation}
    L_{\mathrm{CE}}(\hat{y}, y)=-[y \log \sigma(w \cdot x+b)+(1-y) \log (1-\sigma(w \cdot x+b))]
    \end{equation}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Gradiente de la entropía cruzada

    Nuestro objetivo con el algoritmo de descenso del gradiente es encontrar los pesos óptimos que minimizan la función de pérdida que hemos definido para el modelo ($L_{CE}$). Nuestro objetivo es encontrar el conjunto de pesos que minimizan la función de pérdid,  promediada sobre todas las muestras de entrenamiento :

    \begin{equation}
    \hat{\theta}=\underset{\theta}{\operatorname{argmin}} \frac{1}{m} \sum_{i=1}^m L_{\mathrm{CE}}\left(f\left(x^{(i)} ; \theta\right), y^{(i)}\right)
    \end{equation}

    Con el objetivo de actualizar $\theta$, necesitamos una definición del gradiente $\nabla L(f(x ; \theta), y)$. El gradiente de la función de pérdida de la entropía cruzada para un peso $w_j$ es :

    \begin{equation}
    \frac{\partial L_{\mathrm{CE}}(\hat{y}, y)}{\partial w_j}=[\sigma(w \cdot x+b)-y] x_j
    \end{equation}

    Nota que la expresión del gradiente corresponde a un solo peso $w_j$ representa un valor muy intuitivo : la diferencia entre $y$ y nuestra estimación $\hat{y} = \sigma (w \cdot x +b)$ multiplicado por el el vector de características $x_j$.

    El gradiente de la función de pérdida de la entropía cruzada para el sesgo b$ es :

    \begin{equation}
    \frac{\partial L_{\mathrm{CE}}(\hat{y}, y)}{\partial b}=[\sigma(w \cdot x+b)-y]
    \end{equation}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    /// details | Derivación del Gradiente
        type: info

    Tengamos en cuenta tres elementos. El primero, la derivada de $\ln (x)$ :

    \begin{equation}
    \frac{d}{d x} \ln (x)=\frac{1}{x}
    \end{equation}

    Segundo, la derivada de la función sigmoide :

    \begin{equation}
    \frac{d \sigma(z)}{d z}=\sigma(z)(1-\sigma(z))
    \end{equation}

    Tercero, la **regla de la cadena**. Supongamos que estamos calculando la derivada de una composición de funciones $f(x) = u (v(x))$. La derivada de $f(x)$ es la derivada de $u(x)$ con respecto a $v(x)$ con respecto a $x$ :

    \begin{equation}
    \frac{d f}{d x}=\frac{d u}{d v} \cdot \frac{d v}{d x}
    \end{equation}

    Queremos calcular la derivada de la función de pérdida con respecto a un peso $w_j$ :

    \begin{equation}
    \begin{aligned}
    \frac{\partial L_{\mathrm{CE}}}{\partial w_j} & =\frac{\partial}{\partial w_j}-[y \log \sigma(w \cdot x+b)+(1-y) \log (1-\sigma(w \cdot x+b))] \\
    & =-\left[\frac{\partial}{\partial w_j} y \log \sigma(w \cdot x+b)+\frac{\partial}{\partial w_j}(1-y) \log [1-\sigma(w \cdot x+b)]\right]
    \end{aligned}
    \end{equation}

    Posteriormente, usando la regla de la cadena, y basándonos en la derivada del logaritmo:

    \begin{equation}
    \frac{\partial L_{\mathrm{CE}}}{\partial w_j}=-\frac{y}{\sigma(w \cdot x+b)} \frac{\partial}{\partial w_j} \sigma(w \cdot x+b)-\frac{1-y}{1-\sigma(w \cdot x+b)} \frac{\partial}{\partial w_j} 1-\sigma(w \cdot x+b)
    \end{equation}

    Reordenando términos :

    \begin{equation}
    \frac{\partial L_{\mathrm{CE}}}{\partial w_j}=-\left[\frac{y}{\sigma(w \cdot x+b)}-\frac{1-y}{1-\sigma(w \cdot x+b)}\right] \frac{\partial}{\partial w_j} \sigma(w \cdot x+b)
    \end{equation}

    Sustituyendo la derivada de la sigmoide y aplicando la regla de la cadena una vez más, obtenemos:

    \begin{equation}
    \begin{aligned}
    \frac{\partial L_{\mathrm{CE}}}{\partial w_j} & =-\left[\frac{y-\sigma(w \cdot x+b)}{\sigma(w \cdot x+b)[1-\sigma(w \cdot x+b)]}\right] \sigma(w \cdot x+b)[1-\sigma(w \cdot x+b)] \frac{\partial(w \cdot x+b)}{\partial w_j} \\
    & =-\left[\frac{y-\sigma(w \cdot x+b)}{\sigma(w \cdot x+b)[1-\sigma(w \cdot x+b)]}\right] \sigma(w \cdot x+b)[1-\sigma(w \cdot x+b)] x_j \\
    & =-[y-\sigma(w \cdot x+b)] x_j \\
    & =[\sigma(w \cdot x+b)-y] x_j
    \end{aligned}
    \end{equation}

    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Entrenamiento por Mini-batch

    El algoritmo de descenso del gradiente estocástico es nombrado *estocástico* dado que elige una **una sóla** muestra aleatoria a la vez, ajustando los pesos con el fin de mejorar el desempeño de **sola** esa muestra. Esto puede generar movimientos muy irregulares, por lo que es habitual calcular el gradiente sobre lotes (*batches*) de muestras de entrenamiento en lugar de sobre una sola muestra.

    En el **entrenamiento por lote** (**batch training**) calculamos el gradiente sobre el conjunto de entrenamiento completo. Al observar tantas muestras, el entrenamiento por lotes ofrece una estimación muy buena de la dirección en la que deben moverse los pesos, pero con el costo de gastar tiempo de procesamiento para cada muestra única en el conjunto de entrenamiento para calcular la dirección de ajuste.

    Una alternativa es el **entrenamiento por mini-lote** (**mini-batch training**) : entrenamos para un grupo de $m$ muestras (512 o 1024, por ejemplo) menor a la cantidad total de las muestras del conjunto de datos completo. Si $m$ es del tamaño del conjunto de datos completo, usamos el descenso de gradiente por **lote**; si $m=1$, usamos el algoritmo de descenso del gradiente estocástico.

    El entrenamiento por mini-batch tiene la ventaja de ser computacionalmente eficiente. Los mini-batches pueden ser facilmente vectorizados, lo cual permite procesar todos los batches en paralelo para posteriormente acumular la pérdida, algo que no es posible con el entrenamiento por batch o por actualización individual.

    Definamos la versión minibatch de la función de pérdida de la entropía cruzada. Extenderemos la entropía cruzada de una sola muestra a un tamaño de muestra de tamaño $m$. Usaremos la notación que $x^{(i)}$ y $y^{(i)}$ significan la $i$-ésima característica y etiqueta, respectivamente. Supongamos que las muestras de entrenamiento son independientes :

    \begin{equation}
    \begin{aligned}
    \log p(\text { training labels }) & =\log \prod_{i=1}^m p\left(y^{(i)} \mid x^{(i)}\right) \\
    & =\sum_{i=1}^m \log p\left(y^{(i)} \mid x^{(i)}\right) \\
    & =-\sum_{i=1}^m L_{\mathrm{CE}}\left(\hat{y}^{(i)}, y^{(i)}\right)
    \end{aligned}
    \end{equation}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ahora la función de costo para el mini-batch de $m$ muestras es la pérdida promedio para cada lote:

    \begin{equation}
    \begin{aligned}
    \operatorname{Cost}(\hat{y}, y) & =\frac{1}{m} \sum_{i=1}^m L_{\mathrm{CE}}\left(\hat{y}^{(i)}, y^{(i)}\right) \\
    & =-\frac{1}{m} \sum_{i=1}^m y^{(i)} \log \sigma\left(w \cdot x^{(i)}+b\right)+\left(1-y^{(i)}\right) \log \left(1-\sigma\left(w \cdot x^{(i)}+b\right)\right)
    \end{aligned}
    \end{equation}

    El gradiente de mini-batch es el promedio de los gradientes individuales :

    \begin{equation}
    \frac{\partial \operatorname{Cost}(\hat{y}, y)}{\partial w_j}=\frac{1}{m} \sum_{i=1}^m\left[\sigma\left(w \cdot x^{(i)}+b\right)-y^{(i)}\right] x_j^{(i)}
    \end{equation}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Datos : Spector and Mazzeo (1980) - Program Effectiveness Data
    ======================================================

    Description
    -----------

    Experimental data on the effectiveness of the personalized system of instruction (PSI) program

    Notes
    -----
    ::

        Number of Observations - 32

        Number of Variables - 4

        Variable name definitions::

            Grade - binary variable indicating whether or not a student's grade
                    improved.  1 indicates an improvement.
            TUCE  - Test score on economics test
            PSI   - participation in program
            GPA   - Student's grade point average


    Source
    ------

    http://pages.stern.nyu.edu/~wgreene/Text/econometricanalysis.htm

    The raw data was downloaded from Bill Greene's Econometric Analysis web site,
    though permission was obtained from the original researcher, Dr. Lee Spector,
    Professor of Economics, Ball State University.

    Copyright
    ---------

    Used with express permission of the original author, who
    retains all rights.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regresión Logística con [`statsmodels`](https://www.statsmodels.org/stable/index.html)
    """)
    return


@app.cell
def _(sm):
    ## Cargamos datos
    spector_data = sm.datasets.spector.load_pandas()

    ## Extraemos catacterísticas
    spector_data.exog = sm.add_constant(spector_data.exog)

    ## Definimos el modelo y lo estimamos
    logit_mod = sm.Logit(spector_data.endog, spector_data.exog)
    logit_res = logit_mod.fit()

    ## Imprimimos los resultados
    print(logit_res.summary())
    return (logit_res,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regresión Logística desde cero
    """)
    return


@app.cell
def _(np):
    def sigmoid(X):
        return 1.0 / (1.0 + np.exp(-X))

    def predict_log(X, w, b):
        return sigmoid(X.dot(w) + b)

    def loss_cross_entropy(y_true, y_pred):
        # Evitar log(0) con un pequeño épsilon numérico
        eps = 1e-7
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


    return loss_cross_entropy, predict_log


@app.cell
def _(np, predict_log):
    ### Función que calcula el gradiente para el lote de dato
    def batch_gradients_log(X_batch, y_batch, w, b):
        # X_batch, w, b: same shape
        # y_batch: shape (batch_size,)
        batch_size = X_batch.shape[0]
        y_pred = predict_log(X_batch, w, b)
        residuals = (y_pred - y_batch)
        grad_w = (1.0 / batch_size) * X_batch.T.dot(residuals)
        grad_b = (1.0 / batch_size) * np.sum(residuals)
        return grad_w, grad_b



    return (batch_gradients_log,)


@app.cell
def _(batch_gradients_log, loss_cross_entropy, mo, np, predict_log):
    # Descenso por gradiente estándar
    def full_batch_gd_log(X, y, gamma=0.00999, n_epochs=500_000):
        print("\nDescenso por gradiente estándar\n")
        w = np.zeros(X.shape[1]) # unknown parameter vector
        b = 0.0
        loss_history = []
        for epoch in mo.status.progress_bar(range(n_epochs), title = "Entrenando SGD (full-batch)" ) :
            grad_w, grad_b = batch_gradients_log(X, y, w, b)
            w -= gamma * grad_w
            b -= gamma * grad_b

            y_pred = predict_log(X, w, b)
            loss = loss_cross_entropy(y, y_pred)
            loss_history.append(loss)

            if epoch % 50_000 == 0:
                print(f"Epoch {epoch}: Loss (Cross-Entropy) = {loss:.8f}")

        results = {
            "w" : w, 
            "b" : b, 
            "loss_history" : loss_history
        }

        return results

    return (full_batch_gd_log,)


@app.cell
def _(batch_gradients_log, loss_cross_entropy, mo, np, predict_log):
    # SGD con mini-batch (SGD con un tamaño de batch pequeño, n = 50)
    def mini_batch_sgd_log(X, y, batch_size=50, gamma=0.01, n_epochs=50):
        print("\nSGD con mini-batch (SGD con un tamaño de batch pequeño, n = 50)\n")
        w = np.zeros(X.shape[1])
        b = 0.0
        N = X.shape[0]
        loss_history = []

        for epoch in mo.status.progress_bar(range(n_epochs), title = "Entrenando SGD con mini-batch" ):
            indices = np.random.permutation(N) # Shuffle data
            for start in range(0, N, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]
                grad_w, grad_b = batch_gradients_log(X_batch, y_batch, w, b)
                w -= gamma * grad_w
                b -= gamma * grad_b
            # Check Cross-Entropy after each epoch
            y_pred = predict_log(X, w, b)
            loss = loss_cross_entropy(y, y_pred)
            loss_history.append(loss)

            if epoch % 50_000 == 0:
                print(f"Epoch {epoch}: Loss (Cross-Entropy) = {loss:.8f}")

        results = {
            "w" : w, 
            "b" : b, 
            "loss_history" : loss_history
        }

        return results

    return (mini_batch_sgd_log,)


@app.cell
def _(batch_gradients_log, loss_cross_entropy, mo, np, predict_log, x):
    # SGD con tamaño de batch igual a 1
    def sgd_batch1_log(X, y, gamma=0.001, n_epochs=50):
        print("\nSGD con tamaño de batch igual a 1\n")
        w = np.zeros(X.shape[1])
        b = 0.0
        N = X.shape[0]
        loss_history = []

        for epoch in mo.status.progress_bar(range(n_epochs), title = "SGD con tamaño de batch igual a 1" ):
            indices = np.random.permutation(N)
            for i in indices:
                X_i = X[i:i+1] # shape (1,2)
                y_i = y[i:i+1] # shape (1,)
                grad_w, grad_b = batch_gradients_log(X_i, y_i, w, b)
                w -= gamma * grad_w
                b -= gamma * grad_b
            # Cross-Entropy after epoch
            y_pred = predict_log(X, w, b)
            loss = loss_cross_entropy(y, y_pred)
            loss_history.append(loss)

            if epoch % 50_000 == 0:
                print(f"Epoch {epoch}: Loss (Cross-Entropy) = {loss:.8f}")

        results = {
            "w" : x, 
            "b" : b, 
            "loss_history" : loss_history
        }

        return results

    return


@app.cell
def _(full_batch_gd_log, mini_batch_sgd_log, sm):
    # Obtengamos los datos de StatsModels
    X_log = sm.datasets.spector.load_pandas().exog.to_numpy()
    y_log = sm.datasets.spector.load_pandas().endog.to_numpy()

    # Guardemos los resultados de los métodos en un diccionario
    resultados_metodos_log = {
        "GD (full-batch)" : full_batch_gd_log(X_log, y_log, gamma=0.00999, n_epochs=700_000), 
        "Mini-Batch GD" : mini_batch_sgd_log(X_log, y_log, batch_size=50, gamma=0.014, n_epochs=700_000), 
        #"SGD (batch = 1)" : sgd_batch1_log(X_log, y_log, gamma=0.0004, n_epochs=500_000)
    } 
    return (resultados_metodos_log,)


@app.cell
def _(resultados_metodos_log):
    print(f"""
        Algoritmo GD (full-batch)
        w = {resultados_metodos_log["GD (full-batch)"]["w"]}
        b = {resultados_metodos_log["GD (full-batch)"]["b"]}
        Cross-Entropy Loss (última época)  = {resultados_metodos_log["GD (full-batch)"]["loss_history"][-1]}

        Algoritmo Mini-Batch GD
        w = {resultados_metodos_log["Mini-Batch GD"]["w"]}
        b = {resultados_metodos_log["Mini-Batch GD"]["b"]}
        Cross-Entropy Loss (última época)  = {resultados_metodos_log["GD (full-batch)"]["loss_history"][-1]}

    """)
    return


@app.cell
def _(logit_res):
    ## Imprimimos los resultados
    print(logit_res.summary())
    return


if __name__ == "__main__":
    app.run()
