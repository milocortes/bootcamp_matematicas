import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Algoritmos de Optimización
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Algoritmos de primer orden**: Utilizan información del gradiente, pero ignoran información sobre la curvatura de la función.
    - **Algoritmos de segundo orden**: Utilizan el gradiente e incorporan información sobre la curvatura de la función mediante distintas vı́as (por ejemplo, mediante el Hessiano), ayudando a tener una convergencia más rápida.
        - Método de Newton : $\mathbf{\theta}_{t+1}=\mathbf{\theta}_t-\rho_t \mathbf{H}_t^{-1} \mathbf{g}_t$
        - Métodos de Quasi-Newton:
            - BFGS (nombrado ası́ por sus inventores Broyden, Fletcher, Goldfarb y Shanno), donde $\mathbf{B}_t \approx \mathbf{H}_t, \mathbf{C}_t \approx \mathbf{H}_t^{-1}$
            - Limited memory BFGS (L-BFGS). El paquete de Python sklearn usa L-BFGS como método por default para resolver
    regresiones logı́sticas
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Algoritmos de Primer Orden

    Todos los métodos de iteración requieren especificar un punto de inicio $\mathbf{\theta}_0$. En cada iteración $t$ realizan una actualización siguiendo la siguiente regla:

    $$
    \mathbf{\theta}_{t+1}=\mathbf{\theta}_t+\rho_t \mathbf{d}_t
    $$

    donde $\rho_t$ se le conoce como **tamaño de paso** o **tasa de aprendizaje**, y $\mathbf{d}_t$ es una **dirección de descenso**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # Render an image from a URL
    mo.hstack([
        mo.image(
            src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/montania_desc_grad.png?raw=true",
            alt="Marimo logo",
            width=500,
            height=300,
            rounded=True,
            caption="Puntos Críticos. Tomado de Durr y Sick (2020). Probabilistic deep learning",
        )
    ], justify="center")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Steepest descent

    Cuando la dirección de descenso es igual al negativo del gradiente (i.e $\left.\mathbf{d}_t=-\mathbf{g}_t\right)$, la dirección se le conoce como de steepest descent.

    $$
    \mathbf{\theta}_{t+1}=\mathbf{\theta}_t-\rho_t \mathbf{g}_t
    $$

    El método de steepest descent puede ser muy lento debido a problemas de convergencia.


    /// admonition | Recuerda
    El gradiente apunta en la dirección de máximo incremento en $f$, por eso el negativo apunta en la dirección de máxima disminución.
    ///

    El método más sencillo es utilizar una tasa de aprendizaje constante $\rho_t = \rho$.

    Sin embargo, si esta tasa es muy grande, el método puede fallar en converger, mientras que si es demasiada pequeña, el método convergirá pero muy lento.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Problemas del método steepest descent

    - Tasa de aprendizaje constante.
    - Al no considerar la curvatura de la función a minimizar, el método se mueve muy lentamente en regiones planas de la función.
    - Queda atrapado en mı́nimos locales.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Alternativas del método Steepest Descent
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Tasa de aprendizaje constante. Alternativas:
        - Line Search (Condiciones de Armijo y Wolfe).
        - RMSprop (Hinton et al., 2012).
        - Adagrad y Adadelta (Duchi et al., 2011).
        - Adam (Kingma and Ba, 2014).
    - Al no considerar la curvatura de la función a minimizar, el método se mueve muy lentamente en regiones planas de la función. Alternativas:
        - Momentum (Bertsekas, 1997).
        - Nesterov momentum (Nesterov, 2013).
    - Queda atrapado en mı́nimos locales. Alternativa:
        - Descenso de gradiente estocástico tradicional y por lotes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Momentum

    El método de descenso por gradiente puede moverse muy lentamente en regiones planas de la función.

    Como alternativa, se ha propuesto agregar un término de *momentum* el cuál utiliza una fracción del paso de actualización previo.

    Al incluir este *momentum* se agrega **inercia** al movimiento del método de descenso por gradiente.

    La intuición de la heurı́stica es que el método se mueva más rápido en direcciones que fueron previamente buenas, mientras que se movera
    más lento en direcciones donde el gradiente ha cambiado repentinamente.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    En fı́sica, el momentum de un objeto en movimiento se define como la masa multiplicada por la velocidad, $p = mv$.

    Sin embargo, la velocidad es la primera derivada de la posición del objeto con respecto al tiempo, $v = \dfrac{dx}{dt}$

    De forma que el momentum es la masa por qué tan rápido está cambiando la posición del objecto en el tiempo.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Para el método de descenso por gradiente, la *posición* es el valor de la función, y el *tiempo* es el argumento de la función.

    La *velocidad* sería qué tan rápido el valor de la función cambia con un cambio en el argumento de la función, $\frac{\partial f}{\partial x}$.

    De manera que podemos pensar el momentum como un término de velocidad escalado.

    En física, el factor de escalamiento es la masa de objeto.

    En descenso por gradiente, el factor de escalamiento es $\beta \in(0,1)$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sí agregamos el término de momentum $\mathbf{m}_{\mathbf{t}}$ al método de steepest descent el cuál tiene por ecuación de actualización

    $$
    \mathbf{\theta}_{t+1}=\mathbf{\theta}_t-\rho \mathbf{g}_t
    $$

    El momentum es incorporado de la siguiente manera:

    $$
    \begin{gathered}
    \mathbf{m}_{t+1}=\beta \mathbf{m}_t+\mathbf{g}_t \\
    \mathbf{\theta}_{t+1}=\mathbf{\theta}_t-\rho \mathbf{m}_{t+1}
    \end{gathered}
    $$

    Un valor típico de $\beta$ es 0.9 . Para $\beta=0$, el método se reduce a steepest descent. Podemos pensar $\beta$ como un factor de escala o e intensidad de inercia. Inicialmente, $\mathbf{m}_t=0$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Los gradientes pasados exhiben alguna influencia en el presente. Si

    $$
    \mathbf{m}_t=\beta \mathbf{m}_{t-1}+\mathbf{g}_{t-1}
    $$

    Si sustituimos (10) y (12) en (11)

    $$
    \mathbf{\theta}_{t+1}=\mathbf{\theta}_t-\rho \beta^2 \mathbf{m}_{t-1}-\rho \mathbf{g}_{t-1}-\rho \mathbf{g}_t
    $$

    Además, $\mathbf{m}_t$ se asemeja a un promedio ponderado exponencialmente de los gradientes pasados.

    $$
    \mathbf{m}_t=\beta \mathbf{m}_{t-1}+\mathbf{g}_{t-1}=\beta^2 \mathbf{m}_{t-2}+\beta \mathbf{g}_{t-2}+\mathbf{g}_{t-1}=\cdots=\sum_{\tau=0}^{t-1} \beta^\tau \mathbf{g}_{t-\tau-1}
    $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Momentum Nesterov

    Un problema en el método estándar de momentum es que puede no reducir su velocidad lo suficiente en el fondo de un valle, provocando
    oscilaciones.

    El método de Nesterov (Nesterov, 2013) modifica el descenso de gradiente al incluir un paso de extrapolación.

    La idea del método es calcular el gradiente, no en la actual posición, sino en la posición de descenso que se darı́a si continuara utilizando el momentum actual.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El método de Nesterov (Nesterov, 2013) definido en el formato estándar de momentum es el siguiente:

    $$
    \begin{gathered}
    \mathbf{m}_{t+1}=\beta \mathbf{m}_t-\rho \nabla f\left(\mathbf{\theta}_t+\beta \mathbf{m}_t\right) \\
    \mathbf{\theta}_{t+1}=\mathbf{\theta}_t+\mathbf{m}_{t+1}
    \end{gathered}
    $$

    Una razón por la que este método puede ser más rápido que el método estándar es que el vector de momentum ya está apuntando aproximadamente en la dirección correcta, por lo que calcular el gradiente en la nueva ubicación $\mathbf{\theta}_t+\beta \mathbf{m}_t$, en lugar que en la ubicación actual $\mathbf{\theta}_t$, puede ser más preciso.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Métodos adaptativos de descenso de gradiente

    Los métodos consisten en adaptar, de alguna manera, la tasa de aprendizaje durante la ejecución del algoritmo.

    Los algoritmos RMSprop (Hinton et al., 2012) y Adam (Kingma and Ba, 2014) incorporan un mecanismo de seguimiento del valor del
    gradiente mediante el cálculo de una media móvil de la trayectoria del algoritmo, la cual utilizan para ajustar la tasa de aprendizaje.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Específicamente, calculan una media móvil ponderada exponencialmente (Exponentially weighted moving average, EWMA):

    $$
    \hat{\mathbf{\mu}}_{\mathbf{t}}=\beta \mathbf{\mu}_{\mathbf{t}-\mathbf{1}}+(1-\beta) \mathbf{y}_{\mathbf{t}}
    $$

    donde $0<\beta<1$. La contribución de un punto en el paso $k$ en el pasado es ponderado por $\beta^k(1-\beta)$. La contribución de los primeros datos disminuye exponencialmente.
    Dado que $0<\beta<1$, tenemos que $\beta^{t+1} \rightarrow 0$ en la medida que $t \rightarrow$ ínf, de manera que a valores pequeños de $\beta$, el pasado se olvida más rápidamente, mientras que se adapta más rápido a los datos más recientes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dado que inicialmente la estimación inicia con $\hat{\mathbf{\mu}}_{\mathbf{0}}=\mathbf{0}$, hay un sesgo inicial. Para corregir el sesgo, Kingma and Ba (2014) sugieren escalar con la siguiente regla

    $$
    \tilde{\mu}_t=\frac{\hat{\mathbf{\mu}}_t}{1-\beta^t}
    $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    shannon = mo.image(
        src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/EMA0.png?raw=true",
        #alt="Logo de Marimo",
        width=400,
        height="auto",
        rounded=True,
        #caption="Logo oficial",
    )
    shannon_1948 = mo.image(
        src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/EMA1.png?raw=true",
        #alt="Logo de Marimo",
        width=400,
        height="auto",
        rounded=True,
        #caption="Logo oficial",
    )

    mo.hstack([shannon, shannon_1948], justify="center", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Adam

    Kingma and Ba (2014) propusieron el método Adam (Adaptative moment estimation). El método usa el cuadrado del gradiente así como un término de momentum. Las reglas de actualización son las siguientes:

    $$
    \begin{gathered}
    \mathbf{m}_t=\beta_1 \mathbf{m}_{t-1}+\beta_1\left(1-\beta_1\right) \mathbf{g}_t \\
    \mathbf{s}_t=\beta_2 \mathbf{s}_{t-1}+\beta_2\left(1-\beta_1\right) \mathbf{g}_t^2 \\
    \tilde{\mathbf{m}}_t=\frac{\mathbf{m}_t}{1-\beta_1^t} \\
    \tilde{\mathbf{s}}_t=\frac{\mathbf{s}_t}{1-\beta_2^t} \\
    \mathbf{\theta}_{t+1}=\mathbf{\theta}_t-\rho \frac{1}{\sqrt{\tilde{\mathbf{s}}_t}+\epsilon} \tilde{\mathbf{m}}_t
    \end{gathered}
    $$

    Los valores estándar de los parámetros son $\beta_1=0,9, \beta_2=0,999$ y $\epsilon=10^{-6}$. Si definimos $\beta_1=0$ y quitamos la corrección del sesgo, obtenemos el método RMSprop (Hinton et al., 2012) que no utiliza momentum. Se suele utilizar una tasa de aprendizaje constante igual a $\rho=0,001$.
    """)
    return


if __name__ == "__main__":
    app.run()
