import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Introducción a la Optimización
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La optimización es una herramienta importante en las ciencias de la decisión y en el análisis de sistemas físicos.

    Primero debemos identificar un **objetivo**, esto es una medida cuantitativa del desempeño del sistema bajo estudio.

    El objetivo depende de ciertas características del sistema, llamadas **variables**.

    Con frecuencia, las variables están **restringidas** (*constrained*) en alguna manera.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El proceso de identificar el objetivo, las variables y las restricciones para un problema dado, se le conoce como **modelación**.

    Una vez que se ha formulado el modelo, podemos utilizar un **algoritmo optimización** para encontrar su solución.

    **No hay** un algoritmo de optimización universal: hay una colección de algoritmos, cada uno de los cuales se adapta a un tipo particular de problema de optimización.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Después de aplicar un algoritmo de optimización al modelo, debemos ser capaces de reconocer si ha sido exitoso en su tarea de encontrar
    una solución.

    En algunos casos hay expresiones matemáticas conocidas como **condiciones de optimalidad** para cerciorarse que el conjunto actual de variables es la solución del problema.

    El modelo puede ser mejorado al aplicar técnicas como el **análisis de sensibilidad** que revela la sensibilidad de la solución a los cambios en el modelo y los datos.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Formulación matemática
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    En términos formales, la optimización es la minimización o maximización de una función sujeta a restricciones en sus variables. En notación :


    - $x$ es el vector de variables, también conocido como parámetros.
    - $f$ es la función objetivo, una función escalar (una función que va de $\mathbb{R}^n$ a $\mathbb{R}$) de $x$ que queremos maximizar o minimizar.
    - $c_i$ son funciones de restricción, que son funciones escalares de $x$ que definen ciertas ecuaciones y desigualdades que el vector $x$ debe satisfacer.


    Usando esta notación, el problema de optimización puede ser escrito como:

    $$
    \min _{x \in \mathbb{R}^n} f(x) \quad \text { sujeto a } \quad \begin{array}{ll}
    c_i(x)=0, & i \in \mathcal{E} \\
    c_i(x) \geq 0, & i \in \mathcal{I}
    \end{array}
    $$

    donde $\mathcal{E}$ y $\mathcal{I}$ son conjuntos de índices para restricciones de igualdad y desigualdad.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    /// details | Ejemplo
        type: info

    Considere el siguiente problema ,

    $$
    \text { mín }\left(x_1-2\right)^2+\left(x_2-1\right)^2 \quad \text { sujeto a } \quad \begin{aligned}
    & x_1^2-x_2 \geq 0, \\
    & x_1+x_2 \geq 2 .
    \end{aligned}
    $$

    Podemos escribir este problema en la forma (1) al definir

    $$
    \begin{gathered}
    f(x)=\left(x_1-2\right)^2+\left(x_2-1\right)^2, \quad x=\left[\begin{array}{l}
    x_1 \\
    x_2
    \end{array}\right] \\
    c(x)=\left[\begin{array}{l}
    c_1(x) \\
    c_2(x)
    \end{array}\right]=\left[\begin{array}{c}
    -x_1^2+x_2 \\
    -x_1-x_2+2
    \end{array}\right], \quad \mathcal{I}=\{1,2\}, \mathcal{E}=\emptyset
    \end{gathered}
    $$

    El contorno de la función es

    <center>
    <img src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/funcion_min_01-eps-converted-to.png?raw=true" alt="\" width="600" height="600">
    </center>


    La región factible es el conjunto de puntos que satisfacen todas las
    restricciones.

    <center>
    <img src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/inequality_funcion_min_01.png?raw=true" alt="\" width="600" height="600">
    </center>

    El punto $x^*$ es la solución al problema.

    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    /// admonition | Maximización

    Un problema de maximización de una función $f(x)$ puede ser rescrito de acuerdo al modelo (1) como :

    $$
    \min _{x \in \mathbb{R}^n}-f(x) \text { sujeto a } \begin{array}{ll}
    c_i(x)=0, & i \in \mathcal{E} \\
    c_i(x) \geq 0, & i \in \mathcal{I}
    \end{array}
    $$
    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    /// admonition | Optimización discreta y continua

    Los problemas de optimización discreta pueden contener variables enteras, binarias y objetos variables más abstractos, como
    permutaciones de un conjunto ordenado. Ejemplos: TSP (Travelling salesman problem)

    La caracterı́stica que define a los problemas de optimización discreta es que $x$ pertenece a un conjunto finito y numerable.

    Por su parte, el conjunto factible para los problemas de **optimización continua** es infinito no numerable, como cuando los componentes de $x$ pueden ser números reales.

    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    /// admonition | Optimización restringida y no restringida

    En los problemas de **optimización no restringida** tenemos que en (1), $\mathcal{E}=\mathcal{I}=\emptyset$.

    Este tipo de problemas surgen también como problemas de optimización restringida, en los que las restricciones son reemplazadas por términos de penalización agregados a la función objetivo.

    Los problemas de **optimización restringida** surgen de modelos en los que las restricciones tienen un rol importante, como por ejemplo la restricción presupuestaria en el problema de consumidor.

    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    /// admonition | Programación lineal y no lineal

    Cuando la función objetivo y todas las restricciones son funciones lineales de $x$, el problema se le conoce como de **programación lineal**.

    Los problemas de **programación no lineal** son aquellos en los que al menos una restricción o la función objetivo son no lineales.
    ///
    """)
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
    Los algoritmos de optimización son iterativos.

    Estos inician con un valor inicial de la variable $x$ y generan una secuencia de estimaciones mejoradas (llamadas **iteraciones**) hasta que terminen, **con suerte** , en una solución.

    La estrategia utilizada para pasar de una iteración a la siguiente es lo que distingue a los algoritmos entre sı́.

    Algunos algoritmos acumulan información recopilada en iteraciones anteriores, mientras que otros usan solo información local obtenida en el punto actual.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Los algoritmos de optimización deben poseer las siguientes propiedades:

    - **Robustez**: Deben tener un buen desempeño en una amplia variedad de problemas en su tipo, para todos los valores razonables del punto de inicio.
    - **Eficiencia**: No deben requerir un excesivo uso de tiempo de cómputo o almacenamiento.
    - **Precisión**: Deben ser capaces de encontrar una solución con precisión, sin ser demasiado sensible a los errores en los datos o a los errores de redondeo aritmético.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ¿Qué es una solución?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cuando minimizamos *f* , deseamos encontrar un **minimizador global** , un punto donde la función alcanza su valor mı́nimo. Una definición formal es la siguiente:

    /// admonition | Minimizador global

    Un punto $x^*$ es un minimizador global si $f\left(x^*\right) \leq f(x)$ para todo $x$, donde $x$ ranges over all $\mathbb{R}^n$.
    ///

    El minizador global puede ser dificil de encontrar porque nuestro conocimiento de *f* es usualmente sólo local.

    En general, encontrar un punto (maximizador o minimizador) global es computacionalmente intratable(Neumaier, 2004).

    En tal caso, nos conformaremos con encontrar **óptimos locales**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La mayorı́a de los algoritmos son capaces de encontrar un **minimizador local**, el cual es un punto que alcanza el valor más pequeño de *f* en una vecindad. Formalmente:

    /// admonition | Minimizador local (débil)

    Un punto $x^*$ es un minimizador local si hay una vecindad $\mathcal{N}$ de $x^*$ tal que $f\left(x^*\right) \leq f(x)$ para todo $x \in \mathcal{N}$.

    Una vecindad de $x^*$ es un conjunto abierto que contiene a $x^*$
    ///

    Un punto que satisface esta definición se le denomina un **minimizador local débil**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Un **minimizador local estricto** es aquel que

    /// admonition | Minimizador local (estricto)

    Un punto $x^*$ es un minimizador local estricto si hay una vecindad $\mathcal{N}$ de $x^*$ tal que $f\left(x^*\right)<f(x)$ para todo $x \in \mathcal{N} \operatorname{con} x \neq x^*$.
    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # Render an image from a URL
    mo.hstack([
        mo.image(
            src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/puntos_criticos.png?raw=true",
            alt="Marimo logo",
            width=600,
            height=400,
            rounded=True,
            caption="Puntos Críticos. Tomado de Kochenderfer and Wheeler (2019)",
        )
    ], justify="center")



    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Condiciones necesarias para mı́nimos locales (en funciones univariadas)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Asumimos que:
    - La función objetivo es univariada y diferenciable.
    - No hay restricciones.

    Un punto es un **mı́nimo local** si su primera derivada es igual a cero y la segunda derivada es no negativa:

    - $f^{\prime}\left(x^*\right)=0$, es la condición necesaria de primer orden (FONC) (Un punto que satisface la condición necesaria de primer orden se le denomina **punto estacionario**).
    - $f^{\prime \prime}\left(x^*\right) \geq 0$, es la condición necesaria de segundo orden (SONC)

    Estas condiciones se denominan **necesarias** porque todos los mı́nimos locales las cumplen.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Se garantiza que un punto es un **mı́nimo local estricto** si su primer derivada es igual a cero y su segunda derivada es positiva:

    - $f^{\prime}\left(x^*\right)=0$
    - $f^{\prime \prime}\left(x^*\right)>0$

    Para el caso de un **máximo local estricto**:
    - $f^{\prime}\left(x^*\right)=0$
    - $f^{\prime \prime}\left(x^*\right)<0$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Desafortunadamente, no todos los puntos con primera derivada y segunda derivada igual a cero son mı́nimos locales, como se muestra a continuación:

    <center>
    <img src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/condiciones_necesarias.png?raw=true" alt="\" width="800" height="600">
        Tomado de Kochenderfer and Wheeler (2019)
    </center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Derivadas en múltiples dimensiones: Gradiente
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El **gradiente** es la generalización de la derivada en funciones multivariadas.

    Captura la pendiente local de la función, permitiéndonos predecir el efecto de dar un pequeño paso desde un punto en cualquier dirección.

    El gradiente apunta en la dirección del ascenso más pronunciado del **hiperplano** tangente.

    El gradiente apunta en la dirección de máximo cambio en el valor de la función.


    <center>
    <img src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/gradiente.png?raw=true" alt="\" width="400" height="400">
    </center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El gradiente de $f$ en $\mathbf{x}$ es denotado como $\nabla f(\mathbf{x})$ y es un vector.
    Cada entrada del vector es la derivada parcial de $f$ con respecto a cada variable:

    $$
    \nabla f(\mathbf{x})=\left[\frac{\partial f(\mathbf{x})}{\partial x_1}, \frac{\partial f(\mathbf{x})}{\partial x_2}, \ldots, \frac{\partial f(\mathbf{x})}{\partial x_n}\right]
    $$

    /// admonition | Cálculo de gradiente en un punto particular

    Calcula el gradiente de $f(x)=x_1 x_2$ en $\mathbf{c}=[2,0]$.

    $$
    \begin{gathered}
    f(\mathbf{x})=x_1 x_2
    \end{gathered}
    $$

    $$
    \begin{gathered}
    \nabla f(\mathbf{x})=\left[\frac{\partial f(\mathbf{x})}{\partial x_1}, \frac{\partial f(\mathbf{x})}{\partial x_2}\right]=\left[x_2, x_1\right]
    \end{gathered}
    $$

    $$
    \begin{gathered}
    \nabla f(\mathbf{c})=[0,2]
    \end{gathered}
    $$
    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Matriz Hessiana
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La matriz **Hessiana** se interpreta como la segunda derivada de una función multivariada, de manera que captura información acerca de la curvatura local de la función. Es una matriz que contiene todas las segundas derivadas con respecto a la entrada:

    $$
    \nabla^2 f(\mathbf{x})=\left[\begin{array}{cccc}
    \frac{\partial^2 f(\mathbf{x})}{\partial x_1 \partial x_1} & \frac{\partial^2 f(\mathbf{x})}{\partial x_1 \partial x_2} & \cdots & \frac{\partial^2 f(\mathbf{x})}{\partial x_1 \partial x_n} \\
    & \vdots & & \\
    \frac{\partial^2 f(\mathbf{x})}{\partial x_n \partial x_1} & \frac{\partial^2 f(\mathbf{x})}{\partial x_n \partial x_2} & \ldots & \frac{\partial^2 f(\mathbf{x})}{\partial x_n \partial x_n}
    \end{array}\right]
    $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Condiciones para mı́nimos locales (en funciones multivariadas)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La siguientes condiciones son necesarias para que $\mathbf{x}$ sea un mı́nimo local de $f$:

    - $\nabla f(\mathbf{x})=0$, es la *condición necesaria de primer orden* (FONC).
    - $\nabla^2 f(\mathbf{x})$ sea positiva semi definida, es la *condición necesaria de segundo orden* (SONC).

    FONC y SONC son generalizaciones del caso univariado. FONC no dice que la función no está cambiando en $\mathbf{x}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Las siguientes figuras son ejemplos de funciones multivariadas donde se satisface la FONC.

    <center>
    <img src="https://github.com/milocortes/bootcamp_matematicas/blob/2026/images/multivariado_fonc.png?raw=true" alt="\" width=900" height="400">
        Tomado de Kochenderfer and Wheeler (2019)
    </center>
    """)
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
