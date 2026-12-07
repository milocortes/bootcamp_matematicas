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

if __name__ == "__main__":
    app.run()
